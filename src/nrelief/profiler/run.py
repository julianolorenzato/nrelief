"""`nrelief profile`: benchmark every network size of a mesh in one run.

For each trained size (out/model/<mesh>/<size>/) it measures, over several camera views:
- speed: GPU time of Neural, Hybrid and Relief drawn with that size's shader;
- image quality: Neural and Hybrid against Standard, the reference (PSNR, SSIM, silhouette
  IoU...), and against Relief (results.json);
- search work: how Hybrid's rays split between reject / window / fallback, and insideSolid calls;
- training: the train and validation metrics `net train` stored in meta.json.
Plus, once, the modes without a network: Standard (the original mesh, the reference every other
mode is compared with) and Relief. Everything goes to <out-dir>/<mesh>/: report.md, results.json,
timings.csv, images/. With `stage_steps`, the per-stage cost of the relief search is also measured
(results.json only).
"""

import csv
import json
import math
import time
from pathlib import Path

import numpy as np

from ..bake.core import load_bake
from ..gfx.camera import OrbitCamera
from ..gfx.scene import RELIEF_LINEAR_STEPS, STAT_COUNT, ReliefScene, RenderMode
from ..config import NetSize, load_gpu_weights, size_dir
from ..gfx.device import create_device
from .gpu import Renderer
from .quality import COLOR_TOLERANCE, DIFF_GAIN, compare, crop_box, diff_image
from .stages import profile_stages, search_work


def _cameras(scene: ReliefScene, views: int) -> list[OrbitCamera]:
    cams = []
    for v in range(views):
        cam = scene.make_camera()
        cam.yaw += 2.0 * np.pi * v / views
        cams.append(cam)
    return cams


def _save_png(path: Path, img: np.ndarray) -> None:
    import open3d as o3d  # heavy; only needed when images are written

    o3d.io.write_image(str(path), o3d.geometry.Image(np.ascontiguousarray(img)))


class _Timer:
    """Times draws per view and keeps every raw sample for timings.csv."""

    def __init__(self, renderer: Renderer, cameras: list[OrbitCamera], frames: int, warmup: int):
        self.renderer, self.cameras, self.frames, self.warmup = renderer, cameras, frames, warmup
        self.rows: list[list] = []

    def __call__(self, scene: ReliefScene, mode: RenderMode, network: str) -> float:
        """Mean over views of the per-view median GPU ms."""
        medians = []
        for v, cam in enumerate(self.cameras):
            ms = self.renderer.time_draw(scene, cam, mode, self.frames, self.warmup)
            p10, med, p90 = np.percentile(ms, [10, 50, 90])
            self.rows.append([network, mode.name.lower(), v, med, p10, p90])
            medians.append(float(med))
        return float(np.mean(medians))


def run(
    obj_path: Path,
    sizes: list[NetSize],
    model_dir: Path,
    bake_dir: Path,
    out_dir: Path,
    width: int,
    height: int,
    views: int,
    frames: int,
    warmup: int,
    stage_steps: list[int],
    images: bool,
    log=print,
) -> str:
    """Run the benchmark and write its files; returns the report (Markdown)."""
    start = time.perf_counter()
    out = out_dir / obj_path.stem
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    if images:
        for old in img_dir.glob("*.png"):  # a previous run's images (other sizes or views)
            old.unlink()

    device = create_device(enable_debug_layers=False)
    renderer = Renderer(device, width, height)
    relief_data = load_bake(bake_dir / f"{obj_path.stem}.npz")

    log("baseline (no network): compiling...")
    base = ReliefScene(device, obj_path, relief_data=relief_data)
    cameras = _cameras(base, views)
    timer = _Timer(renderer, cameras, frames, warmup)
    background = renderer.background(base)

    # Reference frames: Standard rasterizes the original mesh, the ground truth every other mode
    # approximates. Relief frames are kept too, since the network is trained to imitate Relief.
    std_refs, relief_refs = [], []
    # Every view's final frames, keyed by an image name ("standard", "relief", "neural_32x2"...),
    # written to images/ at the end, once each view's crop is known.
    shots: list[dict[str, np.ndarray]] = [{} for _ in cameras]
    relief_counters, relief_quality = np.zeros(STAT_COUNT, np.int64), []
    for v, cam in enumerate(cameras):
        standard = renderer.render(base, cam, RenderMode.STANDARD)[0]
        relief, counters = renderer.render(base, cam, RenderMode.RELIEF, counters=True)
        std_refs.append(standard)
        relief_refs.append(relief)
        relief_counters += counters
        relief_quality.append(compare(relief, standard, background))
        shots[v]["standard"], shots[v]["relief"] = standard, relief
    baseline = {
        "standard_ms": timer(base, RenderMode.STANDARD, "-"),
        "relief_ms": timer(base, RenderMode.RELIEF, "-"),
        "relief_work": search_work(relief_counters),
        "relief_quality": {"vs_standard": _mean_quality(relief_quality)},
    }
    log(f"  standard {baseline['standard_ms']:.3f} ms, relief {baseline['relief_ms']:.3f} ms")

    stages = []
    for steps in stage_steps:
        log(f"relief stages, linearSteps={steps}...")
        stages.append(profile_stages(renderer, base, cameras, steps, frames, warmup))

    networks = {}
    for size in sizes:
        model = size_dir(model_dir, obj_path.stem, size)
        weights, meta = load_gpu_weights(model)
        log(f"{size}: compiling...")
        scene = ReliefScene(device, obj_path, relief_data=relief_data, net=(weights, meta))
        result = {"meta": meta, "ms": {}, "quality": {}}
        for mode in (RenderMode.NEURAL, RenderMode.HYBRID, RenderMode.RELIEF):
            result["ms"][mode.name.lower()] = timer(scene, mode, size)

        hybrid_counters = np.zeros(STAT_COUNT, np.int64)
        per_mode = {m: {"vs_standard": [], "vs_relief": []}
                    for m in (RenderMode.NEURAL, RenderMode.HYBRID)}
        for v, cam in enumerate(cameras):
            for mode, cmp in per_mode.items():
                img, counters = renderer.render(scene, cam, mode, counters=True)
                cmp["vs_standard"].append(compare(img, std_refs[v], background))
                cmp["vs_relief"].append(compare(img, relief_refs[v], background))
                if mode == RenderMode.HYBRID:
                    hybrid_counters += counters
                shots[v][f"{mode.name.lower()}_{size}"] = img
        for mode, cmp in per_mode.items():
            result["quality"][mode.name.lower()] = {k: _mean_quality(v) for k, v in cmp.items()}
        result["hybrid_work"] = search_work(hybrid_counters)
        networks[size] = result
        q = result["quality"]
        log(
            f"  neural {result['ms']['neural']:.3f} ms "
            f"({q['neural']['vs_standard']['psnr_db']:.1f} dB), "
            f"hybrid {result['ms']['hybrid']:.3f} ms "
            f"({q['hybrid']['vs_standard']['psnr_db']:.1f} dB) vs Standard"
        )

    setup = {
        "mesh": str(obj_path),
        "adapter": device.info.adapter_name,
        "width": width,
        "height": height,
        "views": views,
        "frames": frames,
        "warmup": warmup,
        "linear_steps": RELIEF_LINEAR_STEPS,
        "date": time.strftime("%Y-%m-%d %H:%M"),
        "seconds": time.perf_counter() - start,
    }
    results = {"setup": setup, "baseline": baseline, "networks": networks, "stages": stages,
               "images": _write_images(img_dir, shots, background) if images else []}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=_json_default))
    with open(out / "timings.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["network", "mode", "view", "median_ms", "p10_ms", "p90_ms"])
        w.writerows(timer.rows)
    report = format_report(results)
    (out / "report.md").write_text(report, encoding="utf-8")
    return report + f"\nwrote {out / 'report.md'}, results.json, timings.csv" + (
        f", images/ ({len(list(img_dir.glob('*.png')))} PNGs)" if images else ""
    )


def _write_images(
    img_dir: Path, shots: list[dict[str, np.ndarray]], background: np.ndarray
) -> list[dict[str, str]]:
    """Save each view's frames, and their difference from Standard, cropped to the region every
    frame of that view shows the object in. Returns, per view, image name -> file name (diffs
    under "<name>_diff"), relative to img_dir."""
    files = []
    for v, frames in enumerate(shots):
        y0, y1, x0, x1 = crop_box(list(frames.values()), background)
        ref = frames["standard"]
        view = {}
        for name, img in frames.items():
            view[name] = f"view{v}_{name}.png"
            _save_png(img_dir / view[name], img[y0:y1, x0:x1])
            if name != "standard":
                view[f"{name}_diff"] = f"view{v}_{name}_diff.png"
                _save_png(img_dir / view[f"{name}_diff"],
                          diff_image(img, ref, background)[y0:y1, x0:x1])
        files.append(view)
    return files


def _mean_quality(rows: list[dict]) -> dict:
    """Per-view comparisons and their mean over views."""
    return {"per_view": rows, **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]}}


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


# --- report -------------------------------------------------------------------------------------


def _f(x, fmt: str, scale: float = 1.0, suffix: str = "") -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if isinstance(x, float) and math.isinf(x):
        return "∞"
    return f"{x * scale:{fmt}}{suffix}"


def _pct(x) -> str:
    return _f(x, ".2f", 100, "%")


def _candidates(r: dict) -> list[tuple[str, str, dict | None]]:
    """(mode, network, that network's results or None) for every row of the tables: Relief, then
    Neural and Hybrid of each size. Standard is the image reference but has no row of its own."""
    rows = [("Relief", "-", None)]
    for size, n in r["networks"].items():
        rows += [("Neural", size, n), ("Hybrid", size, n)]
    return rows



def format_report(r: dict) -> str:
    s, base, nets = r["setup"], r["baseline"], r["networks"]
    relief_ms = base["relief_ms"]
    relief_calls = base["relief_work"].get("inside_solid_per_ray", math.nan)
    rows = _candidates(r)

    def mode_ms(mode: str, n: dict | None) -> float:
        return n["ms"][mode.lower()] if n else relief_ms

    def quality(mode: str, n: dict | None) -> dict:
        q = base["relief_quality"] if mode == "Relief" else n["quality"][mode.lower()]
        return q["vs_standard"]

    lines = [
        f"# Benchmark: {Path(s['mesh']).stem}",
        "",
        f"{s['adapter']}, {s['width']}x{s['height']}, {s['views']} views around the orbit, "
        f"{s['frames']} timed frames per measurement (after {s['warmup']} warm-up), "
        f"linearSteps={s['linear_steps']}. {s['date']}, took {s['seconds']:.0f} s.",
        "",
        "Speed is compared with **Relief**, the search the networks replace. Image quality is "
        "compared with **Standard**, the original mesh rasterized: the ground truth the relief "
        "impostor and the networks approximate. GPU times are the mean over views of each view's "
        "median. Image metrics are averaged over views; PSNR, SSIM and *color differs* cover only "
        "the object region (pixels where either image shows the object), since the background is "
        "trivially right.",
        "",
        "## Speed (GPU ms per frame)",
        "",
        "| Mode | Network | Params | GPU ms | vs Relief (ms) | Speed-up vs Relief |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mode, size, n in rows:
        ms = mode_ms(mode, n)
        params = n["meta"].get("params", "-") if n else "-"
        lines.append(
            f"| {mode} | {size} | {params} | {ms:.3f} | {ms - relief_ms:+.3f} | "
            f"{relief_ms / ms:.2f}x |"
        )
    same = ", ".join(f"{size} {n['ms']['relief']:.3f} ms" for size, n in nets.items())
    lines += [
        "",
        "*Speed-up* above 1 is faster than Relief. Relief here uses the shader without a network; "
        "drawn with each network's shader (the network compiled in but not run) it takes: "
        + (same or "-") + ".",
        "",
        "## Image quality vs Standard",
        "",
        "| Mode | Network | PSNR (dB) | SSIM | Silhouette IoU | Missing | Extra | Color differs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, size, n in rows:
        q = quality(mode, n)
        lines.append(
            f"| {mode} | {size} | {_f(q['psnr_db'], '.2f')} | {_f(q['ssim'], '.4f')} | "
            f"{_f(q['iou'], '.4f')} | {_pct(q['missing'])} | {_pct(q['extra'])} | "
            f"{_pct(q['color_differs'])} |"
        )
    lines += [
        "",
        "*Relief*'s row is the error of the baked relief itself, the best a network imitating it "
        "can reach. *Missing* / "
        "*Extra*: object pixels of Standard that the mode lacks / adds, as a share of Standard's "
        "object pixels. *Color differs*: pixels both show where a channel is off by more than "
        "8/255. The same comparisons against Relief are in results.json (`vs_relief`).",
        "",
        "## Search work",
        "",
        "| Mode | Network | insideSolid calls / ray | vs Relief | Rejected (no search) | "
        "Hit in window | Searched before window | Full-search fallback | Discarded (unsure) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, size, n in rows:
        if mode == "Hybrid":
            w = n["hybrid_work"]
            h = w.get("hybrid", {})
            calls = w.get("inside_solid_per_ray")
            split = (f"{_pct(h.get('reject'))} | {_pct(h.get('window'))} | "
                     f"{_pct(h.get('before'))} | {_pct(h.get('fallback'))} | "
                     f"{_pct(h.get('empty'))}")
        else:
            calls = relief_calls if mode == "Relief" else 0.0
            split = "- | - | - | - | -"
        ratio = calls / relief_calls if calls is not None and relief_calls > 0 else None
        lines.append(f"| {mode} | {size} | {_f(calls, '.1f')} | {_pct(ratio)} | {split} |")
    lines += [
        "",
        "insideSolid calls (depth-map tests of the relief search) per ray entering the box; "
        "Neural runs no search. The Hybrid shares are of the rays entering the box.",
        "",
        "## Training",
        "",
        "Relief has no network to train; Neural and Hybrid of one size share the same network.",
        "",
        "| Network | Params | Train rays | Epochs | Train time | Final train loss | "
        "Hit acc. train / val | Silhouette acc. train / val | t error median train / val "
        "(texels) | t error p95 val (texels) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for size, n in nets.items():
        m = n["meta"]
        tr = m.get("train", {})
        trm, val = tr.get("metrics", {}), m.get("val", {})
        trb, valb = trm.get("boundary", {}), val.get("boundary", {})
        lines.append(
            f"| {size} | {m.get('params', '-')} | {tr.get('rays', '-')} | {m.get('epochs', '-')} "
            f"| {_f(tr.get('seconds'), '.0f', suffix=' s')} | {_f(tr.get('loss'), '.4f')} "
            f"| {_pct(trm.get('hit_accuracy'))} / {_pct(val.get('hit_accuracy'))} "
            f"| {_pct(trb.get('hit_accuracy'))} / {_pct(valb.get('hit_accuracy'))} "
            f"| {_f(trm.get('texel_err_median'), '.2f')} / {_f(val.get('texel_err_median'), '.2f')} "
            f"| {_f(val.get('texel_err_p95'), '.1f')} |"
        )
    lines += [
        "",
        "Train metrics are measured on a sample of training rays as large as the validation set; "
        "the gap to validation shows overfitting. Hit accuracy and t error are on uniformly "
        "sampled rays; silhouette accuracy on the rays sampled near silhouettes. `-`: not in "
        "meta.json (trained before these were recorded; retrain to fill in).",
    ]
    if r.get("images"):
        lines += _format_images(r["images"])
    return "\n".join(lines) + "\n"


_IMG_WIDTH = 150  # px per image in the report


def _label(name: str) -> str:
    mode, _, size = name.partition("_")
    return f"{mode.capitalize()} {size}".strip()


def _img(file: str) -> str:
    return f'<img src="images/{file}" width="{_IMG_WIDTH}">'


def _format_images(views: list[dict[str, str]]) -> list[str]:
    lines = [
        "",
        "## Images",
        "",
        "The final frame of each mode, per view, cropped to the region where any of them shows "
        "the object (the full frames are rendered at the benchmark resolution). Under each, its "
        "difference from Standard, the reference. Each difference pixel is computed from the "
        "two 8-bit sRGB frames, as displayed:",
        "",
        "- **Both show the object:** gray, brightness = "
        f"{DIFF_GAIN:g} x the largest absolute difference among the R, G and B channels, "
        f"clipped to 255. Black means identical; white means a channel is off by "
        f"{255 / DIFF_GAIN:.0f}/255 or more. A gray level above {COLOR_TOLERANCE * DIFF_GAIN:g} "
        f"is the *color differs* threshold of the quality table (> {COLOR_TOLERANCE}/255).",
        "- **Red (missing):** Standard shows the object there and the mode shows background, "
        "i.e. a hole or a silhouette that is too small.",
        "- **Blue (extra):** the mode shows the object where Standard shows background, i.e. a "
        "silhouette that is too large.",
        "- **Black:** both show background.",
        "",
        "A pixel is background when it has exactly the clear color, read from an empty frame. "
        "Red and blue are the *Missing* and *Extra* pixels of the quality table.",
    ]
    for v, files in enumerate(views):
        names = [n for n in files if not n.endswith("_diff")]
        lines += [
            "",
            f"### View {v + 1}",
            "",
            "| | " + " | ".join(_label(n) for n in names) + " |",
            "|---|" + "---|" * len(names),
            "| Render | " + " | ".join(_img(files[n]) for n in names) + " |",
            "| Diff vs Standard | "
            + " | ".join(_img(files[f"{n}_diff"]) if f"{n}_diff" in files else "reference"
                         for n in names)
            + " |",
        ]
    return lines


