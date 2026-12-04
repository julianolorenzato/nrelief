"""Per-stage GPU timing of the relief fragment shader (shaders/gfx.slang).

A fragment shader can't be timed line by line, so this uses stage ablation: the shader's
`profileStage` uniform makes it stop after stage k, the full-screen draw is timed with GPU
timestamps for every k, and the difference between consecutive stages is that stage's cost.
A separate, untimed pass with `profileCounters` on counts the work each stage does.
"""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import slangpy as spy

from ..gfx.scene import (
    COLOR_FORMAT,
    DEPTH_STENCIL_FORMAT,
    PROFILE_FULL,
    STAT_COUNT,
    ReliefScene,
    RenderMode,
)
from ..infra import create_device

# (profileStage, label); must match the early-outs in fragmentMain.
STAGES = [
    (0, "box intersect"),
    (1, "linear search"),
    (2, "refine (bisection)"),
    (3, "bestLayer"),
    (4, "sampleHit"),
    (PROFILE_FULL, "shading + depth"),
]

# Indices into the stats buffer; must match STAT_* in relief.slang.
STAT_FRAGMENTS, STAT_BOX_MISS, STAT_LINEAR_CALLS, STAT_REFINE_CALLS, STAT_MARCH_MISS = range(5)
STAT_LAYER_FAIL, STAT_SAMPLE_HITS, STAT_SAMPLE_TEXELS, STAT_SAMPLE_FALLBACK = range(5, 9)


@dataclass
class Timing:
    steps: int
    view: int
    stage: str
    median_ms: float
    p10_ms: float
    p90_ms: float


class Profiler:
    def __init__(self, obj_path: Path, resolution: int, width: int, height: int):
        self.device = create_device(enable_debug_layers=False)
        self.scene = ReliefScene(self.device, obj_path, resolution, color_format=COLOR_FORMAT)
        self.color = self.device.create_texture(
            format=COLOR_FORMAT,
            width=width,
            height=height,
            usage=spy.TextureUsage.render_target | spy.TextureUsage.copy_source,
        )
        self.depth = self.device.create_texture(
            format=DEPTH_STENCIL_FORMAT,
            width=width,
            height=height,
            usage=spy.TextureUsage.depth_stencil,
        )
        self.camera = self.scene.make_camera()
        self.base_yaw = self.camera.yaw

    def set_view(self, view: int, views: int) -> None:
        self.camera.yaw = self.base_yaw + 2.0 * np.pi * view / views

    def time_draw(self, rmode: RenderMode, steps: int, stage: int, frames: int, warmup: int):
        """GPU time in ms of each of `frames` draws (after `warmup` untimed ones)."""
        pool = self.device.create_query_pool(spy.QueryType.timestamp, 2 * frames)
        enc = self.device.create_command_encoder()
        for i in range(warmup + frames):
            timed = i >= warmup
            if timed:
                enc.write_timestamp(pool, 2 * (i - warmup))
            self.scene.draw(enc, self.color, self.depth, rmode, self.camera, steps, stage)
            if timed:
                enc.write_timestamp(pool, 2 * (i - warmup) + 1)
        self.device.submit_command_buffer(enc.finish())
        self.device.wait()
        ts = np.asarray(pool.get_timestamp_results(0, 2 * frames), dtype=np.float64)
        return (ts[1::2] - ts[0::2]) * 1e3  # seconds -> ms

    def count_work(self, steps: int) -> np.ndarray:
        """Work counters (STAT_*) of one full relief draw."""
        enc = self.device.create_command_encoder()
        enc.clear_buffer(self.scene.stats)
        self.scene.draw(
            enc, self.color, self.depth, RenderMode.RELIEF, self.camera, steps,
            PROFILE_FULL, profile_counters=True,
        )
        self.device.submit_command_buffer(enc.finish())
        self.device.wait()
        return self.scene.stats.to_numpy().view(np.uint32)[:STAT_COUNT].astype(np.int64)


def _row(timings: np.ndarray, steps: int, view: int, stage: str) -> Timing:
    p10, med, p90 = np.percentile(timings, [10, 50, 90])
    return Timing(steps, view, stage, float(med), float(p10), float(p90))


def _format_table(
    steps: int, views: int, rows: list[Timing], counters: np.ndarray, header: str
) -> list[str]:
    def mean_of(stage: str) -> float:
        # Mean over views of the per-view median.
        return float(np.mean([r.median_ms for r in rows if r.stage == stage]))

    lines = [header, ""]
    lines.append(f"{'stage':<20}{'cumulative ms':>15}{'incremental ms':>16}{'% of total':>12}")
    lines.append("-" * 63)
    cumulative = [mean_of(label) for _, label in STAGES]
    total = cumulative[-1]
    prev = 0.0
    for (_, label), cum in zip(STAGES, cumulative):
        inc = cum - prev
        pct = 100.0 * inc / total if total > 0 else 0.0
        lines.append(f"{label:<20}{cum:>15.3f}{inc:>16.3f}{pct:>12.1f}")
        prev = cum
    lines.append("-" * 63)
    lines.append(f"{'standard (mesh)':<20}{mean_of('standard (mesh)'):>15.3f}{'-':>16}{'-':>12}")

    c = counters
    rays = c[STAT_FRAGMENTS] - c[STAT_BOX_MISS]
    hits = rays - c[STAT_MARCH_MISS]
    # shaded = hits - c[STAT_LAYER_FAIL]  # only used by the commented-out lines below
    if rays > 0:
        linear = c[STAT_LINEAR_CALLS] / rays
        refine = c[STAT_REFINE_CALLS] / rays
        # insideSolid and bestLayer load 3 depth texels each; sampleHit loads 4 depth texels plus
        # one color and one normal texel per accepted (or fallback) texel.
        loads = (
            3 * (c[STAT_LINEAR_CALLS] + c[STAT_REFINE_CALLS] + hits)
            + 4 * c[STAT_SAMPLE_HITS]
            + 2 * (c[STAT_SAMPLE_TEXELS] + c[STAT_SAMPLE_FALLBACK])
        ) / rays
        lines += [
            "",
            f"work per ray (averaged over views, {rays / views:.0f} rays/frame):",
            f"  insideSolid calls, linear search : {linear:8.2f}  (max {steps + 1})",
            f"  insideSolid calls, refine        : {refine:8.2f}",
            f"  texture loads (estimated)        : {loads:8.2f}",
            f"  rays missing the solid           : {100.0 * c[STAT_MARCH_MISS] / rays:7.1f} %",
            # f"  bestLayer failures               : {c[STAT_LAYER_FAIL]:8d}",
            # (f"  sampleHit fallbacks              : "
            # f"{100.0 * c[STAT_SAMPLE_FALLBACK] / max(shaded, 1):7.1f} %"),
        ]
    return lines


def profile(
    obj_path: Path,
    resolution: int,
    width: int,
    height: int,
    frames: int,
    warmup: int,
    views: int,
    steps_list: list[int],
    csv_path: Path | None,
) -> str:
    prof = Profiler(obj_path, resolution, width, height)
    adapter = prof.device.info.adapter_name
    out: list[str] = []
    all_rows: list[Timing] = []
    all_counters: dict[int, np.ndarray] = {}

    for steps in steps_list:
        rows: list[Timing] = []
        counters = np.zeros(STAT_COUNT, dtype=np.int64)
        for v in range(views):
            prof.set_view(v, views)
            for stage, label in STAGES:
                t = prof.time_draw(RenderMode.RELIEF, steps, stage, frames, warmup)
                rows.append(_row(t, steps, v, label))
            t = prof.time_draw(RenderMode.STANDARD, steps, PROFILE_FULL, frames, warmup)
            rows.append(_row(t, steps, v, "standard (mesh)"))
            counters += prof.count_work(steps)
        all_rows += rows
        all_counters[steps] = counters
        header = (
            f"{adapter}  |  {width}x{height}  bake {resolution}  linearSteps={steps}  "
            f"views={views}  frames={frames}"
        )
        out += _format_table(steps, views, rows, counters, header) + [""]

    if csv_path is not None:
        Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["steps", "view", "stage", "median_ms", "p10_ms", "p90_ms"])
            for r in all_rows:
                w.writerow([r.steps, r.view, r.stage, r.median_ms, r.p10_ms, r.p90_ms])
        out.append(f"wrote {csv_path}")
    return "\n".join(out)
