"""Per-stage GPU cost of the relief search (shaders/gfx.slang, Relief mode without a network).

A fragment shader can't be timed line by line, so this uses stage ablation: the shader's
`profileStage` uniform makes it stop after stage k, the draw is timed with GPU timestamps for every
k, and the difference between consecutive stages is that stage's cost. A separate, untimed pass
with `profileCounters` on counts the work each stage does.
"""

import numpy as np

from ..gfx.camera import OrbitCamera
from ..gfx.scene import PROFILE_FULL, STAT_COUNT, ReliefScene, RenderMode
from .gpu import Renderer

# (profileStage, label); must match the early-outs in gfx.slang's shade().
STAGES = [
    (0, "box intersect"),
    (1, "linear search"),
    (2, "refine (bisection)"),
    (3, "bestLayer"),
    (4, "sampleHit"),
    (PROFILE_FULL, "shading + depth"),
]

# Indices into the stats buffer; must match STAT_* in shaders/relief.slang.
STAT_FRAGMENTS, STAT_BOX_MISS, STAT_LINEAR_CALLS, STAT_REFINE_CALLS, STAT_MARCH_MISS = range(5)
STAT_LAYER_FAIL, STAT_SAMPLE_HITS, STAT_SAMPLE_TEXELS, STAT_SAMPLE_FALLBACK = range(5, 9)
STAT_HYBRID_REJECT, STAT_HYBRID_WINDOW, STAT_HYBRID_BEFORE = range(9, 12)
STAT_HYBRID_FALLBACK, STAT_HYBRID_EMPTY = range(12, 14)


def search_work(c: np.ndarray) -> dict:
    """Per-ray work of one or more frames' counters `c` (rays = fragments whose ray enters the
    box). Hybrid shares are fractions of those rays."""
    rays = int(c[STAT_FRAGMENTS] - c[STAT_BOX_MISS])
    if rays <= 0:
        return {"rays": 0}
    return {
        "rays": rays,
        "inside_solid_per_ray": float((c[STAT_LINEAR_CALLS] + c[STAT_REFINE_CALLS]) / rays),
        "linear_per_ray": float(c[STAT_LINEAR_CALLS] / rays),
        "refine_per_ray": float(c[STAT_REFINE_CALLS] / rays),
        "hybrid": {
            "reject": float(c[STAT_HYBRID_REJECT] / rays),
            "window": float(c[STAT_HYBRID_WINDOW] / rays),
            "before": float(c[STAT_HYBRID_BEFORE] / rays),
            "fallback": float(c[STAT_HYBRID_FALLBACK] / rays),
            "empty": float(c[STAT_HYBRID_EMPTY] / rays),
        },
    }


def profile_stages(
    renderer: Renderer,
    scene: ReliefScene,
    cameras: list[OrbitCamera],
    steps: int,
    frames: int,
    warmup: int,
) -> dict:
    """Cumulative GPU ms after each stage (mean over views of the per-view median), and the
    Relief work counters summed over views."""
    cumulative = {}
    for stage, label in STAGES:
        per_view = [
            float(np.median(renderer.time_draw(scene, cam, RenderMode.RELIEF, frames, warmup,
                                               steps, stage)))
            for cam in cameras
        ]
        cumulative[label] = float(np.mean(per_view))
    counters = np.zeros(STAT_COUNT, dtype=np.int64)
    for cam in cameras:
        counters += renderer.render(scene, cam, RenderMode.RELIEF, steps, counters=True)[1]
    return {"steps": steps, "cumulative_ms": cumulative, "counters": counters.tolist()}


def format_stages(result: dict, views: int) -> list[str]:
    steps, cumulative = result["steps"], result["cumulative_ms"]
    c = np.asarray(result["counters"], dtype=np.int64)
    lines = [
        f"| Stage (linearSteps={steps}) | Cumulative ms | Incremental ms | % of total |",
        "|---|---:|---:|---:|",
    ]
    total = cumulative[STAGES[-1][1]]
    prev = 0.0
    for _, label in STAGES:
        inc = cumulative[label] - prev
        pct = 100.0 * inc / total if total > 0 else 0.0
        lines.append(f"| {label} | {cumulative[label]:.3f} | {inc:.3f} | {pct:.1f}% |")
        prev = cumulative[label]

    rays = c[STAT_FRAGMENTS] - c[STAT_BOX_MISS]
    if rays > 0:
        hits = rays - c[STAT_MARCH_MISS]
        # insideSolid and bestLayer load 3 depth texels each; sampleHit loads 4 depth texels plus
        # one color and one normal texel per accepted (or fallback) texel.
        loads = (
            3 * (c[STAT_LINEAR_CALLS] + c[STAT_REFINE_CALLS] + hits)
            + 4 * c[STAT_SAMPLE_HITS]
            + 2 * (c[STAT_SAMPLE_TEXELS] + c[STAT_SAMPLE_FALLBACK])
        ) / rays
        lines += [
            "",
            f"Work per ray ({rays / views:.0f} rays entering the box per frame):",
            "",
            f"- insideSolid calls, linear search: {c[STAT_LINEAR_CALLS] / rays:.2f} "
            f"(max {steps + 1})",
            f"- insideSolid calls, refine: {c[STAT_REFINE_CALLS] / rays:.2f}",
            f"- texture loads (estimated): {loads:.2f}",
            f"- rays missing the solid: {100.0 * c[STAT_MARCH_MISS] / rays:.1f}%",
        ]
    return lines
