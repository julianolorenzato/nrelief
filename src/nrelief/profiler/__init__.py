"""Per-stage GPU timing of the relief fragment shader (`nrelief profile`)."""

from pathlib import Path

from .core import profile

__all__ = ["profile", "run"]


def run(
    obj_path: Path,
    res: int,
    width: int,
    height: int,
    frames: int,
    warmup: int,
    views: int,
    steps: str,
    csv: Path | None,
) -> None:
    """`steps`: comma-separated linearSteps values (e.g. "64,256")."""
    steps_list = [int(s) for s in steps.split(",") if s.strip()]
    print(profile(obj_path, res, width, height, frames, warmup, views, steps_list, csv))
