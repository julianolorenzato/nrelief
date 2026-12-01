"""`nrelief bake`: bake a mesh and save the layers as PNGs (the algorithm is in nrelief.gfx.bake)."""

from pathlib import Path

from .png import bake_to_png

__all__ = ["bake_to_png", "run"]


def run(mesh_path: Path, out_dir: Path, res: int, max_hits: int) -> None:
    saved, cache = bake_to_png(mesh_path, out_dir, res, max_hits)
    print(f"saved {cache} and {saved} images to {out_dir}")
