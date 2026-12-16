"""Checks that `nrelief art bake` was run before opening the viewer."""

from pathlib import Path


def check_setup(obj_path: Path, cache: Path) -> tuple[bool, str]:
    """Return whether the bake is done and a report like `setup 1/1` + one line per step.

    `cache` is the .npz written by `nrelief art bake`, which counts as done only if it is not
    older than the mesh.
    """
    baked = cache.is_file()
    stale = baked and obj_path.is_file() and cache.stat().st_mtime < obj_path.stat().st_mtime
    baked = baked and not stale

    line = f"  [{'x' if baked else ' '}] bake   {cache}"
    if stale:
        line += " (stale: mesh is newer)"
    if not baked:
        line += f"  -> run: nrelief art bake {obj_path} --out-dir {cache.parent}"
    return baked, "\n".join([f"setup {int(baked)}/1", line])
