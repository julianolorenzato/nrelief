"""Checks that `nrelief train` and `nrelief bake` were run before opening the viewer."""

from pathlib import Path

from ..paths import bake_cache, model_files


def check_setup(obj_path: Path, model_dir: Path, bake_dir: Path) -> tuple[bool, str]:
    """Return whether every setup step is done and a report like `setup 1/2` + one line per step.

    The bake counts as done only if its cache exists and is not older than the mesh.
    """
    cache = bake_cache(bake_dir, obj_path)
    trained = all(f.is_file() for f in model_files(model_dir))
    baked = cache.is_file()
    stale = baked and obj_path.is_file() and cache.stat().st_mtime < obj_path.stat().st_mtime
    baked = baked and not stale

    lines = [f"setup {int(trained) + int(baked)}/2"]
    line = f"  [{'x' if trained else ' '}] train  {model_dir}"
    if not trained:
        line += f"  -> run: nrelief train --out-dir {model_dir}"
    lines.append(line)
    line = f"  [{'x' if baked else ' '}] bake   {cache}"
    if stale:
        line += " (stale: mesh is newer)"
    if not baked:
        line += f"  -> run: nrelief bake {obj_path} --out-dir {bake_dir}"
    lines.append(line)
    return trained and baked, "\n".join(lines)
