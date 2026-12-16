"""Checks that `nrelief net train` and `nrelief art bake` were run before opening the viewer."""

from pathlib import Path

from ..config import META_FILE, WEIGHTS_FILE, NetSize


def check_setup(obj_path: Path, model_dir: Path, cache: Path, size: NetSize) -> tuple[bool, str]:
    """Return whether every setup step is done and a report like `setup 1/2` + one line per step.

    `model_dir` must hold this mesh's GPU weights of `size`, written by
    `nrelief net train <mesh> --size <size>` (in <out dir>/<mesh>/<size>/); `cache` is the .npz
    written by `nrelief art bake`, which counts as done only if it is not older than the mesh.
    """
    trained = all((model_dir / f).is_file() for f in (WEIGHTS_FILE, META_FILE))
    baked = cache.is_file()
    stale = baked and obj_path.is_file() and cache.stat().st_mtime < obj_path.stat().st_mtime
    baked = baked and not stale

    lines = [f"setup {int(trained) + int(baked)}/2"]
    line = f"  [{'x' if trained else ' '}] train  {model_dir}"
    if not trained:
        line += (
            f"  -> run: nrelief net dataset {obj_path} && nrelief net train {obj_path} "
            f"--size {size} --out-dir {model_dir.parent.parent}"
        )
    lines.append(line)
    line = f"  [{'x' if baked else ' '}] bake   {cache}"
    if stale:
        line += " (stale: mesh is newer)"
    if not baked:
        line += f"  -> run: nrelief art bake {obj_path} --out-dir {cache.parent}"
    lines.append(line)
    return trained and baked, "\n".join(lines)
