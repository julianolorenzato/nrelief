from pathlib import Path

import typer


def _check_setup(obj_path: Path, cache: Path) -> tuple[bool, str]:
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


def view(
    obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render."),
    bake_dir: Path = typer.Option("out/bake", help="Directory written by `nrelief art bake`."),
):
    """Open the interactive viewer, Relief and Standard modes (requires `nrelief art bake` first)."""
    cache = bake_dir / f"{obj_path.stem}.npz"  # same name `nrelief art bake` writes
    ok, report = _check_setup(obj_path, cache)
    typer.echo(report)
    if not ok:
        raise typer.Exit(1)

    # Heavy imports only once the setup check has passed.
    import slangpy as spy

    from ..core.cache import load_bake
    from ..gfx.device import create_device
    from ..gfx.viewer import Viewer

    app = spy.App(device=create_device())
    # Later launches reuse the compiled shaders from the disk cache (config.CACHE_DIR).
    print("compiling shaders...")
    viewer = Viewer(app, obj_path=obj_path, relief_data=load_bake(cache))  # keep it alive
    app.run()
    del viewer
