from pathlib import Path

import typer


def view(
    obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render."),
    bake_dir: Path = typer.Option("out/bake", help="Directory written by `nrelief art bake`."),
):
    """Open the interactive viewer, Relief and Standard modes (requires `nrelief art bake` first)."""
    from ..viewer.setup import check_setup

    cache = bake_dir / f"{obj_path.stem}.npz"  # same name `nrelief art bake` writes
    ok, report = check_setup(obj_path, cache)
    typer.echo(report)
    if not ok:
        raise typer.Exit(1)

    # Heavy imports only once the setup check has passed.
    import slangpy as spy

    from ..bake.core import load_bake
    from ..gfx.device import create_device
    from ..viewer.window import Viewer

    app = spy.App(device=create_device())
    # Later launches reuse the compiled shaders from the disk cache (config.CACHE_DIR).
    print("compiling shaders...")
    viewer = Viewer(app, obj_path=obj_path, relief_data=load_bake(cache))  # keep it alive
    app.run()
    del viewer
