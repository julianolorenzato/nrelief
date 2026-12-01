from pathlib import Path

import typer


def view(
    obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render."),
    model_dir: Path = typer.Option("out/model", help="Directory written by `nrelief net train`."),
    bake_dir: Path = typer.Option("out/bake", help="Directory written by `nrelief art bake`."),
):
    """Open the interactive viewer (requires `nrelief net train` and `nrelief art bake <mesh>` first)."""
    from ..viewer.setup import check_setup

    cache = bake_dir / f"{obj_path.stem}.npz"  # same name `nrelief art bake` writes
    ok, report = check_setup(obj_path, model_dir, cache)
    typer.echo(report)
    if not ok:
        raise typer.Exit(1)

    # Heavy imports only once the setup check has passed.
    import slangpy as spy

    from ..bake.core import load_bake
    from ..viewer.window import Viewer

    app = spy.App()
    _ = Viewer(app, obj_path=obj_path, relief_data=load_bake(cache))
    app.run()
