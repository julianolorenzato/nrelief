from pathlib import Path

import typer


def view(
    obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render."),
    model_dir: Path = typer.Option(
        "out/model", help="Directory `nrelief net train` writes to (one subfolder per mesh)."
    ),
    bake_dir: Path = typer.Option("out/bake", help="Directory written by `nrelief art bake`."),
):
    """Open the interactive viewer (requires `nrelief art bake` and `nrelief net train` first)."""
    from ..viewer.setup import check_setup

    cache = bake_dir / f"{obj_path.stem}.npz"  # same name `nrelief art bake` writes
    mesh_model = model_dir / obj_path.stem  # same subfolder `nrelief net train` writes
    ok, report = check_setup(obj_path, mesh_model, cache)
    typer.echo(report)
    if not ok:
        raise typer.Exit(1)

    # Heavy imports only once the setup check has passed.
    import slangpy as spy

    from ..bake.core import load_bake
    from ..gfx.scene import create_device
    from ..network.gpu import load_gpu_weights
    from ..viewer.window import Viewer
    from ._utils import elapsed

    net = load_gpu_weights(mesh_model)
    app = spy.App(device=create_device(net[1]))  # shaders compiled for this network's sizes
    # The neural network is unrolled into the shader: the first compile can take minutes (the
    # driver's shader cache makes later launches faster).
    with elapsed("compiling shaders"):
        _ = Viewer(app, obj_path=obj_path, relief_data=load_bake(cache), net=net)
    app.run()
