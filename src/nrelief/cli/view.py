from pathlib import Path

import typer

from ..config import DEFAULT_NET_SIZE, NET_SIZES, size_dir


def view(
    obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render."),
    model_dir: Path = typer.Option(
        "out/model",
        help="Directory `nrelief net train` writes to (<mesh>/<size>/ subfolders).",
    ),
    bake_dir: Path = typer.Option("out/bake", help="Directory written by `nrelief art bake`."),
    size: str = typer.Option(
        DEFAULT_NET_SIZE, help=f"Network size to load: {', '.join(NET_SIZES)}."
    ),
):
    """Open the interactive viewer (requires `nrelief art bake` and `nrelief net train` first)."""
    from ..viewer.setup import check_setup

    if size not in NET_SIZES:
        typer.echo(f"unknown --size {size}: choose one of {', '.join(NET_SIZES)}")
        raise typer.Exit(1)
    cache = bake_dir / f"{obj_path.stem}.npz"  # same name `nrelief art bake` writes
    mesh_model = size_dir(model_dir, obj_path.stem, size)  # same folder `nrelief net train` writes
    ok, report = check_setup(obj_path, mesh_model, cache, size)
    typer.echo(report)
    if not ok:
        raise typer.Exit(1)

    # Heavy imports only once the setup check has passed.
    import slangpy as spy

    from ..bake.core import load_bake
    from ..config import load_gpu_weights
    from ..gfx.device import create_device
    from ..viewer.window import Viewer
    from ._utils import elapsed

    net = load_gpu_weights(mesh_model)
    app = spy.App(device=create_device())
    # The neural network is unrolled into the shader: the first compile of each size can take
    # minutes; later launches reuse it from the disk cache (config.CACHE_DIR).
    print("compiling shaders...")
    viewer = Viewer(app, obj_path=obj_path, relief_data=load_bake(cache), net=net)
    app.run()
