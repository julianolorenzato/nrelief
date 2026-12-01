from pathlib import Path

import typer

from ..paths import BAKE_DIR, MODEL_DIR


def view(
    obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render."),
    model_dir: Path = typer.Option(MODEL_DIR, help="Directory written by `nrelief train`."),
    bake_dir: Path = typer.Option(BAKE_DIR, help="Directory written by `nrelief bake`."),
):
    """Open the interactive viewer (requires `nrelief train` and `nrelief bake <mesh>` first)."""
    from ..viewer import run

    raise typer.Exit(run(obj_path, model_dir, bake_dir))
