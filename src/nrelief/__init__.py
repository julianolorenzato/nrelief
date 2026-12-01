from pathlib import Path

import typer

app = typer.Typer(
    help="NRelief: train a neural relief model, bake, view and profile meshes.",
    no_args_is_help=True,
)


@app.command()
def train(
    out_dir: Path = typer.Option(
        "out/model", help="Directory for checkpoint.pt, weights.bin and meta.json."
    ),
    epochs: int = typer.Option(1, min=1, help="Number of training epochs."),
    lr: float = typer.Option(1e-3, help="Learning rate."),
):
    """Train the model; save the checkpoint and the GPU weights (weights.bin, meta.json)."""
    from .network.train import train as run

    run(out_dir=out_dir, epochs=epochs, lr=lr)


@app.command()
def view(obj_path: Path = typer.Argument("assets/cube.obj", help="OBJ mesh to render.")):
    """Open the interactive viewer."""
    from .viewer import run

    run(obj_path=obj_path)


@app.command()
def profile(
    obj_path: Path = typer.Argument(..., help="OBJ mesh to render."),
    res: int = typer.Option(1024, min=1, help="Bake resolution (texels per side)."),
    width: int = typer.Option(1920, min=1, help="Render width."),
    height: int = typer.Option(1080, min=1, help="Render height."),
    frames: int = typer.Option(100, min=1, help="Timed frames per stage and view."),
    warmup: int = typer.Option(10, min=0, help="Untimed frames before each measurement."),
    views: int = typer.Option(4, min=1, help="Camera yaws around the orbit to average over."),
    steps: str = typer.Option("256", help="linearSteps value(s), comma separated (e.g. 64,256)."),
    csv: Path | None = typer.Option(
        None, help="Also write the raw timings to this CSV file (e.g. out/profile/result.csv)."
    ),
):
    """Time each stage of the relief fragment shader (shaders/gfx.slang) on the GPU."""
    from .profiler import profile as run

    steps_list = [int(s) for s in steps.split(",") if s.strip()]
    typer.echo(run(obj_path, res, width, height, frames, warmup, views, steps_list, csv))


@app.command()
def bake(
    mesh_path: Path = typer.Argument(..., help="Mesh to bake (OBJ etc.)."),
    out_dir: Path = typer.Option("out/bake", help="Directory for the PNG files."),
    res: int = typer.Option(64, min=1, help="Texels per side."),
    max_hits: int = typer.Option(4, min=1, max=4),
):
    """Bake depth layers per axis and save one 16-bit PNG per axis and layer."""
    from .bake import bake_to_png as run

    saved = run(mesh_path, out_dir, res, max_hits)
    typer.echo(f"saved {saved} images to {out_dir}")
