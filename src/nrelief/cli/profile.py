from pathlib import Path

import typer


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
    from ..profiler.core import profile as run_profile  # aliased: this function is `profile`

    steps_list = [int(s) for s in steps.split(",") if s.strip()]
    typer.echo(run_profile(obj_path, res, width, height, frames, warmup, views, steps_list, csv))
