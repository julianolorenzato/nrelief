from pathlib import Path

import typer

from ..netsizes import NET_SIZES, size_dir


def profile(
    obj_path: Path = typer.Argument(..., help="Mesh to benchmark (needs `art bake`)."),
    sizes: list[str] = typer.Option(
        [],
        "--size",
        help=f"Network size(s) to include: {', '.join(NET_SIZES)}, or all. Repeatable. "
        "Default: every size trained for this mesh.",
    ),
    model_dir: Path = typer.Option("out/model", help="Directory `nrelief net train` writes to."),
    bake_dir: Path = typer.Option("out/bake", help="Directory written by `nrelief art bake`."),
    out_dir: Path = typer.Option(
        "out/profile", help="Results go in its <mesh> subfolder (report.md, results.json, ...)."
    ),
    width: int = typer.Option(1280, min=1, help="Render width."),
    height: int = typer.Option(720, min=1, help="Render height."),
    views: int = typer.Option(4, min=1, help="Camera yaws around the orbit to average over."),
    frames: int = typer.Option(60, min=1, help="Timed frames per mode and view."),
    warmup: int = typer.Option(10, min=0, help="Untimed frames before each measurement."),
    stage_steps: str = typer.Option(
        "",
        "--stage-steps",
        help="Also time each stage of the relief search at these linearSteps value(s), comma "
        "separated (e.g. 64,256); saved in results.json only.",
    ),
    images: bool = typer.Option(
        True, help="Save each view's renders and difference images to <out>/<mesh>/images/."
    ),
):
    """Benchmark a mesh's network sizes in one run: GPU speed of each mode, image quality of
    Neural and Hybrid against Relief, Hybrid's search work, training and validation metrics, and
    the per-stage cost of the relief search. Writes report.md (tables), results.json, timings.csv
    and images/ to --out-dir/<mesh>/."""
    if "all" in sizes or not sizes:
        trained = [s for s in NET_SIZES if (size_dir(model_dir, obj_path.stem, s) / "meta.json")
                   .is_file()]
        if "all" in sizes and len(trained) < len(NET_SIZES):
            missing = [s for s in NET_SIZES if s not in trained]
            typer.echo(f"not trained, skipped: {', '.join(missing)}")
        chosen = trained
    else:
        chosen = list(dict.fromkeys(sizes))
        unknown = [s for s in chosen if s not in NET_SIZES]
        if unknown:
            typer.echo(f"unknown --size {', '.join(unknown)}: choose from "
                       f"{', '.join(NET_SIZES)}, all")
            raise typer.Exit(1)
        missing = [s for s in chosen
                   if not (size_dir(model_dir, obj_path.stem, s) / "meta.json").is_file()]
        if missing:
            typer.echo(f"not trained: {', '.join(missing)} -> run: nrelief net train {obj_path} "
                       + " ".join(f"--size {s}" for s in missing))
            raise typer.Exit(1)
    bake = bake_dir / f"{obj_path.stem}.npz"
    if not bake.is_file():
        typer.echo(f"missing {bake}: run `nrelief art bake {obj_path}` first")
        raise typer.Exit(1)
    if not chosen:
        typer.echo("no trained network for this mesh: benchmarking Standard and Relief only")

    from ..profiler.run import run

    steps = [int(s) for s in stage_steps.split(",") if s.strip()]
    typer.echo(run(obj_path, chosen, model_dir, bake_dir, out_dir, width, height, views, frames,
                   warmup, steps, images, log=typer.echo))
