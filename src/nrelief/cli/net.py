"""`nrelief net`: the neural network (its dataset, training and their outputs)."""

from pathlib import Path

import typer

from ._utils import remove_outputs

app = typer.Typer(
    help="Neural network: generate its dataset, train it, or clear what they wrote.",
    no_args_is_help=True,
)

OUT_DIR = "out/model"
DATASET_DIR = "out/dataset"
BAKE_DIR = "out/bake"  # `nrelief art bake` output (see cli/art.py)
# Everything `nrelief net train` writes into --out-dir (see network/train.py).
OUTPUT_FILES = ("checkpoint.pt", "weights.bin", "meta.json")


@app.command()
def dataset(
    mesh_path: Path = typer.Argument(..., help="Mesh the dataset is for (OBJ etc.)."),
    bake_dir: Path = typer.Option(BAKE_DIR, help="Directory written by `nrelief art bake`."),
    out_dir: Path = typer.Option(DATASET_DIR, help="Directory for the dataset .npz."),
    rays: int = typer.Option(1_000_000, min=1, help="Number of rays to sample."),
    steps: int = typer.Option(
        256, min=1, help="linearSteps of the labelling search (the viewer uses 256)."
    ),
    seed: int = typer.Option(0, help="Random seed of the ray sampling."),
    csv: bool = typer.Option(
        False, help="Debug: also write the rays to <mesh>.csv in --out-dir (with raw search values)."
    ),
    csv_rows: int = typer.Option(
        10_000, min=0, help="Rays written to the CSV (0 = all; large datasets make huge files)."
    ),
):
    """Sample rays entering the mesh box and label them with the shader's relief search."""
    cache = bake_dir / f"{mesh_path.stem}.npz"  # same name `nrelief art bake` writes
    if not cache.is_file():
        typer.echo(f"missing {cache}: run `nrelief art bake {mesh_path}` first")
        raise typer.Exit(1)

    from ..network.dataset import generate

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{mesh_path.stem}.npz"
    csv_path = out.with_suffix(".csv") if csv else None
    stats = generate(
        mesh_path, cache, out, rays=rays, steps=steps, seed=seed,
        csv_path=csv_path, csv_rows=csv_rows or None,
    )
    typer.echo(
        f"saved {out}: {stats['rays']} rays, {100 * stats['hit_ratio']:.1f}% hit the solid"
        + (f", {stats['box_misses']} missed the box" if stats["box_misses"] else "")
    )
    if csv_path is not None:
        typer.echo(f"saved {csv_path}")


@app.command()
def train(
    out_dir: Path = typer.Option(
        OUT_DIR, help="Directory for checkpoint.pt, weights.bin and meta.json."
    ),
    epochs: int = typer.Option(1, min=1, help="Number of training epochs."),
    lr: float = typer.Option(1e-3, help="Learning rate."),
):
    """Train the model; save the checkpoint and the GPU weights (weights.bin, meta.json)."""
    from ..network.train import train as run_training  # aliased: this function is `train`

    run_training(out_dir=out_dir, epochs=epochs, lr=lr)


@app.command()
def clear(
    out_dir: Path = typer.Option(OUT_DIR, help="Directory training wrote to."),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory `net dataset` wrote to."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask to confirm."),
):
    """Delete what training and `net dataset` wrote (lists the files and asks first)."""
    remove_outputs([out_dir / f for f in OUTPUT_FILES], out_dir, yes)
    remove_outputs(
        [*dataset_dir.glob("*.npz"), *dataset_dir.glob("*.csv")], dataset_dir, yes
    )
