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
# Everything `nrelief net train <mesh>` writes into --out-dir/<mesh> (see network/train.py).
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
    mesh_path: Path = typer.Argument(..., help="Mesh to train for (its dataset must exist)."),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory written by `net dataset`."),
    out_dir: Path = typer.Option(
        OUT_DIR, help="Directory for the model; files go in its <mesh> subfolder."
    ),
    epochs: int = typer.Option(30, min=1, help="Number of training epochs."),
    lr: float = typer.Option(5e-3, help="Initial learning rate (cosine decay to 0)."),
    batch: int = typer.Option(4096, min=1, help="Rays per optimization step."),
    freqs: int = typer.Option(8, min=0, max=12, help="Frequencies of the ray encoding."),
    hidden: int = typer.Option(128, min=1, max=128, help="Width of the hidden layers."),
    depth: int = typer.Option(3, min=1, help="Number of hidden layers."),
    seed: int = typer.Option(0, help="Seed of the init, split and shuffling."),
):
    """Train the neural relief search of a mesh on its ray dataset.

    Writes checkpoint.pt and the GPU weights (weights.bin, meta.json) used by the viewer's
    Neural render mode to --out-dir/<mesh>/."""
    dataset_path = dataset_dir / f"{mesh_path.stem}.npz"  # same name `net dataset` writes
    if not dataset_path.is_file():
        typer.echo(f"missing {dataset_path}: run `nrelief net dataset {mesh_path}` first")
        raise typer.Exit(1)

    from ..network.train import train as run_training  # aliased: this function is `train`

    out = out_dir / mesh_path.stem
    run_training(
        dataset_path, out, epochs=epochs, lr=lr, batch=batch,
        freqs=freqs, hidden=hidden, depth=depth, seed=seed, log=typer.echo,
    )
    typer.echo(f"saved {out}")


@app.command()
def clear(
    out_dir: Path = typer.Option(OUT_DIR, help="Directory training wrote to (<mesh> subfolders)."),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory `net dataset` wrote to."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask to confirm."),
):
    """Delete what training and `net dataset` wrote (lists the files and asks first)."""
    remove_outputs([f for name in OUTPUT_FILES for f in out_dir.glob(f"*/{name}")], out_dir, yes)
    remove_outputs(
        [*dataset_dir.glob("*.npz"), *dataset_dir.glob("*.csv")], dataset_dir, yes
    )
