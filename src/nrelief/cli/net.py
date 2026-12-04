"""`nrelief net`: the neural network (its dataset, training and their outputs)."""

from pathlib import Path

import typer

from ..netsizes import DEFAULT_NET_SIZE, NET_SIZES, size_dir
from ._utils import remove_outputs

app = typer.Typer(
    help="Neural network: generate its dataset, train it, or clear what they wrote.",
    no_args_is_help=True,
)

OUT_DIR = "out/model"
DATASET_DIR = "out/dataset"
BAKE_DIR = "out/bake"  # `nrelief art bake` output (see cli/art.py)
# Everything `nrelief net train <mesh>` writes into --out-dir/<mesh>/<size> (see network/train.py).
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
    boundary_fraction: float = typer.Option(
        0.5, min=0.0, max=0.95,
        help="Fraction of the rays drawn near silhouettes (the rest are uniform).",
    ),
    boundary_texels: float = typer.Option(
        4.0, min=0.5,
        help="Largest perturbation, in bake texels, that finds a silhouette ray.",
    ),
    csv: bool = typer.Option(
        False, help="Debug: also write the rays to <mesh>.csv in --out-dir (with raw search values)."
    ),
    csv_rows: int = typer.Option(
        10_000, min=0, help="Rays written to the CSV (0 = all; large datasets make huge files)."
    ),
):
    """Sample rays entering the mesh box and label them with the shader's relief search.

    Part of the rays (--boundary-fraction) are drawn near silhouettes: rays whose hit label
    flips when perturbed by up to --boundary-texels texels."""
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
        boundary_fraction=boundary_fraction, boundary_texels=boundary_texels,
        csv_path=csv_path, csv_rows=csv_rows or None, log=typer.echo,
    )
    typer.echo(
        f"saved {out}: {stats['rays']} rays, {100 * stats['hit_ratio']:.1f}% hit the solid"
        + (f", {stats['box_misses']} missed the box" if stats["box_misses"] else "")
    )
    if stats["boundary_rays"]:
        typer.echo(
            f"  {stats['boundary_rays']} near silhouettes ({100 * stats['boundary_hit_ratio']:.1f}% "
            f"hit), found among {stats['candidates']} candidates"
        )
    if csv_path is not None:
        typer.echo(f"saved {csv_path}")


@app.command()
def train(
    mesh_path: Path = typer.Argument(..., help="Mesh to train for (its dataset must exist)."),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory written by `net dataset`."),
    out_dir: Path = typer.Option(
        OUT_DIR, help="Directory for the models; files go in its <mesh>/<size> subfolders."
    ),
    sizes: list[str] = typer.Option(
        [DEFAULT_NET_SIZE],
        "--size",
        help=f"Network size to train: {', '.join(NET_SIZES)}, or all. Repeat to train several.",
    ),
    epochs: int = typer.Option(30, min=1, help="Number of training epochs."),
    lr: float = typer.Option(5e-3, help="Initial learning rate (cosine decay to 0)."),
    batch: int = typer.Option(4096, min=1, help="Rays per optimization step."),
    seed: int = typer.Option(0, help="Seed of the init, split and shuffling."),
):
    """Train the neural relief search of a mesh on its ray dataset.

    Each --size is one of the shader's network variants (netsizes.NET_SIZES). Writes
    checkpoint.pt and the GPU weights (weights.bin, meta.json) used by the viewer's Neural and
    Hybrid render modes to --out-dir/<mesh>/<size>/ (`nrelief view --size` loads them)."""
    chosen = list(NET_SIZES) if "all" in sizes else list(dict.fromkeys(sizes))
    unknown = [s for s in chosen if s not in NET_SIZES]
    if unknown:
        typer.echo(f"unknown --size {', '.join(unknown)}: choose from {', '.join(NET_SIZES)}, all")
        raise typer.Exit(1)
    dataset_path = dataset_dir / f"{mesh_path.stem}.npz"  # same name `net dataset` writes
    if not dataset_path.is_file():
        typer.echo(f"missing {dataset_path}: run `nrelief net dataset {mesh_path}` first")
        raise typer.Exit(1)

    from ..network.train import train as run_training  # aliased: this function is `train`

    results = {}
    for size in chosen:
        out = size_dir(out_dir, mesh_path.stem, size)
        typer.echo(f"== training {size} ==")
        results[size] = run_training(
            dataset_path, out, size=size, epochs=epochs, lr=lr, batch=batch, seed=seed,
            log=typer.echo,
        )
        typer.echo(f"saved {out}")
    if len(results) > 1:
        typer.echo("size   hit acc  silhouette  err median / p95 (texels)")
        for size, m in results.items():
            sil = m.get("boundary")
            typer.echo(
                f"{size:6s} {100 * m['hit_accuracy']:6.2f}%  "
                + (f"{100 * sil['hit_accuracy']:8.2f}%  " if sil else "       -   ")
                + f"{m['texel_err_median']:6.2f} / {m['texel_err_p95']:.2f}"
            )


@app.command()
def clear(
    out_dir: Path = typer.Option(
        OUT_DIR, help="Directory training wrote to (<mesh>/<size> subfolders)."
    ),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory `net dataset` wrote to."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask to confirm."),
):
    """Delete what training and `net dataset` wrote (lists the files and asks first)."""
    remove_outputs([f for name in OUTPUT_FILES for f in out_dir.glob(f"*/*/{name}")], out_dir, yes)
    remove_outputs(
        [*dataset_dir.glob("*.npz"), *dataset_dir.glob("*.csv")], dataset_dir, yes
    )
