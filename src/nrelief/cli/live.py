"""`nrelief live`: the relief network written in Slang (shaders/neuralshading.slang), trained from
PyTorch through SlangPy and shown in a window, optionally training live."""

from pathlib import Path

import typer

app = typer.Typer(
    help="Slang relief network: train it from PyTorch, or watch it (and train it) in a window.",
    no_args_is_help=True,
)

DATASET_DIR = "out/dataset"  # written by `nrelief net dataset`
OUT_DIR = "out/model-slang"


def _dataset(mesh_path: Path, dataset_dir: Path) -> Path:
    path = dataset_dir / f"{mesh_path.stem}.npz"  # same name `net dataset` writes
    if not path.is_file():
        typer.echo(f"missing {path}: run `nrelief net dataset {mesh_path}` first")
        raise typer.Exit(1)
    return path


@app.command()
def train(
    mesh_path: Path = typer.Argument(..., help="Mesh to train for (its dataset must exist)."),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory written by `net dataset`."),
    out_dir: Path = typer.Option(OUT_DIR, help="Directory for the model (<mesh> subfolder)."),
    epochs: int = typer.Option(30, min=1, help="Epochs (dataset size / batch steps each)."),
    lr: float = typer.Option(5e-3, help="Initial learning rate (cosine decay to 0)."),
    batch: int = typer.Option(4096, min=1, help="Rays per optimization step."),
    freqs: int = typer.Option(8, min=0, max=12, help="Frequencies of the ray encoding."),
    hidden: int = typer.Option(128, min=16, max=128, help="Width of the hidden layers (x16)."),
    depth: int = typer.Option(3, min=1, help="Number of hidden layers."),
    seed: int = typer.Option(0, help="Seed of the init, split and sampling."),
):
    """Train the Slang relief network offline (needs CUDA). Writes weights.bin + meta.json."""
    import numpy as np

    from ..live.train import SlangReliefNet, Trainer
    from ._utils import elapsed

    dataset = _dataset(mesh_path, dataset_dir)
    config = {"freqs": freqs, "hidden": hidden, "depth": depth}
    with elapsed("compiling shaders"):
        net = SlangReliefNet(config, seed=seed)
    with np.load(dataset) as d:
        n_train = len(d["hit"])
    trainer = Trainer(net, dataset, lr=lr, batch=batch, seed=seed,
                      total_steps=epochs * max(1, n_train // batch))
    metrics = trainer.fit(epochs, log=typer.echo)
    out = out_dir / mesh_path.stem
    trainer.save(out, metrics)
    typer.echo(f"saved {out}")


@app.command()
def view(
    mesh_path: Path = typer.Argument(..., help="Mesh to view (selects its dataset / model)."),
    model_dir: Path = typer.Option(
        None, help="Trained weights to open (a folder with weights.bin + meta.json, from "
        "`net train` or `live train`)."
    ),
    train: bool = typer.Option(False, "--train", help="Train live (from --model-dir if given)."),
    dataset_dir: Path = typer.Option(DATASET_DIR, help="Directory written by `net dataset`."),
    out_dir: Path = typer.Option(OUT_DIR, help="Where S saves while training (<mesh> subfolder)."),
    lr: float = typer.Option(5e-3, help="Learning rate of live training (constant)."),
    batch: int = typer.Option(4096, min=1, help="Rays per live training step."),
    freqs: int = typer.Option(4, min=0, max=12, help="New network: encoding frequencies."),
    hidden: int = typer.Option(32, min=16, max=128, help="New network: hidden width (x16)."),
    depth: int = typer.Option(2, min=1, help="New network: hidden layers."),
    seed: int = typer.Option(0, help="New network: init seed."),
):
    """Open the window with a trained network (--model-dir) and/or train live (--train)."""
    if model_dir is None and not train:
        typer.echo("nothing to show: pass --model-dir, --train, or both")
        raise typer.Exit(1)

    import numpy as np

    from ..live.net import config_of, init_weights
    from ..network.gpu import META_FILE, load_gpu_weights

    meta = None
    if model_dir is not None:
        weights, meta = load_gpu_weights(model_dir)
        config = config_of(meta)
    else:
        config = {"freqs": freqs, "hidden": hidden, "depth": depth}
        weights = init_weights(config, seed)

    # Box of the mesh: from the dataset, or from meta.json (saved by `live train`).
    dataset = dataset_dir / f"{mesh_path.stem}.npz"
    if train or not (meta and "box_min" in meta):
        dataset = _dataset(mesh_path, dataset_dir)
        with np.load(dataset) as d:
            box_min, box_max = d["box_min"], d["box_max"]
    else:
        box_min, box_max = meta["box_min"], meta["box_max"]

    trainer = None
    if train:
        from ..live.train import SlangReliefNet, Trainer
        from ._utils import elapsed

        with elapsed("compiling training shaders"):
            net = SlangReliefNet(config, weights=weights)
        trainer = Trainer(net, dataset, lr=lr, batch=batch, seed=seed)

    from ..live.window import run

    typer.echo(f"network {config}" + (f" from {model_dir / META_FILE}" if meta else " (new)"))
    run(config, weights, box_min, box_max, trainer=trainer, save_dir=out_dir / mesh_path.stem)
