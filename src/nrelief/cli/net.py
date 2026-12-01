"""`nrelief net`: the neural network (training and its outputs)."""

from pathlib import Path

import typer

from ._utils import remove_outputs

app = typer.Typer(
    help="Neural network: train it, or clear what training wrote.",
    no_args_is_help=True,
)

OUT_DIR = "out/model"
# Everything `nrelief net train` writes into --out-dir (see network/train.py).
OUTPUT_FILES = ("checkpoint.pt", "weights.bin", "meta.json")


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
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask to confirm."),
):
    """Delete the files training wrote to --out-dir (lists them and asks first)."""
    remove_outputs([out_dir / f for f in OUTPUT_FILES], out_dir, yes)
