from pathlib import Path

import typer

from ..paths import MODEL_DIR


def train(
    out_dir: Path = typer.Option(
        MODEL_DIR, help="Directory for checkpoint.pt, weights.bin and meta.json."
    ),
    epochs: int = typer.Option(1, min=1, help="Number of training epochs."),
    lr: float = typer.Option(1e-3, help="Learning rate."),
):
    """Train the model; save the checkpoint and the GPU weights (weights.bin, meta.json)."""
    from ..network import run

    run(out_dir, epochs, lr)
