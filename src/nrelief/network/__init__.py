"""Neural model and its training (`nrelief train`)."""

from pathlib import Path


def run(out_dir: Path, epochs: int, lr: float) -> None:
    from .train import train  # torch is heavy: import only when training

    train(out_dir=out_dir, epochs=epochs, lr=lr)
