"""Default output locations. Kept free of heavy imports so the CLI can check them quickly."""

from pathlib import Path

MODEL_DIR = Path("out/model")
BAKE_DIR = Path("out/bake")


def model_files(model_dir: Path) -> list[Path]:
    """Files `nrelief train` writes that the GPU side consumes."""
    return [model_dir / "weights.bin", model_dir / "meta.json"]


def bake_cache(bake_dir: Path, mesh_path: Path) -> Path:
    """Full-precision bake of `mesh_path` written by `nrelief bake` and loaded by `nrelief view`."""
    return bake_dir / f"{mesh_path.stem}.npz"
