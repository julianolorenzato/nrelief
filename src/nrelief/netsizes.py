"""The sizes a network can have, and where each size's model lives. No heavy imports: the CLI uses
this before deciding to load SlangPy or PyTorch."""

from pathlib import Path

# name -> encoding frequencies, hidden width, hidden layers. Must be the same list as the
# typealiases in shaders/neuralshading.slang (Net32x2, ...), each with its fragment entry point in
# shaders/gfx.slang (fragmentNet32x2, ...).
NET_SIZES = {
    "32x2": {"freqs": 8, "hidden": 32, "depth": 2},
    "48x2": {"freqs": 8, "hidden": 48, "depth": 2},
    "64x2": {"freqs": 8, "hidden": 64, "depth": 2},
}
DEFAULT_NET_SIZE = "64x2"


def check_size(size: str) -> str:
    if size not in NET_SIZES:
        raise ValueError(f"unknown network size {size!r}: choose one of {', '.join(NET_SIZES)}")
    return size


def size_dir(model_dir: Path, mesh_stem: str, size: str) -> Path:
    """Folder of the model of `size` for one mesh: <model_dir>/<mesh>/<size>/."""
    return model_dir / mesh_stem / check_size(size)
