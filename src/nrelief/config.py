"""Project configuration: paths, network sizes and GPU weight I/O.

Cheap to import (no SlangPy, no PyTorch): the CLI reads NET_SIZES to validate its arguments before
it decides to load either. The device that compiles the shaders is in gfx/device.py."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Paths and files
# ---------------------------------------------------------------------------
SHADERS_DIR = Path(__file__).parents[2] / "shaders"
# Compiled shaders, kept between runs (git-ignored with the rest of out/; delete to rebuild).
CACHE_DIR = Path(__file__).parents[2] / "out" / "cache"
SHADER_PROGRAM_ENTRYPOINT = "gfx.slang"
NET_SHADER = "neuralshading.slang"

WEIGHTS_FILE = "weights.bin"
META_FILE = "meta.json"

# ---------------------------------------------------------------------------
# Network sizes
# ---------------------------------------------------------------------------
# name -> encoding frequencies, hidden width, hidden layers. Must be the same list as the
# typealiases in shaders/neuralshading.slang (Net32x2, ...), each with its fragment entry point in
# shaders/gfx.slang (fragmentNet32x2, ...).
NET_SIZES = {
    "32x2": {"freqs": 8, "hidden": 32, "depth": 2},
    "48x2": {"freqs": 8, "hidden": 48, "depth": 2},
    "64x2": {"freqs": 8, "hidden": 64, "depth": 2},
}
DEFAULT_NET_SIZE = "64x2"

RAY_DIMS = 6
OUTPUTS = 2

NO_NET_FRAGMENT = "fragmentMain"  # gfx.slang entry point without a network

# Capacity of netWeights, the constant buffer every network's weights are read from (64 KiB); no
# network may have more weights. Must match `float4 w[4096]` in shaders/neuralshading.slang.
NET_CONSTANT_FLOATS = 4 * 4096


def check_size(size: str) -> str:
    if size not in NET_SIZES:
        raise ValueError(f"unknown network size {size!r}: choose one of {', '.join(NET_SIZES)}")
    return size


def size_dir(model_dir: Path, mesh_stem: str, size: str) -> Path:
    """Folder of the model of `size` for one mesh: <model_dir>/<mesh>/<size>/."""
    return model_dir / mesh_stem / check_size(size)


def fragment_entry(size: str | None) -> str:
    """gfx.slang's fragment entry point for a network of `size` (None: no network)."""
    return NO_NET_FRAGMENT if size is None else f"fragmentNet{size}"


def weight_count(freqs: int, hidden: int, depth: int) -> int:
    sizes = [RAY_DIMS * (1 + 2 * freqs)] + [hidden] * depth + [OUTPUTS]
    return sum(a * b + b for a, b in pairwise(sizes))


# ---------------------------------------------------------------------------
# GPU weights
# ---------------------------------------------------------------------------
def constant_weights(weights: np.ndarray) -> np.ndarray:
    """`weights` as the float4 rows of the netWeights constant buffer (the whole array, zero-padded)."""
    if weights.size > NET_CONSTANT_FLOATS:
        raise ValueError(
            f"network has {weights.size} weights, constant memory holds {NET_CONSTANT_FLOATS}"
        )
    rows = np.zeros(NET_CONSTANT_FLOATS, np.float32)
    rows[: weights.size] = weights
    return rows.reshape(-1, 4)


def save_gpu_weights(layers: list[tuple[np.ndarray, np.ndarray]], meta: dict, out: Path) -> None:
    """`layers`: (W (out, in) as in torch, b (out,)) per Linear, in order."""
    chunks = [a for w, b in layers for a in (w.T.reshape(-1), b.reshape(-1))]
    np.concatenate(chunks).astype(np.float32).tofile(out / WEIGHTS_FILE)
    (out / META_FILE).write_text(json.dumps(meta, indent=2))


def load_gpu_weights(model_dir: Path) -> tuple[np.ndarray, dict]:
    """Weights and meta.json of a trained model. meta["size"] is its entry of NET_SIZES."""
    meta = json.loads((model_dir / META_FILE).read_text())
    config = {k: meta[k] for k in ("freqs", "hidden", "depth")}
    size = next((name for name, s in NET_SIZES.items() if s == config), None)
    if size is None:
        raise ValueError(
            f"{model_dir}: network {config} is none of the shader's sizes ({', '.join(NET_SIZES)})"
        )
    weights = np.fromfile(model_dir / WEIGHTS_FILE, dtype=np.float32)
    expected = weight_count(**config)
    if weights.size != expected:
        raise ValueError(
            f"{model_dir / WEIGHTS_FILE}: {weights.size} floats, config {config} needs {expected}"
        )
    return weights, {**meta, "size": size}
