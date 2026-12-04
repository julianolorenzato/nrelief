"""GPU weight files read by shaders/neural.slang (torch-free, so the viewer doesn't import torch).

weights.bin: float32, for each Linear layer in order its weights transposed (in x out, row-major:
the outputs of one input are contiguous, the order shaders/neural.slang reads them) then its bias. meta.json: the network config (`freqs`, `hidden`, `depth`) plus training info.
"""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np

WEIGHTS_FILE = "weights.bin"
META_FILE = "meta.json"
# The shader unrolls the whole network (shaders/neural.slang), so its size is capped to keep
# compile time and code size reasonable.
MAX_FREQS = 12
MAX_WIDTH = 128
TILE = 16  # must match NET_TILE in shaders/neural.slang: the hidden width must be a multiple
RAY_DIMS = 6
OUTPUTS = 2


def weight_count(freqs: int, hidden: int, depth: int) -> int:
    sizes = [RAY_DIMS * (1 + 2 * freqs)] + [hidden] * depth + [OUTPUTS]
    return sum(a * b + b for a, b in pairwise(sizes))


def check_config(freqs: int, hidden: int, depth: int) -> None:
    if not 0 <= freqs <= MAX_FREQS:
        raise ValueError(f"freqs={freqs}: the shader supports 0..{MAX_FREQS}")
    if not (TILE <= hidden <= MAX_WIDTH and hidden % TILE == 0):
        raise ValueError(f"hidden={hidden}: the shader needs a multiple of {TILE} up to {MAX_WIDTH}")
    if depth < 1:
        raise ValueError(f"depth={depth}: needs at least one hidden layer")


def save_gpu_weights(layers: list[tuple[np.ndarray, np.ndarray]], meta: dict, out: Path) -> None:
    """`layers`: (W (out, in) as in torch, b (out,)) per Linear, in order."""
    chunks = [a for w, b in layers for a in (w.T.reshape(-1), b.reshape(-1))]
    np.concatenate(chunks).astype(np.float32).tofile(out / WEIGHTS_FILE)
    (out / META_FILE).write_text(json.dumps(meta, indent=2))


def load_gpu_weights(model_dir: Path) -> tuple[np.ndarray, dict]:
    meta = json.loads((model_dir / META_FILE).read_text())
    freqs, hidden, depth = meta["freqs"], meta["hidden"], meta["depth"]
    check_config(freqs, hidden, depth)
    weights = np.fromfile(model_dir / WEIGHTS_FILE, dtype=np.float32)
    expected = weight_count(freqs, hidden, depth)
    if weights.size != expected:
        raise ValueError(
            f"{model_dir / WEIGHTS_FILE}: {weights.size} floats, config {meta} needs {expected}"
        )
    return weights, meta


def shader_defines(meta: dict) -> dict[str, str]:
    """Compile-time sizes of shaders/neural.slang for this network."""
    return {
        "NET_FREQS": str(meta["freqs"]),
        "NET_HIDDEN": str(meta["hidden"]),
        "NET_DEPTH": str(meta["depth"]),
    }
