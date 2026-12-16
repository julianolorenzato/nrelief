"""Project configuration: paths, network sizes and GPU weight I/O.

Cheap to import (no SlangPy, no PyTorch): the CLI reads NetSize for its arguments before it
decides to load either. The device that compiles the shaders is in gfx/device.py."""

import json
from enum import StrEnum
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
RAY_DIMS = 6  # ray entry point (3) + direction (3)
OUTPUTS = 2  # hit logit, t logit
NET_FREQS = 8  # frequencies of the input encoding, the same for every size


class NetSize(StrEnum):
    """A network size, "<hidden width>x<hidden layers>". The value names the model folder and the
    shader's netForward<size> and fragmentNet<size>. Must be the same list as the typealiases in
    shaders/neuralshading.slang (Net32x2 = MLP<NET_FREQS, 32, 2>, ...)."""

    N32X2 = "32x2"
    N48X2 = "48x2"
    N64X2 = "64x2"

    @property
    def hidden(self) -> int:
        return int(self.split("x")[0])

    @property
    def depth(self) -> int:
        return int(self.split("x")[1])

    @property
    def widths(self) -> list[int]:
        """Input width of the first layer (the encoded ray, 102) and output width of every layer:
        each consecutive pair (n_in, n_out) is one layer with weights, e.g. [102, 32, 32, 2] is 3
        layers. The encoding itself has no weights."""
        return [RAY_DIMS * (1 + 2 * NET_FREQS)] + [self.hidden] * self.depth + [OUTPUTS]

    @property
    def weight_count(self) -> int:
        """Floats in weights.bin: W and b of each layer."""
        return sum(n_in * n_out + n_out for n_in, n_out in pairwise(self.widths))

NO_NET_FRAGMENT = "fragmentMain"  # gfx.slang entry point without a network

# Capacity of netWeights, the constant buffer every network's weights are read from (64 KiB); no
# network may have more weights. Must match `float4 w[4096]` in shaders/neuralshading.slang.
NET_CONSTANT_FLOATS = 4 * 4096


def size_dir(model_dir: Path, mesh_stem: str, size: NetSize) -> Path:
    """Folder of the model of `size` for one mesh: <model_dir>/<mesh>/<size>/."""
    return model_dir / mesh_stem / size


def fragment_entry(size: NetSize | None) -> str:
    """gfx.slang's fragment entry point for a network of `size` (None: no network)."""
    return NO_NET_FRAGMENT if size is None else f"fragmentNet{size}"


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


def load_gpu_weights(model_dir: Path) -> tuple[np.ndarray, dict]:
    """Weights (flat, the shader's layout) and meta.json written by network/train.py.
    meta["size"] is its NetSize."""
    meta = json.loads((model_dir / META_FILE).read_text())
    size = NetSize(meta["size"])  # ValueError if it is none of the shader's sizes
    weights = np.fromfile(model_dir / WEIGHTS_FILE, dtype=np.float32)
    if weights.size != size.weight_count:
        raise ValueError(
            f"{model_dir / WEIGHTS_FILE}: {weights.size} floats, {size} needs {size.weight_count}"
        )
    return weights, {**meta, "size": size}
