"""Device creation, network sizes and GPU weight I/O — torch-free, safe to import from the viewer."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import slangpy as spy

from .netsizes import NET_SIZES

SHADERS_DIR = Path(__file__).parents[2] / "shaders"
# Compiled shaders, kept between runs (git-ignored with the rest of out/; delete to rebuild).
CACHE_DIR = Path(__file__).parents[2] / "out" / "cache"
SHADER_PROGRAM_ENTRYPOINT = "gfx.slang"
NET_SHADER = "neuralshading.slang"

WEIGHTS_FILE = "weights.bin"
META_FILE = "meta.json"
RAY_DIMS = 6
OUTPUTS = 2

NO_NET_FRAGMENT = "fragmentMain"  # gfx.slang entry point without a network

# Networks with at most this many weights read them from constant memory (netConstWeights);
# must match NET_CONSTANT_FLOATS in shaders/neuralshading.slang.
NET_CONSTANT_FLOATS = 4 * 3968


def fragment_entry(size: str | None) -> str:
    """gfx.slang's fragment entry point for a network of `size` (None: no network)."""
    return NO_NET_FRAGMENT if size is None else f"fragmentNet{size}"


def constant_weights(weights: np.ndarray) -> np.ndarray | None:
    """`weights` as the float4 rows of netConstWeights (the whole array, zero-padded), or None
    when the network is too big for constant memory (the shader then reads netWeights)."""
    if weights.size > NET_CONSTANT_FLOATS:
        return None
    rows = np.zeros(NET_CONSTANT_FLOATS, np.float32)
    rows[: weights.size] = weights
    return rows.reshape(-1, 4)


def create_device(**kwargs) -> spy.Device:
    """A device that can compile the project's shaders: neuralshading.slang imports SlangPy's
    `slangpy` module, so its shader path is on the include path.

    Compiled Slang modules and shaders are cached on disk in CACHE_DIR, so a later run with the
    same shaders and options reuses them instead of compiling again (the network is unrolled
    into the shader, which takes minutes to compile). A changed shader is compiled again."""
    return spy.Device(
        compiler_options={"include_paths": [spy.SHADER_PATH, SHADERS_DIR]},
        module_cache_path=CACHE_DIR / "modules",
        shader_cache_path=CACHE_DIR / "shaders",
        **kwargs,
    )


def weight_count(freqs: int, hidden: int, depth: int) -> int:
    sizes = [RAY_DIMS * (1 + 2 * freqs)] + [hidden] * depth + [OUTPUTS]
    return sum(a * b + b for a, b in pairwise(sizes))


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
