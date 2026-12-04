"""Device creation and GPU weight I/O — torch-free, safe to import from the viewer."""

import json
from itertools import pairwise
from pathlib import Path

import numpy as np
import slangpy as spy

SHADERS_DIR = Path(__file__).parents[2] / "shaders"
SHADER_PROGRAM_ENTRYPOINT = "gfx.slang"
NET_SHADER = "neuralshading.slang"  # the network's sizes are constants there (NET_FREQS, ...)

WEIGHTS_FILE = "weights.bin"
META_FILE = "meta.json"
RAY_DIMS = 6
OUTPUTS = 2


def create_device(**kwargs) -> spy.Device:
    """A device that can compile the project's shaders: neuralshading.slang imports SlangPy's
    `slangpy` module, so its shader path is on the include path."""
    return spy.Device(
        compiler_options={"include_paths": [spy.SHADER_PATH, SHADERS_DIR]}, **kwargs
    )


def weight_count(freqs: int, hidden: int, depth: int) -> int:
    sizes = [RAY_DIMS * (1 + 2 * freqs)] + [hidden] * depth + [OUTPUTS]
    return sum(a * b + b for a, b in pairwise(sizes))


def shader_net_sizes(device: spy.Device) -> dict:
    """{freqs, hidden, depth} compiled into shaders/neuralshading.slang."""
    module = spy.Module.load_from_file(device, str(SHADERS_DIR / NET_SHADER))
    s = module.netSizes()
    return {"freqs": int(s.x), "hidden": int(s.y), "depth": int(s.z)}


def check_config(freqs: int, hidden: int, depth: int, device: spy.Device) -> None:
    """Refuse a network whose sizes differ from the constants in shaders/neuralshading.slang."""
    shader = shader_net_sizes(device)
    config = {"freqs": freqs, "hidden": hidden, "depth": depth}
    if config != shader:
        raise ValueError(
            f"network {config} does not match shaders/{NET_SHADER} {shader}: "
            "change NET_FREQS / NET_HIDDEN / NET_DEPTH there, or train with its sizes"
        )


def save_gpu_weights(layers: list[tuple[np.ndarray, np.ndarray]], meta: dict, out: Path) -> None:
    """`layers`: (W (out, in) as in torch, b (out,)) per Linear, in order."""
    chunks = [a for w, b in layers for a in (w.T.reshape(-1), b.reshape(-1))]
    np.concatenate(chunks).astype(np.float32).tofile(out / WEIGHTS_FILE)
    (out / META_FILE).write_text(json.dumps(meta, indent=2))


def load_gpu_weights(model_dir: Path, device: spy.Device) -> tuple[np.ndarray, dict]:
    """Weights and meta.json of a trained model, checked against the shader's sizes."""
    meta = json.loads((model_dir / META_FILE).read_text())
    freqs, hidden, depth = meta["freqs"], meta["hidden"], meta["depth"]
    check_config(freqs, hidden, depth, device)
    weights = np.fromfile(model_dir / WEIGHTS_FILE, dtype=np.float32)
    expected = weight_count(freqs, hidden, depth)
    if weights.size != expected:
        raise ValueError(
            f"{model_dir / WEIGHTS_FILE}: {weights.size} floats, config {meta} needs {expected}"
        )
    return weights, meta
