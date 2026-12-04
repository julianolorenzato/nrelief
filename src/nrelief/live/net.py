"""Devices, shader module and weight files of the Slang relief network (shaders/neuralshading.slang).
Torch-free (torch is imported lazily), so the viewer can start without it.

Weights are one flat float32 vector in the layout of network/gpu.py (per layer: W transposed, then
the bias), so weights.bin files from `nrelief net train` and from this package are interchangeable.
"""

import json
from pathlib import Path

import numpy as np
import slangpy as spy

from ..network.gpu import META_FILE, WEIGHTS_FILE, check_config, weight_count

SHADERS_DIR = Path(__file__).parents[3] / "shaders"
SHADER = "neuralshading.slang"

# Small enough to train interactively (2882 weights); the offline default is network/train.py's.
LIVE_CONFIG = {"freqs": 4, "hidden": 32, "depth": 2}

def shader_defines(config: dict) -> dict[str, str]:
    """Compile-time sizes of shaders/neuralshading.slang."""
    return {
        "NET_FREQS": str(config["freqs"]),
        "NET_HIDDEN": str(config["hidden"]),
        "NET_DEPTH": str(config["depth"]),
    }


def create_device(config: dict, torch_device: bool = False) -> spy.Device:
    """A device whose shaders are compiled for `config`.

    torch_device=True: a CUDA device sharing PyTorch's CUDA context (what
    spy.create_torch_device does, plus the network defines), for training. Otherwise the default
    graphics device (Vulkan on Linux), for the window."""
    options = {"include_paths": [spy.SHADER_PATH, SHADERS_DIR], "defines": shader_defines(config)}
    if not torch_device:
        return spy.Device(compiler_options=options)

    import torch

    torch.cuda.init()
    torch.cuda.current_device()
    torch.cuda.current_stream()
    return spy.Device(
        type=spy.DeviceType.cuda,
        compiler_options=options,
        existing_device_handles=spy.get_cuda_current_context_native_handles(),
    )


def load_module(device: spy.Device, config: dict) -> spy.Module:
    module = spy.Module.load_from_file(device, SHADER)
    expected = weight_count(config["freqs"], config["hidden"], config["depth"])
    if module.paramCount() != expected:
        raise RuntimeError(f"{SHADER} has {module.paramCount()} weights, config needs {expected}")
    return module


def init_weights(config: dict, seed: int = 0) -> np.ndarray:
    """Initial weights: those of a fresh torch Net (PyTorch's default Linear init), flattened."""
    import torch

    from ..network.net import Net

    torch.manual_seed(seed)
    net = Net(**config)
    return np.concatenate(
        [a for m in net.linears() for a in (m.weight.detach().numpy().T.ravel(), m.bias.detach().numpy())]
    ).astype(np.float32)


def save_weights(weights: np.ndarray, meta: dict, out_dir: Path) -> None:
    """Write weights.bin + meta.json (same files as network/gpu.save_gpu_weights)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.ascontiguousarray(weights, dtype=np.float32).tofile(out_dir / WEIGHTS_FILE)
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2))


def config_of(meta: dict) -> dict:
    config = {k: int(meta[k]) for k in ("freqs", "hidden", "depth")}
    check_config(**config)
    return config
