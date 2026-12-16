"""Train the neural relief search of one mesh on its ray dataset (`nrelief net train`).

The network is the one in shaders/neuralshading.slang, the code the fragment shader renders with.
Its forward pass (netForward<size>) is called from PyTorch through SlangPy on CUDA; SlangPy's
autodiff gives PyTorch the gradient of the weights, and the loss and Adam are plain PyTorch.
The weights are one flat tensor in the shader's layout, saved as is to weights.bin.
"""

import functools
import json
import math
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import slangpy as spy
import torch
import torch.nn.functional as F

from ..config import (
    META_FILE,
    NET_FREQS,
    NET_SHADER,
    WEIGHTS_FILE,
    NetSize,
)
from ..gfx.device import create_device

VAL_FRACTION = 0.02
# Weight of the hit-point error (box units, ~1e-3 per texel at 1024) against the hit BCE.
T_WEIGHT = 10.0


@functools.cache
def _module() -> spy.Module:
    """The network shader on a CUDA device sharing PyTorch's context (one per process)."""
    torch.cuda.init()
    torch.cuda.current_device()
    torch.cuda.current_stream()
    device = create_device(
        type=spy.DeviceType.cuda,
        existing_device_handles=spy.get_cuda_current_context_native_handles(),
    )
    return spy.Module.load_from_file(device, NET_SHADER)


def load_network(size: NetSize):
    """netForward<size> of the shader. The first run of a size compiles its backward pass (up to
    a few minutes); the compiled kernels are cached on disk (config.CACHE_DIR)."""
    return getattr(_module(), f"netForward{size}")


def init_weights(size: NetSize) -> torch.nn.Parameter:
    """Flat weights in the shader's layout, uniform in +-1/sqrt(fan_in) per layer (PyTorch's
    default Linear init)."""
    parts = []
    for n_in, n_out in pairwise(size.widths):
        bound = 1.0 / math.sqrt(n_in)
        parts.append(torch.empty(n_in * n_out + n_out).uniform_(-bound, bound))
    return torch.nn.Parameter(torch.cat(parts).cuda())


def segment_lengths(entry: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Length, in box units, of each ray's segment inside the unit box from its entry point."""
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_t = np.where(dirs > 0, (1.0 - entry) / dirs, np.where(dirs < 0, -entry / dirs, np.inf))
    return np.maximum(exit_t.min(axis=1), 0.0).astype(np.float32)


def load_dataset(path: Path) -> tuple[dict, int]:
    """The rays of `path` as CUDA tensors, and the bake resolution (texels per side)."""
    with np.load(path) as d:
        entry, dirs = d["entry"], d["dir"]
        data = {
            "entry": entry,
            "dir": dirs,
            "hit": d["hit"].astype(np.float32),
            "t": d["t"],
            "seg": segment_lengths(entry, dirs),
            "boundary": d["boundary"],  # ray from the silhouette sampler
        }
        resolution = int(d["resolution"])
    return {k: torch.from_numpy(np.ascontiguousarray(v)).cuda() for k, v in data.items()}, resolution


def hit_error(out: torch.Tensor, b: dict) -> torch.Tensor:
    """Per-ray distance, in box units, between the predicted and the true hit point."""
    return (torch.sigmoid(out[:, 1]) - b["t"]).abs() * b["seg"]


def _metrics(pred_hit: np.ndarray, true_hit: np.ndarray, err: np.ndarray, resolution: int) -> dict:
    """Hit accuracy, and the hit-point error in texels over rays that hit in both."""
    if not pred_hit.size:
        return {"hit_accuracy": np.nan, "texel_err_median": np.nan, "texel_err_p95": np.nan}
    texels = err[pred_hit & true_hit] * resolution
    med, p95 = np.percentile(texels, [50, 95]) if texels.size else (np.nan, np.nan)
    return {
        "hit_accuracy": float((pred_hit == true_hit).mean()),
        "texel_err_median": float(med),
        "texel_err_p95": float(p95),
    }


@torch.no_grad()
def evaluate(forward, weights: torch.Tensor, rays: dict, resolution: int, batch: int) -> dict:
    """Metrics on the uniform rays and, under "boundary", on the rays near silhouettes."""
    outs = [
        forward(weights, rays["entry"][s : s + batch], rays["dir"][s : s + batch])
        for s in range(0, len(rays["hit"]), batch)
    ]
    out = torch.cat(outs)
    pred = (out[:, 0] > 0).cpu().numpy()
    err = hit_error(out, rays).cpu().numpy()
    true = rays["hit"].cpu().numpy() > 0.5
    boundary = rays["boundary"].cpu().numpy()
    metrics = _metrics(pred[~boundary], true[~boundary], err[~boundary], resolution)
    if boundary.any():
        metrics["boundary"] = _metrics(pred[boundary], true[boundary], err[boundary], resolution)
    return metrics


def train(
    dataset_path: Path,
    out_dir: Path,
    size: NetSize,
    epochs: int = 30,
    lr: float = 5e-3,
    batch: int = 4096,
    seed: int = 0,
    log=print,
) -> dict:
    """Train the network of `size` on `dataset_path` (.npz from
    `nrelief net dataset`) and write weights.bin and meta.json to `out_dir`. Returns the final
    validation metrics."""
    torch.manual_seed(seed)
    forward = load_network(size)
    data, resolution = load_dataset(dataset_path)

    n = len(data["hit"])
    perm = torch.randperm(n, device="cuda")
    n_val = max(1, int(n * VAL_FRACTION))
    n_tr = n - n_val
    val = {k: v[perm[:n_val]] for k, v in data.items()}
    tr = {k: v[perm[n_val:]] for k, v in data.items()}

    weights = init_weights(size)
    opt = torch.optim.Adam([weights], lr=lr)
    steps = epochs * ((n_tr + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    log(f"{n_tr} train / {n_val} val rays, {weights.numel()} weights, network {size}")

    start = time.perf_counter()
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        order = torch.randperm(n_tr, device="cuda")
        total = 0.0
        for s in range(0, n_tr, batch):
            b = {k: v[order[s : s + batch]] for k, v in tr.items()}
            out = forward(weights, b["entry"], b["dir"])
            loss = F.binary_cross_entropy_with_logits(out[:, 0], b["hit"])
            hits = b["hit"] > 0.5
            if hits.any():  # t only means something where the search hit
                loss = loss + T_WEIGHT * hit_error(out, b)[hits].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(b["hit"])
        metrics = evaluate(forward, weights, val, resolution, batch * 4)
        sil = metrics.get("boundary")
        log(
            f"epoch {epoch + 1:3d}/{epochs}  loss {total / n_tr:.4f}  "
            f"val hit acc {100 * metrics['hit_accuracy']:.2f}%  "
            + (f"(silhouette {100 * sil['hit_accuracy']:.2f}%)  " if sil else "")
            + f"hit err median {metrics['texel_err_median']:.2f} / p95 "
            f"{metrics['texel_err_p95']:.2f} texels  ({time.perf_counter() - epoch_start:.1f}s)"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    weights.detach().cpu().numpy().astype(np.float32).tofile(out_dir / WEIGHTS_FILE)
    sample = {k: v[perm[n_val : 2 * n_val]] for k, v in data.items()}  # training rays
    meta = {
        "size": size, "freqs": NET_FREQS, "hidden": size.hidden, "depth": size.depth,
        "params": weights.numel(), "dataset": str(dataset_path),
        "epochs": epochs, "lr": lr, "batch": batch, "seed": seed,
        "train": {
            "rays": n_tr,
            "seconds": time.perf_counter() - start,
            "loss": total / n_tr if epochs else None,
            "metrics": evaluate(forward, weights, sample, resolution, batch * 4),
        },
        "val_rays": n_val,
        "val": metrics,
    }
    (out_dir / META_FILE).write_text(json.dumps(meta, indent=2))
    return metrics
