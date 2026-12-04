"""Train the neural relief search of one mesh on its ray dataset (`nrelief net train`)."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..infra import create_device, save_gpu_weights, shader_net_sizes
from .net import Net

VAL_FRACTION = 0.02
# Weight of the hit-point error (box units, ~1e-3 per texel at 1024) against the hit BCE.
T_WEIGHT = 10.0
CHECKPOINT_FILE = "checkpoint.pt"


def segment_lengths(entry: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Length, in box units, of each ray's segment inside the unit box from its entry point."""
    with np.errstate(divide="ignore", invalid="ignore"):
        exit_t = np.where(dirs > 0, (1.0 - entry) / dirs, np.where(dirs < 0, -entry / dirs, np.inf))
    return np.maximum(exit_t.min(axis=1), 0.0).astype(np.float32)


def load_dataset(path: Path) -> dict:
    with np.load(path) as d:
        entry, dirs = d["entry"], d["dir"]
        data = {
            "entry": entry,
            "dir": dirs,
            "hit": d["hit"].astype(np.float32),
            "t": d["t"],
            "seg": segment_lengths(entry, dirs),
        }
        resolution = int(d["resolution"])
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in data.items()}, resolution


def loss_terms(model: Net, b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(total loss, hit BCE, per-ray hit-point error in box units on true hits)."""
    out = model(b["entry"], b["dir"])
    bce = F.binary_cross_entropy_with_logits(out[:, 0], b["hit"])
    # t only means something where the search hit; elsewhere it's a placeholder (1).
    mask = b["hit"] > 0.5
    err = (torch.sigmoid(out[:, 1]) - b["t"]).abs() * b["seg"]
    t_loss = err[mask].mean() if mask.any() else err.sum() * 0.0
    return bce + T_WEIGHT * t_loss, bce, err[mask]


@torch.no_grad()
def evaluate(model: Net, val: dict, resolution: int, batch: int) -> dict:
    model.eval()
    correct, errs, n = 0, [], len(val["hit"])
    for s in range(0, n, batch):
        b = {k: v[s : s + batch] for k, v in val.items()}
        out = model(b["entry"], b["dir"])
        pred_hit = out[:, 0] > 0
        true_hit = b["hit"] > 0.5
        correct += int((pred_hit == true_hit).sum())
        both = pred_hit & true_hit
        errs.append(((torch.sigmoid(out[:, 1]) - b["t"]).abs() * b["seg"])[both])
    model.train()
    texels = torch.cat(errs).cpu().numpy() * resolution
    med, p95 = (np.percentile(texels, [50, 95]) if texels.size else (np.nan, np.nan))
    return {"hit_accuracy": correct / n, "texel_err_median": float(med), "texel_err_p95": float(p95)}


def _eta(spent: float, done: int, total: int) -> str:
    left = spent / done * (total - done)
    return f"{int(left // 60)}m{int(left % 60):02d}s"


def train(
    dataset_path: Path,
    out_dir: Path,
    epochs: int = 30,
    lr: float = 5e-3,
    batch: int = 4096,
    seed: int = 0,
    log=print,
) -> dict:
    """Train on `dataset_path` (.npz from `nrelief net dataset`) and write checkpoint.pt,
    weights.bin and meta.json to `out_dir`. The network's sizes are the constants of
    shaders/neuralshading.slang. Returns the final validation metrics."""
    sizes = shader_net_sizes(create_device(enable_debug_layers=False))
    torch.manual_seed(seed)
    data, resolution = load_dataset(dataset_path)

    n = len(data["hit"])
    perm = torch.randperm(n)
    n_val = max(1, int(n * VAL_FRACTION))
    val = {k: v[perm[:n_val]] for k, v in data.items()}
    tr = {k: v[perm[n_val:]] for k, v in data.items()}
    n_tr = n - n_val

    model = Net(**sizes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = (n_tr + batch - 1) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    log(
        f"{n_tr} train / {n_val} val rays, {sum(p.numel() for p in model.parameters())} params, "
        f"config {model.config()}"
    )

    metrics = {}
    train_start = time.perf_counter()
    for epoch in range(epochs):
        start = time.perf_counter()
        order = torch.randperm(n_tr)
        total = 0.0
        for s in range(0, n_tr, batch):
            idx = order[s : s + batch]
            loss, _, _ = loss_terms(model, {k: v[idx] for k, v in tr.items()})
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(idx)
        metrics = evaluate(model, val, resolution, batch * 4)
        log(
            f"epoch {epoch + 1:3d}/{epochs}  loss {total / n_tr:.4f}  "
            f"val hit acc {100 * metrics['hit_accuracy']:.2f}%  "
            f"hit err median {metrics['texel_err_median']:.2f} / p95 "
            f"{metrics['texel_err_p95']:.2f} texels  ({time.perf_counter() - start:.1f}s, "
            f"ETA {_eta(time.perf_counter() - train_start, epoch + 1, epochs)})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config(), "state": model.state_dict()}, out_dir / CHECKPOINT_FILE)
    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in model.linears()]
    meta = {**model.config(), "dataset": str(dataset_path), "epochs": epochs, "val": metrics}
    save_gpu_weights(layers, meta, out_dir)
    return metrics
