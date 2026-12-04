"""Train the neural relief search of one mesh on its ray dataset (`nrelief net train`)."""

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..infra import save_gpu_weights
from ..netsizes import DEFAULT_NET_SIZE, NET_SIZES, check_size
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
            # Rays from the silhouette sampler; datasets made before it have none.
            "boundary": d["boundary"] if "boundary" in d.files else np.zeros(len(entry), bool),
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
def evaluate(model: Net, val: dict, resolution: int, batch: int) -> dict:
    """Metrics on the uniform validation rays (comparable across datasets) and, under
    "boundary", on the rays near silhouettes when the dataset has some."""
    model.eval()
    preds, errs, n = [], [], len(val["hit"])
    for s in range(0, n, batch):
        b = {k: v[s : s + batch] for k, v in val.items()}
        out = model(b["entry"], b["dir"])
        preds.append(out[:, 0] > 0)
        errs.append((torch.sigmoid(out[:, 1]) - b["t"]).abs() * b["seg"])
    model.train()
    pred = torch.cat(preds).cpu().numpy()
    err = torch.cat(errs).cpu().numpy()
    true = val["hit"].cpu().numpy() > 0.5
    boundary = val["boundary"].cpu().numpy()
    uniform = ~boundary
    metrics = _metrics(pred[uniform], true[uniform], err[uniform], resolution)
    if boundary.any():
        metrics["boundary"] = _metrics(pred[boundary], true[boundary], err[boundary], resolution)
    return metrics


def _eta(spent: float, done: int, total: int) -> str:
    left = spent / done * (total - done)
    return f"{int(left // 60)}m{int(left % 60):02d}s"


def train(
    dataset_path: Path,
    out_dir: Path,
    size: str = DEFAULT_NET_SIZE,
    epochs: int = 30,
    lr: float = 5e-3,
    batch: int = 4096,
    seed: int = 0,
    log=print,
) -> dict:
    """Train a network of `size` (a key of netsizes.NET_SIZES) on `dataset_path` (.npz from
    `nrelief net dataset`) and write checkpoint.pt, weights.bin and meta.json to `out_dir`.
    Returns the final validation metrics."""
    sizes = NET_SIZES[check_size(size)]
    torch.manual_seed(seed)
    data, resolution = load_dataset(dataset_path)

    n = len(data["hit"])
    perm = torch.randperm(n)
    n_val = max(1, int(n * VAL_FRACTION))
    val = {k: v[perm[:n_val]] for k, v in data.items()}
    tr = {k: v[perm[n_val:]] for k, v in data.items()}
    n_tr = n - n_val

    # A sample of the training rays as big as the validation set: the same metrics on both show
    # how much the network fits its training data better than unseen rays (the overfitting gap).
    train_sample = {k: v[perm[n_val : 2 * n_val]] for k, v in data.items()}

    model = Net(**sizes)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    steps_per_epoch = (n_tr + batch - 1) // batch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    log(f"{n_tr} train / {n_val} val rays, {params} params, config {model.config()}")

    metrics = {}
    history = []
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
        sil = metrics.get("boundary")
        history.append({
            "epoch": epoch + 1,
            "loss": total / n_tr,
            "val_hit_accuracy": metrics["hit_accuracy"],
            "val_silhouette_accuracy": sil["hit_accuracy"] if sil else None,
            "val_texel_err_median": metrics["texel_err_median"],
        })
        log(
            f"epoch {epoch + 1:3d}/{epochs}  loss {total / n_tr:.4f}  "
            f"val hit acc {100 * metrics['hit_accuracy']:.2f}%  "
            + (f"(silhouette {100 * sil['hit_accuracy']:.2f}%)  " if sil else "")
            + f"hit err median {metrics['texel_err_median']:.2f} / p95 "
            f"{metrics['texel_err_p95']:.2f} texels  ({time.perf_counter() - start:.1f}s, "
            f"ETA {_eta(time.perf_counter() - train_start, epoch + 1, epochs)})"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config(), "state": model.state_dict()}, out_dir / CHECKPOINT_FILE)
    layers = [(m.weight.detach().numpy(), m.bias.detach().numpy()) for m in model.linears()]
    train_seconds = time.perf_counter() - train_start
    meta = {
        **model.config(), "size": size, "params": params, "dataset": str(dataset_path),
        "epochs": epochs, "lr": lr, "batch": batch, "seed": seed,
        "train": {
            "rays": n_tr,
            "seconds": train_seconds,
            "loss": history[-1]["loss"] if history else None,
            # Same metrics as "val", on a sample of training rays (see train_sample).
            "metrics": evaluate(model, train_sample, resolution, batch * 4),
        },
        "val_rays": n_val,
        "val": metrics,
        "history": history,
    }
    save_gpu_weights(layers, meta, out_dir)
    return metrics
