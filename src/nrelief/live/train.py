"""Train the Slang relief network from PyTorch: the network runs in Slang (SlangPy), the loss, Adam
and the learning-rate schedule are PyTorch. Used offline (`nrelief live train`) and step by step by
the live viewer (window.py)."""

import time
from pathlib import Path

import numpy as np
import torch

from ..network.train import VAL_FRACTION, evaluate, load_dataset, loss_terms
from .net import create_device, init_weights, load_module, save_weights


class SlangReliefNet(torch.nn.Module):
    """Ray (entry, dir) -> (N, 2) raw outputs (hit logit, t logit), computed by `reliefNetTrain` in
    shaders/neuralshading.slang. SlangPy records the call in torch autograd: loss.backward() runs
    the Slang backward pass and accumulates into `params.grad`.

    Same call signature as network/net.Net, so network/train.loss_terms and evaluate work on it."""

    def __init__(self, config: dict, weights: np.ndarray | None = None, seed: int = 0):
        super().__init__()
        self.config = dict(config)
        if weights is None:
            weights = init_weights(config, seed)
        self.spy_device = create_device(config, torch_device=True)
        self.module = load_module(self.spy_device, config)
        self.params = torch.nn.Parameter(torch.from_numpy(np.array(weights, np.float32)).cuda())

    def forward(self, entry: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        return self.module.reliefNetTrain(
            weights=self.params, entry=entry.contiguous(), dir=dirs.contiguous()
        )

    def weights(self) -> np.ndarray:
        return self.params.detach().cpu().numpy()


class Trainer:
    """Adam on random batches of the ray dataset (sampled with replacement, so steps can be taken
    one at a time by the viewer). `total_steps` > 0 enables a cosine decay of the learning rate
    to 0 over that many steps; 0 keeps it constant (live training has no planned end)."""

    def __init__(
        self,
        net: SlangReliefNet,
        dataset_path: Path,
        lr: float = 5e-3,
        batch: int = 4096,
        total_steps: int = 0,
        seed: int = 0,
    ):
        self.net, self.batch, self.dataset_path = net, batch, dataset_path
        data, self.resolution = load_dataset(dataset_path)
        with np.load(dataset_path) as d:
            self.box_min, self.box_max = d["box_min"].tolist(), d["box_max"].tolist()

        gen = torch.Generator().manual_seed(seed)
        n = len(data["hit"])
        perm = torch.randperm(n, generator=gen)
        n_val = max(1, int(n * VAL_FRACTION))
        self.val = {k: v[perm[:n_val]].cuda() for k, v in data.items()}
        self.train = {k: v[perm[n_val:]].cuda() for k, v in data.items()}
        self.n_train = n - n_val

        self.opt = torch.optim.Adam(net.parameters(), lr=lr)
        self.sched = (
            torch.optim.lr_scheduler.CosineAnnealingLR(self.opt, T_max=total_steps)
            if total_steps > 0
            else None
        )
        self.steps = 0
        self.last_loss = float("nan")

    def step(self) -> float:
        idx = torch.randint(self.n_train, (self.batch,), device="cuda")
        loss, _, _ = loss_terms(self.net, {k: v[idx] for k, v in self.train.items()})
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        if self.sched is not None:
            self.sched.step()
        self.steps += 1
        self.last_loss = float(loss.detach())
        return self.last_loss

    def evaluate(self) -> dict:
        return evaluate(self.net, self.val, self.resolution, self.batch * 4)

    def meta(self, metrics: dict | None = None) -> dict:
        return {
            **self.net.config,
            "backend": "slang",
            "dataset": str(self.dataset_path),
            "steps": self.steps,
            "box_min": self.box_min,
            "box_max": self.box_max,
            **({"val": metrics} if metrics else {}),
        }

    def save(self, out_dir: Path, metrics: dict | None = None) -> None:
        save_weights(self.net.weights(), self.meta(metrics), out_dir)

    def fit(self, epochs: int, log=print) -> dict:
        """`epochs` passes worth of steps (n_train / batch each), logging after each one."""
        steps_per_epoch = max(1, self.n_train // self.batch)
        log(
            f"{self.n_train} train / {len(self.val['hit'])} val rays, "
            f"{self.net.params.numel()} params, config {self.net.config}"
        )
        metrics = {}
        for epoch in range(epochs):
            start, total = time.perf_counter(), 0.0
            for _ in range(steps_per_epoch):
                total += self.step()
            torch.cuda.synchronize()
            spent = time.perf_counter() - start
            metrics = self.evaluate()
            log(
                f"epoch {epoch + 1:3d}/{epochs}  loss {total / steps_per_epoch:.4f}  "
                f"val hit acc {100 * metrics['hit_accuracy']:.2f}%  "
                f"hit err median {metrics['texel_err_median']:.2f} / p95 "
                f"{metrics['texel_err_p95']:.2f} texels  "
                f"({spent:.1f}s, {steps_per_epoch / spent:.1f} steps/s)"
            )
        return metrics
