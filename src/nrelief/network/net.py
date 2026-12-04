"""Neural relief search: ray (box entry point, direction) -> (hit logit, t).

The same network runs in the fragment shader (shaders/neuralshading.slang, `netEval`): any change
to the encoding or the layer layout here must be mirrored there. Its sizes are one of
netsizes.NET_SIZES, each a `MLP<FREQS, HIDDEN, DEPTH>` typealias in the shader.
"""

import math

import torch
from torch import nn

RAY_DIMS = 6  # entry (3) + dir (3)
OUTPUTS = 2  # hit logit, t (pre-sigmoid)


def encode(entry: torch.Tensor, dirs: torch.Tensor, freqs: int) -> torch.Tensor:
    """Frequency (NeRF-style) encoding of the rays: p = (2 * entry - 1, dir), in [-1, 1]^6, then
    [p, for k in 0..freqs-1: sin(2^k pi p), cos(2^k pi p)] -> (N, 6 + 12 * freqs).

    Without it an MLP only learns a blurry version of the hit function (spectral bias); the high
    frequencies let it follow the surface detail."""
    p = torch.cat([2.0 * entry - 1.0, dirs], dim=1)  # (N, 6)
    if freqs == 0:
        return p
    scale = (2.0 ** torch.arange(freqs, dtype=p.dtype, device=p.device)) * math.pi
    x = p[:, None, :] * scale[:, None]  # (N, freqs, 6)
    sincos = torch.stack([torch.sin(x), torch.cos(x)], dim=2)  # (N, freqs, 2, 6)
    return torch.cat([p, sincos.flatten(1)], dim=1)


def input_size(freqs: int) -> int:
    return RAY_DIMS * (1 + 2 * freqs)


class Net(nn.Module):
    """Encoding -> `depth` hidden ReLU layers of width `hidden` -> (hit logit, t logit).

    The hit is `logit > 0`; t (position of the hit along the in-box segment, in [0, 1]) is
    `sigmoid` of the second output."""

    def __init__(self, freqs: int = 8, hidden: int = 128, depth: int = 3):
        super().__init__()
        self.freqs, self.hidden, self.depth = freqs, hidden, depth
        sizes = [input_size(freqs)] + [hidden] * depth + [OUTPUTS]
        layers: list[nn.Module] = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.ReLU())
        self.net = nn.Sequential(*layers)

    def config(self) -> dict:
        return {"freqs": self.freqs, "hidden": self.hidden, "depth": self.depth}

    def linears(self) -> list[nn.Linear]:
        return [m for m in self.net if isinstance(m, nn.Linear)]

    def forward(self, entry: torch.Tensor, dirs: torch.Tensor) -> torch.Tensor:
        """(N, 2) raw outputs: hit logit, t logit."""
        return self.net(encode(entry, dirs, self.freqs))
