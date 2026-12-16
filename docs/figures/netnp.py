"""Evaluate a trained network (weights.bin) in numpy: same encoding and layers as
shaders/neuralshading.slang (MLP::evaluate + netEval). Used by the slide figures."""
import numpy as np
from itertools import pairwise
from pathlib import Path
from nrelief.config import load_gpu_weights

def load_net(size="64x2"):
    w, meta = load_gpu_weights(Path("out/model/garden_gnome_4k") / size)
    widths = meta["size"].widths
    layers, o = [], 0
    for a, b in pairwise(widths):
        W = w[o:o + a * b].reshape(a, b); o += a * b
        layers.append((W, w[o:o + b])); o += b
    return layers

def net_eval(layers, entry, dirs, freqs=8):
    """Same as MLP::evaluate + netEval: (hit logit, t in [0,1])."""
    p = np.concatenate([2 * entry - 1, dirs], 1)
    s = (2.0 ** np.arange(freqs)) * np.pi
    x = p[:, None, :] * s[:, None]
    h = np.concatenate([p, np.stack([np.sin(x), np.cos(x)], 2).reshape(len(p), -1)], 1)
    for i, (W, b) in enumerate(layers):
        h = h @ W + b
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h[:, 0], 1 / (1 + np.exp(-h[:, 1]))
