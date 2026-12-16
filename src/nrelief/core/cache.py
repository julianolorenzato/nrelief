"""The bake cache: save the result of bake() to a .npz and load it back."""

import numpy as np


def save_bake(layers, path):
    """Save the result of bake() (one dict per axis) to a compressed .npz at full precision."""
    arrays = {}
    for axis, maps in enumerate(layers):
        for name in ("depth", "albedo", "normal"):
            if maps[name] is not None:
                arrays[f"{name}{axis}"] = maps[name]
    np.savez_compressed(path, **arrays)


def load_bake(path):
    """Load a .npz written by save_bake() back into the structure returned by bake()."""
    with np.load(path) as data:
        return [
            {
                name: data[f"{name}{axis}"] if f"{name}{axis}" in data.files else None
                for name in ("depth", "albedo", "normal")
            }
            for axis in range(3)
        ]
