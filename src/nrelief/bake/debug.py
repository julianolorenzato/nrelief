"""Debug output: save baked layers as images to inspect them. Nothing reads these back."""

from pathlib import Path

import numpy as np
import open3d as o3d


def export_png(layers, out_dir: Path) -> int:
    """Save one PNG per axis and layer of a bake (bake.core.bake); return how many were saved.

    depth_axis{a}_hit{k}.png is 16-bit; albedo/normal_axis{a}_hit{k}.png are RGBA 8-bit.
    Lossy (quantized depth and normals): the .npz cache is the real output.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for axis, maps in enumerate(layers):
        depth = maps["depth"]
        for k in range(depth.shape[2]):
            # z em [0, 1] -> uint16; texel sem hit (inf) vira 65535.
            img = np.where(np.isinf(depth[..., k]), 1.0, depth[..., k])
            img = np.rint(np.clip(img, 0.0, 1.0) * 65535).astype(np.uint16)
            path = out_dir / f"depth_axis{axis}_hit{k}.png"
            o3d.io.write_image(path, o3d.geometry.Image(np.ascontiguousarray(img)))
            saved += 1
            # Albedo/normal amostrados por camada, RGBA 8-bit (alpha 0 = sem hit).
            for name in ("albedo", "normal"):
                if maps[name] is not None:
                    path = out_dir / f"{name}_axis{axis}_hit{k}.png"
                    img = np.ascontiguousarray(maps[name][:, :, k])
                    o3d.io.write_image(path, o3d.geometry.Image(img))
                    saved += 1
    return saved
