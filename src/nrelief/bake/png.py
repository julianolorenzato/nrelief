from pathlib import Path

import numpy as np
import open3d as o3d

from ..gfx.bake import bake, save_bake
from ..gfx.mesh import Mesh
from ..paths import bake_cache


def bake_to_png(
    mesh_path: Path, out_dir: Path, resolution: int, max_hits: int
) -> tuple[int, Path]:
    """Bake `mesh_path`, save the full-precision cache loaded by `nrelief view` and one PNG per
    axis and layer; return the number of images saved and the cache path.

    depth_axis{a}_hit{k}.png is 16-bit; albedo/normal_axis{a}_hit{k}.png are RGBA 8-bit.
    """
    layers = bake(Mesh(mesh_path), resolution=resolution, max_hits=max_hits)

    out_dir.mkdir(parents=True, exist_ok=True)
    cache = bake_cache(out_dir, mesh_path)
    save_bake(layers, cache)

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
    return saved, cache
