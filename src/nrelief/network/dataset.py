"""Ray dataset for the neural relief search (`nrelief net dataset`).

Rays enter the mesh bounding box from every side and are labelled on the GPU by the very same
relief search the fragment shader runs (shaders/relief.slang, via shaders/dataset.slang), so the
network learns to reproduce exactly what is rendered today.

Everything is stored in box-normalized space q = (p - boxMin) / (boxMax - boxMin), in [0, 1]^3,
the space the bake and the search work in. Per ray:
  inputs  entry (3)  point where the ray enters the box
          dir (3)    unit direction in box space (normalize(dir_obj / extent))
  labels  hit        the search found the solid (else the shader discards the fragment)
          t          hit position along the in-box segment, (hitT - tStart) / (tEnd - tStart),
                     in [0, 1] (1 for a miss)
          q (3)      hit point (the shader's saturate(q0 + dq * hitT))
          layer      bestLayer(q): axis * HITS + hit, -1 for a miss
"""

from pathlib import Path

import numpy as np
import slangpy as spy

from ..bake.core import load_bake
from ..gfx.mesh import Mesh
from ..infra import SHADERS_DIR
from ..gfx.scene import PROFILE_FULL, create_relief_textures

SHADER = "dataset.slang"
ENTRYPOINT = "datasetMain"
CHUNK = 1 << 20  # rays per dispatch
# Origins are pulled back this fraction of the box diagonal outside it, so the slab test sees
# a clean entry (tNear > 0) instead of a ray starting exactly on a face.
ORIGIN_OFFSET = 1e-3


def sample_rays(lo: np.ndarray, hi: np.ndarray, n: int, rng: np.random.Generator):
    """`n` object-space rays (origins, unit dirs) entering the box [lo, hi]: the entry point is
    uniform over the box surface (area-weighted) and the direction uniform over the inward
    hemisphere of that face. Origins sit just outside the box, along -dir."""
    ext = hi - lo
    areas = np.array([ext[(a + 1) % 3] * ext[(a + 2) % 3] for a in range(3) for _ in range(2)])
    face = rng.choice(6, size=n, p=areas / areas.sum())  # 2 * axis + (0: min side, 1: max side)
    axis, side = face // 2, face % 2

    entry = lo + rng.random((n, 3)) * ext
    rows = np.arange(n)
    entry[rows, axis] = np.where(side == 0, lo[axis], hi[axis])

    # Uniform on the sphere, then flipped into the box along the face normal.
    d = rng.standard_normal((n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    inward = np.where(side == 0, 1.0, -1.0)
    d[rows, axis] = np.abs(d[rows, axis]) * inward

    origins = entry - d * (ORIGIN_OFFSET * np.linalg.norm(ext))
    return origins.astype(np.float32), d.astype(np.float32)


def _float4(a: np.ndarray) -> np.ndarray:
    out = np.zeros((len(a), 4), np.float32)
    out[:, :3] = a
    return out


def label_rays(
    device: spy.Device,
    depth_maps: spy.Texture,
    lo: np.ndarray,
    hi: np.ndarray,
    origins: np.ndarray,
    dirs: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the relief search on every ray. Returns (results, hitPoints) as (n, 4) float32 arrays,
    laid out as in shaders/dataset.slang."""
    program = device.load_program(str(SHADERS_DIR / SHADER), [ENTRYPOINT])
    kernel = device.create_compute_kernel(program)

    n = len(origins)
    chunk = min(CHUNK, n)
    usage = spy.BufferUsage.shader_resource | spy.BufferUsage.unordered_access

    def buffer() -> spy.Buffer:
        return device.create_buffer(element_count=chunk, struct_size=16, usage=usage)

    origin_buf, dir_buf, result_buf, point_buf = buffer(), buffer(), buffer(), buffer()
    # Profiling counters are off (profileCounters = 0), but the buffer must still be bound.
    stats = device.create_buffer(element_count=16, struct_size=4, usage=usage)

    results = np.empty((n, 4), np.float32)
    points = np.empty((n, 4), np.float32)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        count = end - start
        o, d = np.zeros((chunk, 4), np.float32), np.zeros((chunk, 4), np.float32)
        o[:count], d[:count] = _float4(origins[start:end]), _float4(dirs[start:end])
        origin_buf.copy_from_numpy(o)
        dir_buf.copy_from_numpy(d)
        kernel.dispatch(
            thread_count=[count, 1, 1],
            vars={
                "rayCount": count,
                "origins": origin_buf,
                "dirs": dir_buf,
                "results": result_buf,
                "hitPoints": point_buf,
                "boxMin": spy.float3(*lo.tolist()),
                "boxMax": spy.float3(*hi.tolist()),
                "linearSteps": steps,
                "depthMaps": depth_maps,
                "profileStage": PROFILE_FULL,  # refine on, like the viewer
                "profileCounters": 0,
                "stats": stats,
            },
        )
        results[start:end] = result_buf.to_numpy().view(np.float32).reshape(-1, 4)[:count]
        points[start:end] = point_buf.to_numpy().view(np.float32).reshape(-1, 4)[:count]
    return results, points


def export_csv(columns: dict[str, np.ndarray], path: Path, rows: int) -> None:
    """Write the first `rows` rays to a CSV, one column per scalar (vectors split as name_x/y/z)."""
    header, cols, fmts = [], [], []
    for name, a in columns.items():
        a = np.asarray(a[:rows])
        if a.ndim == 1:
            a = a[:, None]
            names = [name]
        else:
            names = [f"{name}_{c}" for c in "xyz"[: a.shape[1]]]
        integer = a.dtype == np.bool_ or np.issubdtype(a.dtype, np.integer)
        header += names
        cols.append(a.astype(np.float64))
        fmts += ["%d" if integer else "%.7g"] * len(names)
    np.savetxt(path, np.hstack(cols), fmt=fmts, delimiter=",", header=",".join(header), comments="")


def generate(
    mesh_path: Path,
    cache: Path,
    out_path: Path,
    rays: int,
    steps: int,
    seed: int,
    csv_path: Path | None = None,
    csv_rows: int | None = None,
) -> dict:
    """Sample `rays` rays for the mesh, label them with the relief search over the bake `cache`
    and save the dataset to `out_path` (.npz). With `csv_path`, also write the first `csv_rows`
    rays (all if None) to a CSV for inspection. Returns a few summary numbers."""
    mesh = Mesh(mesh_path)
    lo = mesh.pos.min(axis=0).astype(np.float64)
    hi = mesh.pos.max(axis=0).astype(np.float64)
    ext = hi - lo
    if np.any(ext <= 0):
        raise ValueError(f"{mesh_path}: flat bounding box {ext}, no volume to search")

    relief_data = load_bake(cache)
    device = spy.Device(enable_debug_layers=False)
    depth_maps, _, _ = create_relief_textures(device, relief_data)

    rng = np.random.default_rng(seed)
    origins, dirs = sample_rays(lo, hi, rays, rng)
    results, points = label_rays(device, depth_maps, lo, hi, origins, dirs, steps)

    hit = results[:, 0] > 0.5
    t_start, t_end, hit_t = results[:, 1], results[:, 2], results[:, 3]
    seg = np.maximum(t_end - t_start, 1e-12)

    entry = np.clip((origins + dirs * t_start[:, None] - lo) / ext, 0.0, 1.0)
    dq = dirs / ext
    dq /= np.linalg.norm(dq, axis=1, keepdims=True)

    t = np.clip((hit_t - t_start) / seg, 0.0, 1.0).astype(np.float32)
    layer = points[:, 3].astype(np.int8)

    if csv_path is not None:
        n = rays if csv_rows is None else min(csv_rows, rays)
        columns = {
            # Dataset (as saved in the .npz)
            "entry": entry, "dir": dq, "hit": hit, "t": t, "q": points[:, :3], "layer": layer,
            # Raw search values (object space), only here for debugging
            "origin_obj": origins, "dir_obj": dirs,
            "t_start": t_start, "t_end": t_end, "hit_t": hit_t,
        }
        export_csv(columns, csv_path, n)

    np.savez_compressed(
        out_path,
        entry=entry.astype(np.float32),
        dir=dq.astype(np.float32),
        hit=hit,
        t=t,
        q=points[:, :3],
        layer=layer,
        box_min=lo.astype(np.float32),
        box_max=hi.astype(np.float32),
        steps=np.int32(steps),
        resolution=np.int32(relief_data[0]["depth"].shape[0]),
        seed=np.int64(seed),
    )
    return {
        "rays": rays,
        "hit_ratio": float(hit.mean()),
        "box_misses": int((t_end < t_start).sum()),
    }
