"""Bake a mesh: per axis, rasterize it (raster.py) and interpolate albedo and normal at each hit."""

import numpy as np

from .mesh import Mesh
from .raster import raster_axis


def bake(mesh: Mesh, resolution, max_hits):
    # Bounding Box Calculation
    lo = mesh.pos.min(axis=0)
    hi = mesh.pos.max(axis=0)
    center = 0.5 * (lo + hi)
    half = 0.5 * (hi - lo)  # a value for half of the box in each axis

    # Moves all mesh vertices in order to put the
    # bounding box center at the space origin.
    # They now live in the [-half, +half] range, with
    # half[axis] possibly being a different scalar value for each axis.
    p = mesh.pos - center

    # Uma entrada por eixo: {"depth": (res, res, max_hits) float32,
    #                       "albedo": (res, res, max_hits, 4) uint8 ou None,
    #                       "normal": (res, res, max_hits, 4) uint8}
    result = []

    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3

        # Guard against degenerated meshes (plane mesh in this axis)
        if half[u] <= 0 or half[v] <= 0:
            layers = np.full((resolution, resolution, max_hits), np.inf, np.float32)
            faces = np.full((resolution, resolution, max_hits), -1, np.int32)
            facings = np.zeros((resolution, resolution, max_hits), np.int8)
            bary = np.zeros((resolution, resolution, max_hits, 2), np.float32)
            result.append(_axis_result(mesh, axis, layers, faces, facings, bary))
            continue

        # Coordinate transformations for x, y and z:
        # [-half, +half] -> [0, 2*half]     (add half)
        # [0, 2*half]    -> [0, 2]          (divide by half)
        # [0, 2]         -> [0, 1]          (divide by 2)
        # [0, 1]         -> [0, resolution] (multiply by resolution)
        tx = (p[:, u] + half[u]) / (2 * half[u]) * resolution
        ty = (p[:, v] + half[v]) / (2 * half[v]) * resolution
        z = (p[:, axis] + half[axis]) / (2 * half[axis])

        tris = np.stack([tx, ty, z], axis=1).reshape(
            -1, 3, 3
        )  # (T, 3 vértices, [x, y, z]); muda por eixo

        # As MAX_HITS camadas mais próximas por texel, ordenadas. Texel vazio = inf.
        layers, faces, facings, bary = raster_axis(
            np.ascontiguousarray(tris, dtype=np.float64), resolution, max_hits
        )
        result.append(_axis_result(mesh, axis, layers, faces, facings, bary))

    return result


def _sample(tex, uvs, valid):
    """Amostra tex (H, W, 4) uint8 em uvs (..., 2), bilinear com wrap.

    Mesma convenção do viewer: V do OBJ aponta para cima, linha 0 da imagem é o topo.
    Onde valid é False o resultado é (0, 0, 0, 0).
    """
    h, w = tex.shape[:2]
    x = uvs[..., 0] * w - 0.5
    y = (1.0 - uvs[..., 1]) * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    x0 = x0.astype(np.int64) % w
    y0 = y0.astype(np.int64) % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    t = tex.astype(np.float32)
    top = t[y0, x0] * (1 - fx) + t[y0, x1] * fx
    bot = t[y1, x0] * (1 - fx) + t[y1, x1] * fx
    out = np.rint(top * (1 - fy) + bot * fy).astype(np.uint8)
    out[~valid] = 0
    return out


def _axis_result(mesh: Mesh, axis, layers, faces, facings, bary):
    """Interpola, em cada hit, os atributos dos cantos do triângulo atingido: o UV (para
    amostrar o albedo) e a normal suave da malha, codificada em RGBA 8-bit como n * 0.5 + 0.5
    no espaço do objeto (alpha 0 = sem hit)."""
    valid = faces >= 0
    f = np.where(valid, faces, 0)
    b0, b1 = bary[..., 0], bary[..., 1]
    w = np.stack([b0, b1, 1.0 - b0 - b1], axis=-1)[..., None]  # (res, res, hits, 3, 1)

    # Projeção ortográfica: interpolação afim dos atributos é exata.
    uvs = (mesh.uv.reshape(-1, 3, 2)[f] * w).sum(axis=-2)
    nrm = (mesh.nrm.reshape(-1, 3, 3)[f] * w).sum(axis=-2)

    # Normal degenerada (cantos com normais opostas): usa a direção do eixo para o lado
    # para onde a face aponta.
    length = np.linalg.norm(nrm, axis=-1, keepdims=True)
    fallback = np.zeros_like(nrm)
    fallback[..., axis] = facings
    nrm = np.where(length > 1e-12, nrm / np.maximum(length, 1e-12), fallback)

    normal = np.zeros((*faces.shape, 4), np.uint8)
    normal[..., :3] = np.rint((nrm * 0.5 + 0.5) * 255.0).astype(np.uint8)
    normal[..., 3] = 255
    normal[~valid] = 0

    return {
        "depth": layers,
        "albedo": None if mesh.albedo is None else _sample(mesh.albedo, uvs, valid),
        "normal": normal,
    }
