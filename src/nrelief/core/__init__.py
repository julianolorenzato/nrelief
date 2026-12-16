"""CPU pipeline: mesh loading (mesh.py), baking it into per-axis depth layers (bake.py, with
its numba kernel in raster.py), the .npz cache (cache.py) and PNG debug output (debug.py).

The base of the project: everything else imports from it. It must not import slangpy or gfx
(only config).
"""
