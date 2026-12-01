# nrelief

    uv run nrelief train     # -> out/model/{checkpoint.pt, weights.bin, meta.json}
    uv run nrelief view      # real-time SlangPy window
    uv run nrelief bake <mesh>                                # -> out/bake/*.png
    uv run nrelief profile <mesh> --csv out/profile/result.csv

Generated files live under `out/` (git-ignored).
