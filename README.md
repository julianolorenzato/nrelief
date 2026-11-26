# nrelief

    uv run nrelief train     # -> out/model/checkpoint.pt
    uv run nrelief export    # -> out/model/weights.bin, out/model/meta.json
    slangc shaders/mlp.slang -target spirv -entry computeMain -stage compute -o mlp.spv
    uv run nrelief view      # real-time SlangPy window
    uv run nrelief bake <mesh>                                # -> out/bake/*.png
    uv run nrelief profile <mesh> --csv out/profile/result.csv

Generated files live under `out/` (git-ignored).
