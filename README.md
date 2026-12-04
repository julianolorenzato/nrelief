# nrelief

    uv run nrelief art bake <mesh>       # -> out/bake/<mesh>.npz   (--png: also out/bake/debug/*.png)
    uv run nrelief net dataset <mesh>    # -> out/dataset/<mesh>.npz  (rays labelled by the relief search; needs art bake; --csv: also <mesh>.csv)
    uv run nrelief net train <mesh>      # -> out/model/<mesh>/{checkpoint.pt, weights.bin, meta.json}  (needs net dataset)
    uv run nrelief view <mesh>           # real-time SlangPy window (needs art bake + net train first; R cycles relief / standard / neural)
    uv run nrelief profile <mesh> --csv out/profile/result.csv

Generated files live under `out/` (git-ignored). To delete them (lists the files and asks first; `-y` skips):

    uv run nrelief net clear             # out/model and out/dataset
    uv run nrelief art clear [<mesh>]    # that mesh's .npz, or every .npz and debug PNG
