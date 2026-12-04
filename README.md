# nrelief

    uv run nrelief art bake <mesh>       # -> out/bake/<mesh>.npz   (--png: also out/bake/debug/*.png)
    uv run nrelief net dataset <mesh>    # -> out/dataset/<mesh>.npz  (rays labelled by the relief search; needs art bake; --csv: also <mesh>.csv)
    uv run nrelief net train <mesh>      # -> out/model/<mesh>/<size>/{checkpoint.pt, weights.bin, meta.json}  (needs net dataset; --size 32x2|48x2|64x2|all, repeatable, default 64x2)
    uv run nrelief view <mesh>           # real-time SlangPy window (needs art bake + net train first; --size picks the model; R cycles relief / standard / neural / hybrid)
    uv run nrelief profile <mesh>        # -> out/profile/<mesh>/{report.md, results.json, timings.csv, images/}: every trained size's speed, quality vs Relief, search work, train/val metrics

Generated files live under `out/` (git-ignored). To delete them (lists the files and asks first; `-y` skips):

    uv run nrelief net clear             # out/model and out/dataset
    uv run nrelief art clear [<mesh>]    # that mesh's .npz, or every .npz and debug PNG
