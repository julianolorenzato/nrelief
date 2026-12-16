# Slide figures

Scripts that draw the explanatory figures of the three render modes on the garden gnome, from
real project data: a slice through the middle of the bounding box (z = 0.5), the bake
(`out/bake/garden_gnome_4k.npz`) and, for Neural and Hybrid, the trained 64x2 model
(`out/model/garden_gnome_4k/64x2`).

| Script | Output | Shows |
|---|---|---|
| `relief_figure.py` | `out/figures/relief_mapping.png` | Bake (sorted crossings per texel ray) and the relief ray march |
| `neural_figure.py` | `out/figures/neural_relief.png` | One network evaluation per ray, and the network's hits vs. the relief search |
| `hybrid_figure.py` | `out/figures/hybrid_relief.png` | The network's guess plus a +-64 texel window search, and what Hybrid does with each ray |
| `hybrid_rationale.py` | `out/figures/hybrid_rationale.png` | Why Hybrid works: cost vs. quality (from `out/profile`), how close the guess lands, how safe the logit < -3 cutoff is |

`netnp.py` evaluates a trained network in numpy (same encoding and layers as
`shaders/neuralshading.slang`). The inside/outside test and the Hybrid logic are numpy copies of
`shaders/relief.slang` and `shaders/gfx.slang`: keep them in step if those change.

Run from the repository root (matplotlib is not a project dependency, so it is added for the run
only):

```
uv run --with matplotlib python docs/figures/relief_figure.py
uv run --with matplotlib python docs/figures/neural_figure.py
uv run --with matplotlib python docs/figures/hybrid_figure.py
uv run --with matplotlib python docs/figures/hybrid_rationale.py
```
