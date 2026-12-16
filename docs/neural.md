# Neural relief search

This document describes the neural replacement for the relief-mapping ray search: the dataset,
the network, its training, how it runs in the shader, and every measurement taken so far.
All numbers come from runs on the `garden_gnome_4k` mesh (date: 2026-12-01).

**Goal.** The relief fragment shader (`RenderMode::Relief`) finds, per pixel, where the view ray
hits the solid described by the baked depth layers, using a uniform search (`marchLinear`,
`linearSteps = 256` steps + 10 bisection steps). The idea is to replace that search with a
small neural network that predicts the hit directly. It is trained per mesh: one network
overfits one baked model.

---

## 1. Pipeline

```
uv run nrelief art bake <mesh>       # out/bake/<mesh>.npz       baked depth / albedo / normal layers
uv run nrelief net dataset <mesh>    # out/dataset/<mesh>.npz    rays labelled by the relief search
uv run nrelief net train <mesh>      # out/model/<mesh>/<size>/  weights.bin, meta.json
                                     #   --size 32x2|48x2|64x2 (required, repeatable)
uv run nrelief view <mesh>           # --size (required) picks the model; R cycles Relief -> Standard -> Neural -> Hybrid
```

| Step | Code |
|---|---|
| Ray search shared by shader and dataset | `shaders/relief.slang` |
| Dataset labelling kernel | `shaders/dataset.slang`, `src/nrelief/network/dataset.py` |
| Training (PyTorch + SlangPy on CUDA, calls the shader's `netForward<size>`) | `src/nrelief/network/train.py` |
| Network sizes, model folders, GPU weight files, size check, fragment entry per size | `src/nrelief/config.py` |
| The network, the only definition (`MLP<FREQS, HIDDEN, DEPTH>`, `Net32x2`…) | `shaders/neuralshading.slang` |
| Neural render mode | `shaders/gfx.slang` (`RenderMode::Neural`), `src/nrelief/profiler/scene.py` |
| CLI | `src/nrelief/cli/net.py`, `src/nrelief/cli/view.py` |

---

## 2. Dataset

### 2.1 Spaces

Everything is expressed in **box space**: the mesh bounding box `[boxMin, boxMax]` stretched to
the unit cube, `q = (p - boxMin) / (boxMax - boxMin)` ∈ [0, 1]³. The bake and the search both
work in that space.

### 2.2 Ray sampling (`sample_rays`)

- **Entry point:** uniform over the surface of the bounding box (faces chosen proportionally to
  their area, in object space).
- **Direction:** uniform over the hemisphere pointing into the box through that face.
- **Origin:** placed just outside the box, `entry − dir · 10⁻³ · |box diagonal|`, so the box test
  sees a clean entry.
- This covers every view from a camera **outside** the box. Rays that start inside the box are
  not sampled.

### 2.2b Silhouette rays (`sample_boundary_rays`)

Uniform rays rarely pass near a silhouette, where the hit label jumps from miss to hit, so the
network sees few of the rays it gets wrong. A fraction of the dataset (`--boundary-fraction`,
default 0.5) is drawn there on purpose:

- Uniform candidate rays are labelled together with a **perturbed copy** (`perturb_rays`): origin
  shifted and direction tilted in box space by a random amount per ray, between 0.5 and
  `--boundary-texels` (default 4) bake texels.
- Pairs whose hit labels differ are kept, **both rays**: they lie on the two sides of a silhouette.
  A copy that misses the box is ignored (it flips at the box's edge, not at a silhouette).
- The random amount spreads the kept rays over every distance from the silhouette up to the
  maximum, not just one.
- These rays are flagged in the `boundary` array of the `.npz`.

### 2.3 Labelling

- Each ray is labelled on the GPU by a compute kernel (`datasetMain` in `shaders/dataset.slang`).
  It calls the **same** functions as the fragment shader (`intersectBox`, `marchLinear`,
  `bestLayer` in `shaders/relief.slang`), not a Python copy. The labels are exactly what
  Relief mode would render.
- Rays are processed in chunks of 2²⁰ per dispatch.
- Search settings: `linearSteps = 256` (CLI `--steps`, same as the viewer) and refinement on
  (10 bisection steps).

### 2.4 Contents of `out/dataset/<mesh>.npz`

| Array | Shape | Kind | Meaning |
|---|---|---|---|
| `entry` | (N, 3) float32 | **feature** | Entry point on the box, box space [0,1]³ |
| `dir` | (N, 3) float32 | **feature** | Unit direction in box space (`normalize(dir_obj / extent)`) |
| `hit` | (N,) bool | **label** | The search found the solid (else the fragment is discarded) |
| `t` | (N,) float32 | **label** | Hit position along the in-box segment, `(hitT − tStart)/(tEnd − tStart)` ∈ [0,1]; 1 for misses |
| `boundary` | (N,) bool | flag | Ray from the silhouette sampler (§2.2b), not the uniform one |
| `box_min`, `box_max` | (3,) | metadata | Bounding box, object space |
| `steps`, `resolution`, `seed`, `boundary_texels` | scalars | metadata | Search steps, bake resolution, sampling seed, silhouette perturbation |

The network uses only `entry` and `dir` as inputs and `hit` and `t` as targets; `boundary` and
`resolution` are only used for the validation metrics (silhouette accuracy, error in texels).
The hit point and its baked layer are not stored: the point is `entry + t·seg·dir`.

`--csv` also writes the first `--csv-rows` rays (default 10 000) to `<mesh>.csv`, with extra
debug columns that are not in the `.npz`: `origin_obj`, `dir_obj` (object space), and `t_start`,
`t_end`, `hit_t` (raw search distances).

### 2.5 The gnome dataset

| Property | Value |
|---|---|
| Rays | 2 000 000 (seed 0) |
| Bake resolution | 1024 × 1024 per axis, 4 hits per texel |
| Search steps | 256 |
| Rays that hit the solid | 34.0% |
| Box (object space) | min (−0.1438, −0.0001, −0.0977), max (0.1141, 0.5990, 0.1120) |
| File size | 43 MB (`.npz`, compressed; 62 MB when it also stored the hit point `q` and `layer`) |

Distribution of the hit's baked layer over the hitting rays (axis × 4 + hit index), measured when
the dataset still stored it as `layer`:

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Rays | 105 375 | 99 589 | 7 776 | 19 730 | 80 181 | 57 421 | 15 332 | 26 329 | 144 548 | 107 711 | 3 700 | 11 709 |

### 2.6 Label validation

The labels were compared with exact ray/mesh intersection (Open3D `RaycastingScene`) on 20 000
rays:

| Mesh | Hit/miss agreement | Hit-point error (box units): median / p95 / p99 |
|---|---|---|
| Cube | 100% | 7.3 × 10⁻⁸ / 4.2 × 10⁻⁶ / 4.9 × 10⁻⁶ |
| Gnome | 99.95% | 2.2 × 10⁻⁴ / 1.1 × 10⁻³ / 3.1 × 10⁻³ |

On the gnome the median error is about 0.2 texel at 1024 (1 texel ≈ 10⁻³ box units). The labels
are accurate, so they are not what limits the network's quality.

---

## 3. Network

### 3.1 Architecture

```
ray (6) ─► frequency encoding (102) ─► Linear+ReLU (128) ─► Linear+ReLU (128) ─► Linear+ReLU (128) ─► Linear (2)
                                                                                                    ├─► hit logit
                                                                                                    └─► t = sigmoid(·)
```

- **Input:** `p = (2·entry − 1, dir)` ∈ [−1, 1]⁶.
- **Frequency encoding** (NeRF "positional encoding"):
  `[p, sin(2^k·π·p), cos(2^k·π·p) for k = 0 … freqs−1]` → `6 + 12·freqs` features.
  With `freqs = 8` that is 102 features. The highest frequency, 128π, has a period of about
  4 texels at 1024.
- **Outputs:** `logit > 0` ⇒ hit; `t = sigmoid(output₂)`. The shader computes
  `hitT = tStart + t · (tEnd − tStart)`.
- Everything after the hit (`bestLayer`, `sampleHit`, shading, depth) is the same code as
  Relief mode (`shadeHit` in `gfx.slang`).

**Why the encoding:** MLPs on raw coordinates learn smooth functions first and fine detail very
slowly ("spectral bias"). The hit function changes abruptly at silhouettes and thin parts.
Sines and cosines at frequencies from coarse to fine let the network tell nearby rays apart.
References: Mildenhall et al., *NeRF*, ECCV 2020; Tancik et al., *Fourier Features Let Networks
Learn High Frequency Functions in Low Dimensional Domains*, NeurIPS 2020.

### 3.2 Parameter counts

Default configuration (`freqs 8`, `hidden 128`, `depth 3`):

| Layer | Shape | Weights | Biases | Total |
|---|---|---|---|---|
| 1 (ReLU) | 102 → 128 | 13 056 | 128 | 13 184 |
| 2 (ReLU) | 128 → 128 | 16 384 | 128 | 16 512 |
| 3 (ReLU) | 128 → 128 | 16 384 | 128 | 16 512 |
| Output | 128 → 2 | 256 | 2 | 258 |
| **Total** | | **46 080** | **386** | **46 466** |

- 46 466 float32 = 181.5 KiB.
- Cost per pixel: 46 080 multiply-adds, plus 96 sin/cos.

Other configurations:

| Config (freqs / hidden / depth) | Parameters | Multiply-adds per pixel | `weights.bin` |
|---|---|---|---|
| 8 / 128 / 3 (default) | 46 466 | 46 080 | 181.5 KiB |
| 8 / 64 / 3 | 15 042 | 14 848 | 58.8 KiB |
| 0 / 128 / 3 (no encoding) | 34 178 | 33 792 | 133.5 KiB |
| 10 / 128 / 4 | 66 050 | 65 536 | 258.0 KiB |

General formula: `inputs = 6·(1 + 2·freqs)`, sizes `[inputs, hidden × depth, 2]`, and each Linear
layer has `in·out + out` parameters.

### 3.3 Limits (of the earlier tiled shader, `neural.slang`)

- `freqs` 0–12.
- `hidden`: a multiple of 16 (the shader's tile size), up to 128.
- `depth` ≥ 1.

---

## 4. Training

### 4.1 Setup

| Item | Value |
|---|---|
| Split | 98% train / 2% validation (random, fixed seed) |
| Optimizer | Adam |
| Learning rate | 5 × 10⁻³, cosine decay to 0 over all steps |
| Batch size | 4096 rays |
| Epochs | 30 (≈ 479 steps per epoch, ≈ 14 400 steps in total) |
| Initialization | uniform ±1/√fan_in per layer (PyTorch's Linear default) |
| Precision | float32 |
| Hardware | GPU: the shader's `netForward<size>` through SlangPy on CUDA, gradients from Slang's autodiff, Adam in PyTorch |
| Time per epoch | ≈ 10 s (32x2), 14 s (48x2), 19 s (64x2) on a GTX 1650 in WSL, 2M rays; the first run of a size also compiles its backward pass (≈ 0.5–2 min, cached in `out/cache`) |

### 4.2 Loss

```
loss = BCE(hit_logit, hit) + T_WEIGHT · mean_over_hits( |sigmoid(t_logit) − t| · seg )
```

- `seg` is the length of the ray's in-box segment, in box units. Multiplying by it turns the
  `t` error into a distance in box space, comparable to texel size.
- The `t` term uses only rays that hit; for misses, `t` is a placeholder.
- `T_WEIGHT = 10`.

### 4.3 Metrics (validation set, printed after every epoch)

- **Hit accuracy:** fraction of rays where `logit > 0` matches `hit`. For reference, always
  predicting "miss" scores 66%.
- **Hit-point error:** `|Δt| · seg · resolution`, in texels, over rays that are hits in both the
  prediction and the label. Reported as median and p95.
- Both are computed on the **uniform** validation rays only, so they stay comparable with
  datasets that have no silhouette rays. When the dataset has some, the same metrics on the
  silhouette rays are printed as "silhouette" and stored under `val.boundary` in `meta.json`.

### 4.4 Results

Final models, 30 epochs, default hyperparameters:

| Config | Hit accuracy | Hit error median | Hit error p95 |
|---|---|---|---|
| **8 / 128 / 3 (default)** | **98.41%** | **7.64 texels** | **55.3 texels** |
| 8 / 64 / 3 | 97.76% | 10.44 texels | 70.7 texels |
| 0 / 128 / 3 (no encoding) | 97.94% | 9.54 texels | 69.4 texels |

The 8 / 64 / 3 row shows epoch 29 of 30; epoch 30 was not logged.

These are older, larger networks; the shader now ships only the 8-frequency 32x2, 48x2 and 64x2
variants (§5.3).

### 4.5 Hyperparameter search (12 epochs each)

| freqs / hidden / depth | T_WEIGHT | lr | Batch | Hit accuracy | Median / p95 (texels) |
|---|---|---|---|---|---|
| 8 / 64 / 3 | 50 | 2e-3 | 16384 | 70.38% (only 2 epochs) | 19.78 / 159.3 |
| 8 / 64 / 3 | 50 | 2e-3 | 4096 | 95.11% | 11.57 / 80.6 |
| 8 / 64 / 3 | 10 | 2e-3 | 4096 | 96.57% | 12.53 / 84.0 |
| 8 / 64 / 3 | 10 | 5e-3 | 4096 | 97.15% | 11.42 / 78.8 |
| 10 / 64 / 3 | 10 | 5e-3 | 4096 | 97.22% | 11.48 / 77.8 |
| 8 / 128 / 3 | 10 | 5e-3 | 4096 | 98.06% | 8.82 / 64.4 |
| 10 / 128 / 4 | 10 | 5e-3 | 4096 | 98.19% | 8.60 / 57.6 |

Findings:
- More optimization steps (smaller batches) matter most early on.
- Width matters more than frequencies: 64 → 128 improved the median error by about 25%;
  8 → 10 frequencies made no difference.
- Accuracy was still improving slowly when training stopped, which points to the network being
  limited by capacity rather than by data (not verified by a data-size ablation yet).

---

## 5. Inference in the shader

### 5.1 Neural render mode (`gfx.slang`, `RenderMode::Neural = 2`)

1. Box test: `tStart`, `tEnd` (same as Relief).
2. Box-space ray: `q0`, `dq`; network inputs `entry = saturate(q0 + dq·tStart)` and
   `dir = normalize(dq)`.
3. `netEval(entry, dir)` → `(logit, t)`; if `logit ≤ 0`, discard the fragment.
4. `hitT = tStart + t·(tEnd − tStart)` → `shadeHit` (the same as Relief).

### 5.2 GPU files

- **`weights.bin`:** float32. For each Linear layer in order, its weight matrix **transposed**
  (`in × out`, row-major, so the outputs of one input are contiguous), then its bias.
- **`meta.json`:** `freqs`, `hidden`, `depth`, `size`, the dataset path, epochs and validation
  metrics.

### 5.3 How the shader evaluates the network (`neuralshading.slang`)

- **Size variants.** The network is `MLP<let FREQS, let HIDDEN, let DEPTH>`; each supported size
  is a typealias (`Net32x2`, `Net48x2`, `Net64x2`) with its own fragment entry point in `gfx.slang`
  (`fragmentNet32x2`, …; `fragmentMain` has no network). The viewer compiles only the entry point
  of the size it loads, so each size is a separate, cached shader. `config.NetSize` lists the
  same sizes on the Python side and must be kept in step; `net train --size` trains them,
  `view --size` picks one, and `config.load_gpu_weights` refuses a model of any other size.
  Adding a size: a typealias + entry point in the shaders and a member of `NetSize` (`config.py`).
- **Constant memory.** Networks with at most 4 × 3968 weights (all three variants) read them from
  a cbuffer array (`netWeights`), about 3.6× faster than a `StructuredBuffer`.
- **One network for rendering and training.** There is no other copy of the network (no PyTorch
  module). `MLP::evaluate` is the only forward pass, generic over where the weights come from
  (`IWeights`): `ConstantWeights` (the cbuffer, rendering: `netEval`) or `TensorWeights` (a torch
  tensor through SlangPy, training: `netForward<size>`). It is `[Differentiable]`; nothing is
  written by hand for the backward pass.
- **Layers.** The loop over the inputs is a real loop; the outputs are unrolled, so their
  accumulators stay in registers (fast to render). For training, `TensorWeights.get` uses
  `load_uniform` (gradient summed over the warp before the atomic add) and `[PreferRecompute]`
  (the backward re-reads the weights instead of storing every one per ray: ~9× faster for 64x2).
- **Correctness** (measured with the earlier tiled shader, `neural.slang`). The shader's outputs match PyTorch on 4096 validation rays: hit decision
  agreement 100%, max |logit difference| 1.2 × 10⁻³, max |t difference| 2.3 × 10⁻⁵ (float32
  rounding).

### 5.4 Shader design history (GPU: Intel Iris Xe TGL GT2, 640 × 480)

| Version | Neural frame | Relief frame, same run | Problem / outcome |
|---|---|---|---|
| Runtime layer sizes, generic loops | 240–294 ms | 3.1–3.9 ms | Activation arrays spill to memory |
| Whole network unrolled at compile time | — | — | Compile still running after 5 min; stopped |
| Loop over inputs, all outputs unrolled | 470–550 ms | 13–19 ms | 128 accumulators per pixel don't fit in registers (SIMD8–16 × 128 floats ≥ 4 KB) |
| Tiled, tile 4 | 59–73 ms | 7.3–11 ms | |
| Tiled, tile 8 | 50–63 ms | 7.5–11 ms | |
| **Tiled, tile 16 (current)** | **47–60 ms** | **7.3–10.6 ms** | Pipeline creation ≈ 2–4 s |
| Tiled, tile 16, hidden 64 | 17–22 ms | 3.3–4.3 ms | |

- The first row used the 10 / 128 / 4 model; all other rows used 8 / 128 / 3, except the last.
- All rows from the third on were timed one frame per GPU submission. Relief times vary between
  runs (GPU clock changes), so compare within a row.
- Timing 25 Neural frames in a single submission triggered the GPU watchdog
  (`VK_ERROR_DEVICE_LOST`), so per-frame submissions are needed while Neural is this slow.
- **Bottom line:** the Neural mode is currently about 5× slower than the search. The likely
  remaining bottleneck is that every pixel reads every weight from GPU memory.

---

## 6. Image quality

### 6.1 Pixel agreement with Relief (3 views at 640 × 480)

Percentage of pixels where Neural and Relief disagree on whether the gnome is there:

| Model | View 0 | View 1 | View 2 |
|---|---|---|---|
| 8 / 128 / 3 | 4.2% | 3.2% | 4.1% |
| 8 / 64 / 3 | 6.2% | 4.2% | 7.0% |

### 6.2 Observed artefacts (viewer screenshots, Relief vs Neural)

**Missing or ragged geometry: wrong hit/miss decision.**
- Ears are missing; the right one shows beard texture instead.
- The hat's edge, the shirt hem and the hand have jagged, torn edges.
- Cause: silhouettes and thin parts are discontinuities of the hit function, which an MLP
  smooths out.

**Smeared or stretched textures: hit depth off the surface.**
- The lantern (cage smeared, roof missing), the belt buckle, the boots and the shirt bottom.
- Cause: the predicted hit lies some texels in front of or behind the surface (median 7.6,
  p95 55). The baked maps are axis projections, so an off-surface point reads colour from a
  shifted spot (streaks along the projection axis). `bestLayer` can also pick a different
  surface, such as the inside of the lantern.

Large smooth areas, like the face, look correct: there a small depth error barely changes
which texel is read.

---

## 7. Known limitations

- Quality: see §6. Pure regression of `t` always leaves some error, which shows up as texture
  smearing.
- Speed: about 5× slower than the search on this GPU (§5.4).
- Camera inside the box: the entry point is not on a face, which is outside the training
  distribution.
- One network per mesh; a network is not reusable across meshes.

---

## 8. Possible next steps

1. **Hybrid "neural + refine" mode:** run a short search (≈ 8 steps + 6 bisections) in a window
   around the predicted `t`. This snaps the hit onto the surface and removes most of the
   smearing, at a fraction of the cost of the full search (≈ 15–20 `insideSolid` calls per
   pixel vs ≈ 190). A slightly lower hit threshold could recover thin parts, with the window
   search rejecting false hits.
2. **Better training data:** oversample rays near silhouettes and thin parts, or where the model
   is wrong (hard-example mining), rather than adding more uniform rays.
3. **Data-size ablation:** train on 25%, 50% and 100% of the rays, and compare training and
   validation error, to confirm whether the network is limited by capacity or by data.
4. **Faster inference:** 16-bit weights and activations, or evaluating the network in a separate
   compute pass where groups of pixels share the weights.
5. **More capacity or a different encoding:** wider/deeper networks, or learned feature grids
   (e.g. Instant-NGP hash encoding), traded against shader cost.
