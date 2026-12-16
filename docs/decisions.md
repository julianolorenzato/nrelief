# Design decisions: the neural relief search

This file records the decisions made while building the neural search, and the reasons for
each. `docs/neural.md` describes how the pipeline works; this file explains why it ended up
that way. All measurements come from the garden gnome (`assets/gnome/garden_gnome_4k.gltf`) on a
Titan Xp, at 1280×720 with 4 camera views, on Windows (D3D12 backend, native `uv`, no WSL).

---

## 1. One network shader for rendering and training (`neuralshading.slang`)

**Decision.** `shaders/neuralshading.slang` replaced the older `shaders/neural.slang`. The same
`MLP::evaluate` code renders in the fragment shader and trains from PyTorch through SlangPy,
which reads the weights from a `DiffTensor`. There is no separate training kernel, so no
`reliefNetTrain` either.

**Why.**
- If one copy of the network renders and another trains, the two drift apart: an encoding or
  layout change in one is silently wrong in the other. With one source there is nothing to keep
  in sync. There is no PyTorch copy of the network: training calls the shader's forward pass
  and Slang's autodiff gives the gradients.
- `evaluate` is generic over where the weights live (`IWeights`): a torch tensor for training,
  and a buffer or constant memory for rendering. The weight source is the only thing that
  differs between the two uses.
- Rendering and training share the same forward code too (no separate `eval` path). Its loop
  order (inputs as the loop, outputs unrolled) renders as fast as the old unrolled `eval`.

## 2. Network sizes are compile-time constants, with no preprocessor and no uniforms

**Decision.** The sizes (encoding frequencies, hidden width, depth) are compile-time values: at
first `static const`s, now the generic parameters of `MLP<let FREQS, let HIDDEN, let DEPTH>`.
There is no `#define` or `#ifndef`, and the sizes are not uniforms.

**Why.**
- **No preprocessor:** you asked for this. Macros are invisible to the type checker, to SlangPy
  reflection and to the Python side. A wrong `-D` gives a shader that silently disagrees with
  the weights.
- **Not uniforms:** the activations are local arrays (`float h[HIDDEN]`), which need a size known
  at compile time. The fast path also unrolls loops over those sizes. With uniform sizes, every
  layer would need a dynamic loop sized for the largest network, which is slower and wastes
  registers.
- **Constants are the single source of truth** on the shader side; `load_gpu_weights` refuses a
  model whose sizes don't match.

## 3. CUDA-era comments removed

The old notes on working "without CUDA" no longer applied. The machine has a Titan Xp, and
training runs from PyTorch on the CPU build anyway. They were removed so they would not mislead
readers.

## 4. Silhouette perturbation sampling in the dataset

**Problem.** Rendered silhouettes were noisy and wobbly. Uniformly random rays almost never land
within a few texels of a silhouette, so the network saw very few examples of the one decision
that matters most visually: hit vs miss at the edge.

**Decision.** `net dataset` spends `--boundary-fraction` of the rays (0.5 by default) near
silhouettes:
1. Perturb existing rays by up to `--boundary-texels` (4 by default).
2. Keep the pairs whose hit label flips under the perturbation: those rays straddle an edge.
3. Mark them with a `boundary` flag in the `.npz`.

**Why this approach:**
- It improves the edge without making the network bigger, which was the constraint.
- Label flipping finds edges with the same relief search that labels the dataset, so no extra
  geometry code is needed.

**Metrics.** Training reports accuracy separately for uniform rays (comparable across datasets)
and for boundary rays (the "silhouette" number in the log). Mixing them would make a dataset with
more edge rays look worse, simply because edge rays are harder.

**Expected side effect.** Sharp, spiky silhouette details still get rounded off. A small MLP is
biased toward smooth functions (spectral bias) and has limited capacity, so it cannot represent
arbitrarily thin features. This is the main reason for the Hybrid mode (§5).

## 5. Hybrid mode: the network guesses, the search corrects

**What the network outputs.** Two numbers per ray:
- A **hit logit**, a raw score before the sigmoid. Above 0 means "hit". It is not bounded to
  ±6; large magnitudes just mean high confidence.
- A **t** in [0, 1] along the ray segment inside the box.

**Decision.** `RenderMode::Hybrid = 3` uses the network as an initial guess rather than the final
answer:
1. If the logit is below `HYBRID_LOGIT_MIN = -3`, the ray is a confident miss: reject it.
2. Otherwise, run the relief search only in a window of ±`HYBRID_WINDOW_TEXELS = 64` texels around
   the predicted t.
3. If the window finds nothing and the logit is at least `HYBRID_FALLBACK_LOGIT = 0` (the network
   believed it was a hit), fall back to the full search.

**Why.**
- Pure Neural mode changes coverage by 4–14% versus Relief. That is visible: wrong silhouettes and
  holes.
- Hybrid stays within 0.07–0.5% of Relief, because every visible hit is confirmed by the real
  search. The network only decides where to look and which rays to skip.
- The thresholds and the window size came from an offline analysis (`hybrid_analysis.py`):
  - −3 rejects most misses while losing very few hits.
  - ±64 texels covers 88.4% of the hits for the 64x2 network (median t error 16.1 texels).
  - The fallback keeps the remaining hits correct.
- The search was split into `marchSegment` so the window and the full search share one code path.
  Separate statistics counters (`STAT_HYBRID_*`) show how often each branch runs.

## 6. Making the network fast in the shader

**Measured cost of the network itself:**

| Network | Time |
|---|---|
| 128x3 | 21.6 ms |
| 64x2, structured buffer | 4.6 ms |
| 64x2, constant memory | 1.13 ms |
| 32x2, constant memory | 0.38 ms |

**Decisions and reasons:**
- **Smaller networks (2 hidden layers).** 128x3 was far too slow for a real-time budget, and
  Hybrid does not need a perfect network, only a good guess (§5).
- **Weights in constant memory (`netConstWeights`, a cbuffer of float4).** Every thread of a warp
  reads the same weight at the same time. The constant cache broadcasts that read, while a
  `StructuredBuffer` goes through the normal memory path. This gave a 3.6× speedup. Any network up
  to 4 × 3968 floats fits, which covers all three sizes; a bigger one falls back to the buffer
  automatically.
- **Transposed weight layout** (`in × out`): the outputs of one input are contiguous, which
  matches the order the unrolled loops read them in.
- **Unroll limit** (`NET_UNROLL_LIMIT = 4096`): small layers unroll fully. Larger ones keep a
  `[loop]` over inputs, because full unrolling made compile times and code size explode for little
  gain.

**Hybrid vs Relief, whole frame:**

| Network | Hybrid | Relief |
|---|---|---|
| 32x2 | 1.12 ms | 1.30 ms |
| 64x2 | 1.98 ms | 1.72 ms |

So 32x2 is faster than plain Relief, and 64x2 is slightly slower but has better guesses.

## 7. Keeping 64x2 as the default, and retraining with 2M rays

**Decision.** 64x2 is the default size (your choice). It is the best quality of the three, and
its cost is acceptable now that the weights are in constant memory.

**2M rays.** Retraining with 2M rays (after `net clear` / `art clear`, so nothing stale was
reused) helped only slightly. More data barely helps a network this small: it is limited by
capacity, not data. Improving quality further means a bigger network or a different
architecture, not a bigger dataset.

## 8. Viewer FPS overlay

**Decision.** A small "Stats" window (`spy.ui`) shows the frame time and FPS.
- The value is smoothed with an exponential moving average (`FRAME_TIME_SMOOTHING = 0.05`), so it
  is readable rather than flickering.
- It resets when the render mode changes, so the number belongs to the current mode.

**Why.** Comparing Relief, Neural and Hybrid by eye needs a live number. The profiler gives exact
timings but not interactively.

**Why all modes showed the same FPS, and the fix.** Every mode showed the same FPS, about 122. That
is the monitor's refresh rate, not the cost of the mode. Vsync is off (`AppWindow`'s default), but
while the window is visible the Windows compositor (D3D12 flip model, no tearing) still paces
presents to the refresh. Any mode that fits in one refresh therefore reports the same frame time.
Measured with the window visible:

| Mode | Frame | GPU draw |
|---|---|---|
| Standard | ~8.2 ms (122 fps) | 0.03 ms |
| Relief | ~8.2 ms (122 fps) | 1.4 ms |
| Neural | ~8.2 ms (122 fps) | 1.0 ms |
| Hybrid | ~8.2 ms (122 fps) | 1.7 ms |

The frame times are all the same, while the GPU times differ by a factor of about 50.

The overlay now shows:
- **Mode:** the current render mode and the loaded network size.
- **GPU draw:** the GPU time of the render pass, from two timestamp queries around it. This is
  the number that compares the modes. The queries rotate through a ring of 8 frames, so reading a
  result never stalls the CPU waiting for the GPU.
- **Frame:** the CPU-side frame time and FPS, kept because it is what you actually see. It can be
  capped by the display.

Uncapping the FPS would need DXGI tearing support or another present mode. SlangPy does not
expose that, and for comparing modes the GPU time is the better measure anyway.

## 9. Disk shader cache

**Problem.** `nrelief view` took about 175 s to start. The unrolled network makes the shader large,
and it was compiled from scratch on every launch.

**Decision.** `infra.create_device` turns on SlangPy's module and shader disk caches in
`out/cache` (about 15 MB, git-ignored, delete it to rebuild). A changed shader is recompiled
automatically. Startup with a warm cache is 5.9 s.

**Why not more.** Switching backend (for example to Vulkan) or precompiling offline was
considered. You judged 5.9 s good enough, so the simpler option stays.

## 10. Choosing the network size from the CLI (32x2, 48x2, 64x2)

**Decision.**
- **Shader:** `MLP<FREQS, HIDDEN, DEPTH>` is generic. Each size is a typealias (`Net32x2`,
  `Net48x2`, `Net64x2`), and `gfx.slang` has one fragment entry point per size
  (`fragmentNet32x2`, …), each calling `shade<N : INet>`. `fragmentMain` uses `NoNet`, for runs
  without a model (profiler, Relief-only).
- **Python:** `src/nrelief/netsizes.py` lists the same sizes (`NET_SIZES`, default `64x2`).
- **Model folders:** each size is stored in `out/model/<mesh>/<size>/`.
- **CLI:** `nrelief view --size` picks a size. `nrelief net train --size` can be repeated, or
  given `all`, to train several sizes in one run, and prints a comparison table at the end.

**Why.**
- **One entry point per size:** the viewer compiles only the entry point it uses. A first compile
  takes minutes per size (§9). Compiling every size on every launch would multiply that, and
  uniforms are ruled out (§2). Each size gets its own cached shader, so switching sizes is fast
  once each has been compiled once.
- **Generics instead of copies:** adding a size takes one typealias, one entry point and one
  `NET_SIZES` entry. The network code is not duplicated.
- **A separate `netsizes.py`:** the CLI needs the size list to validate arguments before it
  decides to import SlangPy or PyTorch. Importing `infra` would load SlangPy and slow down every
  CLI command, even `--help`.
- **A folder per size:** several sizes of the same mesh can coexist and be compared, and
  `meta.json` records its `size`. `load_gpu_weights` matches the stored sizes to a known variant
  and checks the weight count, so a mismatched model fails clearly instead of rendering garbage.
- **Training no longer asks the shader for sizes:** `net train` used to create a GPU device just
  to read the shader's constants. Now the size comes from `NET_SIZES`, so training runs without a
  GPU device.

**Gnome results** (30 epochs, validation metrics from each model's `meta.json`):

| Size | Hit accuracy (uniform) | Hit accuracy (silhouette) | t error median / p95 (texels) |
|---|---|---|---|
| 32x2 | 95.06% | 57.7% | 23.1 / 122.9 |
| 48x2 | 96.22% | 61.4% | 18.9 / 100.1 |
| 64x2 | 96.83% | 63.2% | 16.1 / 94.3 |

The 32x2 model was trained before the 2M-ray dataset (it was restored from `out/backup`), so its
row is not strictly comparable. Retrain it with `net train --size 32x2` for a fair comparison.
Each step up in width buys about 1 point of accuracy and 3–5 texels of median error.

**Check.** For each size, `netEval` was compared with the PyTorch `Net` on 4096 random rays. Hit
decisions agree 100%, the maximum logit difference is ≤ 3.5 × 10⁻⁴, and the maximum t difference
is ≤ 3 × 10⁻⁵ (float32 rounding). The shader's parameter counts match `infra.weight_count`.

## 11. One benchmark command (`nrelief profile`)

**Decision.** The profiler package was rebuilt so that `nrelief profile <mesh>` produces every
comparison in one run. By default it covers each size trained for the mesh. It writes four
outputs to `out/profile/<mesh>/`:
- `report.md` with the tables;
- `results.json` with all numbers, including per-view values;
- `timings.csv` with the raw timings;
- `images/`: the renders of every view and mode, plus difference images against Relief.

The package is split into modules:

| Module | Job |
|---|---|
| `gpu.py` | Offscreen rendering and GPU timestamps, one submission per frame so a slow mode cannot trip the watchdog. |
| `quality.py` | Image metrics. |
| `stages.py` | Per-stage ablation of the relief search, plus the search counters. |
| `run.py` | Runs everything and formats the report. |

**Metrics, and why each one is there:**
- **Speed:** GPU time of Neural, Hybrid and Relief, all drawn with the same shader. "Relief, same
  shader" separates what the network costs to run from what merely compiling it in costs.
- **Quality against Relief.** Relief is the reference because the network is trained to
  reproduce it.
  - PSNR and SSIM cover only the object region. The frame is about 90% background, which every
    mode gets right, so whole-frame numbers would make all modes look nearly identical.
  - Silhouette IoU, plus missing and extra pixels, measure the silhouette separately from shading.
  - "Color differs" (pixels off by more than 8/255) shows how often a mode hits a different
    surface.
- **Search work:** insideSolid calls per ray, and how Hybrid's rays split between rejected, window
  hit, fallback and discarded. This explains Hybrid's speed.
- **Training.** `net train` now also stores in `meta.json`:
  - parameter count, train time and final train loss;
  - the same metrics as validation, measured on a sample of training rays of the same size, so the
    train/val gap shows overfitting;
  - the per-epoch history.

  All three sizes were retrained to record these. The seed is fixed, so 64x2 came out identical.

**Gnome findings** (1280×720, Titan Xp):
- Hybrid matches Relief closely at every size: PSNR about 30 dB, SSIM 0.98, IoU 0.997–0.998.
  Pure Neural does not: about 13–15 dB, SSIM 0.56–0.62.
- Only Hybrid 32x2 is faster than Relief (1.37×). At 64x2, Hybrid is slower (0.74×). A better
  guess saves search work (23.6 vs 32.5 insideSolid calls per ray), but a bigger network costs
  more to evaluate than that saves.
- Neural scales smoothly with size: 0.36, 0.66 and 1.13 ms for 32x2, 48x2 and 64x2.
- There is no overfitting: train and validation differ by under 0.4 points of accuracy at every
  size. Quality is limited by capacity (§7).
- Standard (the mesh itself) scores 32.5 dB / IoU 0.999 against Relief. So Hybrid (about 30 dB)
  comes within about 2 dB of what the baked relief achieves against the real mesh.

**Report layout.** Every table has one row per candidate: Relief, then Neural and Hybrid for each
size. Standard has no row of its own.
- **Speed** is compared with Relief, the search the networks replace: the difference in ms and the
  speed-up.
- **Image quality** is compared with Standard, the original mesh rasterized. It is the ground
  truth that both the bake and the networks approximate. Relief's row then shows the error of the
  bake itself (32.5 dB, IoU 0.999), which is the ceiling for a network trained to imitate it.
- **Search work** is relative to Relief, since Standard does no search.
- **Comparisons with Relief** are kept in `results.json` (`vs_relief`). Standard's timing is
  there too.
- **An Images section** shows, per view, every mode's final frame with its difference from
  Standard underneath. The frames are cropped to the object, because the full frames are mostly
  background.
  - Where both frames show the object, the diff is gray: 4 × the largest absolute 8-bit channel
    difference. Gray above 32 matches the table's *color differs* threshold.
  - Silhouette errors are colored: red where the mode lacks the object (*Missing*), blue where it
    adds it (*Extra*).

  This keeps the two kinds of error visually separate. The images show, for example, Neural's
  silhouette shifted (red on one side, blue on the other), and Hybrid's few small holes, which are
  rays it discarded as unsure.

Against the mesh, Hybrid reaches 29.0–29.5 dB, while Neural stays at 13–15 dB.

The training table has one row per network, since
Neural and Hybrid share it. The per-stage breakdown of the relief search was dropped from the
report; `--stage-steps 256` still measures it, into `results.json` only.

**Warm-up by time, not frames.** The first version used 10 warm-up frames and gave misleading
numbers. Standard read 0.31 ms (actually 0.02), and Neural 48x2 read 1.11 ms (actually 0.66),
which suggested an unroll-limit problem that does not exist. The GPU lowers its clocks while
idle, for example during a shader compile, and 10 short frames end before the clocks recover.
Each measurement now draws for at least 0.5 s before timing (`profiler/gpu.py`,
`WARMUP_SECONDS`). Three consecutive runs then agree within about 3%.

## 12. Environment

- **Windows-native `uv`, no WSL** (your instruction). A leftover WSL `.venv\lib64` blocked
  `uv sync`; removing it with `cmd /c rmdir` fixed it.
- **Training needs CUDA** (it runs the shader's forward pass through SlangPy): PyTorch with
  CUDA, the `slangpy[torch]` extra and the CUDA Toolkit (SlangPy compiles the kernels with its
  nvrtc, which must not be newer than the driver supports). In WSL: torch cu132, CUDA Toolkit 13.1
  in `/usr/local/cuda` (the Windows driver 591.74 supports CUDA 13.1, so torch's own nvrtc 13.2
  makes PTX the driver rejects), and at least ~5 GB of RAM for WSL: the first compile of a size's
  backward pass peaks at about 3.2 GB. `slangpy-torch` is built at install time against the
  installed torch (`[tool.uv.extra-build-dependencies]` in `pyproject.toml`).
