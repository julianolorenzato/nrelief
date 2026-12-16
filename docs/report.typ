#set text(lang: "en", size: 11pt)
#set par(justify: true)
#set heading(numbering: "1.1")
#set figure(placement: auto)
#set math.equation(numbering: "(1)")
#show table.cell.where(y: 0): strong

// ---------------------------------------------------------------------------
// Image placeholders. While `draft` is true every figure is a dashed box that
// names the file to put there; set it to false once the images are in place.
// The paths point at the files the project already generates (out/figures,
// out/profile/garden_gnome_4k/images): copy them next to this file, or
// adjust the paths.
// ---------------------------------------------------------------------------
#let draft = true

#let img(path, width: 100%, height: 4cm) = if draft {
  rect(width: width, height: height, stroke: (dash: "dashed", paint: gray), inset: 6pt)[
    #align(center + horizon)[#text(fill: gray, size: 8pt)[IMAGE PLACEHOLDER \ #raw(path)]]
  ]
} else {
  image(path, width: width)
}

#let fig(path, caption, width: 100%, height: 5cm) = figure(
  img(path, width: width, height: height),
  caption: caption,
)

= Introduction

This report presents the final project for the Deep Learning for Visual Computing course. The project proposes a new implementation of the relief mapping technique that reduces its rendering cost and opens a path toward neural graphics in this context.

Relief mapping technique renders detailed 3D models without relying on dense and complex polygonal meshes @oliveira2000relief @policarpo2005relief. It works in two stages: a preprocessing stage, in which the relief data of the original mesh is encoded into images; and a real-time rendering stage, in which for each fragment, a ray is cast from the camera position and marched through the relief data in fixed-size steps until it finds the intersection with the surface.

The cost of this search grows with the number of steps. In parallel, neural networks have been used to represent and accelerate appearance and rendering, from neural textures @thies2019deferred to neural materials @kuznetsov2021neumip and real-time neural appearance models @zeltner2024neural. Their use to accelerate the relief search itself, however, is still little explored.

This work proposes estimating the intersection point with a neural network before the usual relief search runs, so that the search can start close to the solution and needs fewer steps. This reduces the GPU time spent per fragment. The network is evaluated once per fragment, with its trained weights loaded from a shared region of the GPU constant memory. Given the ray origin and direction it infers the ray parameter $t$ and a logit $h$ that indicates whether the ray intersects the original mesh. The network is trained per model.

Our first attempt was to predict the final intersection position directly with the network. The results were poor: to be feasible per fragment, the network had to be small, and a small network was not accurate enough in silhouette regions. This motivated a hybrid approach, in which the network provides an approximate starting point and the classical search refines it. Concretely, the search starts at the predicted $t$ minus a safety window, and the logit $h$ is used to skip the search when the ray is predicted to miss.

The main contributions of this work are:

+ a small neural network architecture, light enough to be evaluated per fragment inside a fragment shader, that predicts an approximate ray–surface intersection;
+ a hybrid rendering scheme that combines this prediction with the classical relief search, preserving image quality in silhouette regions;
+ an evaluation showing an 83–88% reduction in search steps and a speedup of up to 1.30× in fragment time, with image quality similar to the original technique (29.0–29.5 dB against 32.5 dB for relief mapping, both measured against the original mesh).

= Methodology

The full pipeline has four stages, shown in @fig-pipeline: (i) the mesh is baked into relief images; (ii) a dataset of rays is labelled by the relief search itself; (iii) a small MLP is trained per model on that dataset; and (iv) the network is evaluated in the fragment shader, either alone (_Neural_ mode) or as the starting point of a shortened search (_Hybrid_ mode). All stages were implemented in Python and Slang, using SlangPy to run the shaders from Python.

#fig(
  "figures/pipeline.png",
  [Overview of the pipeline: bake, dataset labelling, training and real-time rendering. _(Diagram to be drawn.)_],
  height: 4cm,
)

== Relief representation and baseline search <sec-relief>

All computations take place in _box space_: the bounding box of the mesh, $[bold(b)_"min", bold(b)_"max"]$, is mapped to the unit cube,

$ bold(q) = (bold(p) - bold(b)_"min") / (bold(b)_"max" - bold(b)_"min") in [0, 1]^3. $

*Bake.* The mesh is rasterized along each of the three axes at $1024 times 1024$ texels. For each texel, up to four crossings of the axis-aligned ray with the surface are stored, sorted by depth, together with the albedo and the smooth normal at each crossing. This gives 12 layers (3 axes × 4 crossings) of depth, color and normal maps. Because several crossings are stored per texel, the representation is not limited to height fields @policarpo2006nonheight and can encode a full closed object such as the garden gnome used in this work. When a texel has more than four crossings, the thinnest air gaps are filled first, so that solid regions are never deleted.

*Inside test.* A point $bold(q)$ is inside the solid when, along every axis, an odd number of stored crossings lie before it (the `insideSolid` function). Each test costs three texture loads.

*Search.* The fragment shader draws the bounding box. For each fragment, the view ray is clipped to the box, giving the segment $[t_"start", t_"end"]$, and is marched in $N = 256$ uniform steps until the first point inside the solid; ten bisection steps then place the hit on the surface. The hit is then shaded with the baked albedo and normal of the layer that best matches its depth. @fig-relief illustrates the process on a slice of the gnome. Throughout this report, this mode is called _Relief_ and is the baseline.

#fig(
  "out/figures/relief_mapping.png",
  [Relief mapping on a slice through the middle of the gnome's bounding box: the baked crossings per texel ray (left) and the uniform ray march (right).],
)<fig-relief>

The cost of the search is dominated by the number of `insideSolid` calls. On the gnome, a ray that enters the box makes on average 194 calls (@tab-work), most of them in empty space before the surface, or along the whole segment for rays that miss.

== Dataset <sec-dataset>

The network learns to imitate the Relief search, so the dataset is labelled by that search. Rays are labelled on the GPU by a compute kernel that calls exactly the same shader functions as the fragment shader (`intersectBox`, `marchLinear`). The labels are therefore what Relief mode would render, and no Python re-implementation can drift from the shader.

*Uniform rays.* The entry point is sampled uniformly over the surface of the box, choosing faces proportionally to their area, and the direction uniformly over the inward hemisphere of that face. The ray origin is placed slightly outside the box. This covers every view from a camera outside the bounding box.

*Silhouette rays.* Uniform rays rarely pass close to a silhouette, where the hit label changes from miss to hit, and these are exactly the rays the network gets wrong. Half of the dataset is therefore sampled there on purpose: each candidate ray is labelled together with a perturbed copy (origin and direction shifted by a random amount between 0.5 and 4 bake texels), and the pairs whose hit labels differ are kept. Both rays of a pair lie on opposite sides of a silhouette. They are flagged so that metrics can be reported separately for them.

*Labels.* Each ray stores its entry point and direction (inputs), and whether it hits the solid and where (targets). The hit position is normalized to the in-box segment,

$ t = (t_"hit" - t_"start") / (t_"end" - t_"start") in [0, 1]. $

@tab-dataset summarizes the dataset used for the garden gnome. To check that the labels themselves are accurate, they were compared with an exact ray–mesh intersection (Open3D) on 20,000 rays: hit and miss agree on 99.95% of them, and the median hit-point error is about 0.2 texel. The labels are thus not what limits the quality of the network.

#figure(
  table(
    columns: 2,
    align: (left, right),
    inset: 6pt,
    table.header[Property][Value],
    [Rays], [2,000,000],
    [Uniform / silhouette rays], [50% / 50%],
    [Rays that hit the solid], [34.0%],
    [Bake resolution], [$1024 times 1024$ per axis, 4 crossings per texel],
    [Search steps used for labelling], [256 + 10 bisection],
    [Train / validation split], [98% / 2% (1.96M / 40k rays)],
    [File size (compressed `.npz`)], [43 MB],
  ),
  caption: [Dataset for the garden gnome model.],
)<tab-dataset>

== Network architecture <sec-net>

The network is a small multilayer perceptron (@fig-arch). Its input is the ray, $bold(x) = (2 bold(e) - 1, bold(d)) in [-1, 1]^6$, where $bold(e)$ is the entry point on the box and $bold(d)$ the unit direction, both in box space.

*Frequency encoding.* MLPs on raw coordinates learn smooth functions first and fine details very slowly, a phenomenon known as spectral bias @rahaman2019spectral. The hit function is discontinuous at silhouettes and thin parts, so the input is expanded with sines and cosines at increasing frequencies @mildenhall2020nerf @tancik2020fourier:

$ gamma(bold(x)) = (bold(x), sin(2^k pi bold(x)), cos(2^k pi bold(x)))_(k = 0, ..., L-1), $

with $L = 8$, giving $6 + 12 L = 102$ features. The highest frequency has a period of about four texels at the bake resolution.

*Layers.* The encoding is followed by two hidden layers with ReLU activations and a linear output layer with two values: the hit logit $h$ ($h > 0$ means a hit) and the position $t = sigma(o_2)$. Three widths were evaluated, named by width × depth: 32x2, 48x2 and 64x2 (@tab-arch). Wider and deeper networks (up to 128 units and 3 layers) were tried first; they were more accurate but far too expensive per fragment (@sec-shader).

#fig(
  "figures/architecture.png",
  [Network architecture: frequency encoding of the ray, two hidden ReLU layers, and the two outputs $h$ and $t$. _(Diagram to be drawn.)_],
  height: 3.5cm,
)<fig-arch>

#figure(
  table(
    columns: 5,
    align: (left, right, right, right, right),
    inset: 6pt,
    table.header[Network][Layers][Parameters][Multiply–adds / fragment][Weights size],
    [32x2], [102 → 32 → 32 → 2], [4,418], [4,352], [17.3 KiB],
    [48x2], [102 → 48 → 48 → 2], [7,394], [7,296], [28.9 KiB],
    [64x2], [102 → 64 → 64 → 2], [10,882], [10,752], [42.5 KiB],
  ),
  caption: [Evaluated network sizes. All three fit in GPU constant memory.],
)<tab-arch>

== Training <sec-training>

The loss combines a classification term for the hit and a regression term for its position:

$ cal(L) = "BCE"(h, y_"hit") + lambda_t dot 1 / abs(cal(H)) sum_(i in cal(H)) abs(hat(t)_i - t_i) dot s_i, $ <eq-loss>

where $cal(H)$ is the set of rays that hit in the batch (for misses, $t$ is undefined), $s_i$ is the length of the ray's in-box segment, and $lambda_t = 10$. Multiplying by $s_i$ turns the error in $t$ into a distance in box units, so short and long segments are penalized consistently.

The networks are trained with Adam @kingma2015adam, learning rate $5 dot 10^(-3)$ with cosine decay to zero, batches of 4096 rays, for 30 epochs (about 14,400 steps), in 32-bit float. The hyperparameters were chosen with a short search (12 epochs per configuration); smaller batches (more optimization steps) and a larger width helped most, while more encoding frequencies (10 instead of 8) made no difference.

*One network for training and rendering.* The network is defined only once, in a Slang shader module. Its forward pass is generic over where the weights are stored: during training it reads them from a PyTorch tensor through SlangPy, and Slang's automatic differentiation provides the backward pass; during rendering it reads them from constant memory. There is therefore no separate PyTorch copy of the network that could disagree with the shader. As a check, the shader's outputs were compared with a reference implementation on 4096 rays: hit decisions agree in 100% of them, and the largest differences are $3.5 dot 10^(-4)$ in the logit and $3 dot 10^(-5)$ in $t$ (float32 rounding).

*Metrics.* During training we report, on the validation set: the hit accuracy, the median and 95th percentile of the hit-position error in texels ($abs(Delta t) dot s dot 1024$, over rays that hit in both prediction and label), and the same metrics on the silhouette rays only. Always predicting "miss" would already reach 66% accuracy on uniform rays, so accuracy alone is not informative.

== Shader integration <sec-shader>

The network runs inside the fragment shader, once per fragment. Three implementation choices made this feasible:

- *Constant memory.* All threads of a warp read the same weight at the same time. Stored in a constant buffer, that read is broadcast to all threads, while a structured buffer goes through the normal memory path. This alone gave a 3.6× speedup for the 64x2 network (from 4.6 ms to 1.13 ms per frame).
- *Compile-time sizes.* The network is a generic type, `MLP<FREQS, HIDDEN, DEPTH>`, so the activations are fixed-size local arrays that stay in registers, and the loops over outputs are unrolled. Each size has its own fragment entry point and compiled shader.
- *Transposed weights.* The weight matrices are stored input-major, so the outputs of one input are contiguous, matching the order in which the unrolled loop reads them.

@tab-netcost shows why the network had to be this small: a 128x3 network costs more than ten times the whole Relief search.

#figure(
  table(
    columns: 3,
    align: (left, left, right),
    inset: 6pt,
    table.header[Network][Weights in][GPU time per frame],
    [128x3], [structured buffer], [21.6 ms],
    [64x2], [structured buffer], [4.6 ms],
    [64x2], [constant memory], [1.13 ms],
    [32x2], [constant memory], [0.38 ms],
    [_Relief search (reference)_], [–], [_1.38 ms_],
  ),
  caption: [Cost of evaluating the network alone (Neural mode) on a Titan Xp at 1280×720.],
)<tab-netcost>

== Render modes <sec-modes>

*Neural.* The network replaces the search: after the box test, the network is evaluated once; if $h <= 0$ the fragment is discarded, otherwise the hit is placed at $t_"hit" = t_"start" + t (t_"end" - t_"start")$ and shaded exactly as in Relief mode (@fig-neural).

#fig(
  "out/figures/neural_relief.png",
  [Neural mode: one network evaluation per ray. The network's hits compared with the relief search on the same slice.],
)<fig-neural>

*Hybrid.* The network output is used as an initial guess that the classical search confirms and refines (@fig-hybrid, @alg-hybrid):

+ If $h < -3$, the ray is taken as a confident miss and discarded without any search.
+ Otherwise, the relief search runs only inside a window of ±64 texels around the predicted position, with the same step size as the full search, so it misses nothing that the full search would find inside that window.
+ If the window starts inside the solid, the surface lies before it, and the segment between $t_"start"$ and the window is searched.
+ If the window contains no surface and $h >= 0$ (the network believed it was a hit), the guess was too far off and the full search runs as a fallback.
+ If the window contains no surface and $-3 <= h < 0$, the ray is discarded.

Every visible hit is therefore found by the real relief search; the network only decides where to look and which rays to skip. The thresholds and the window size were chosen from the validation rays of the 64x2 model: below $h = -3$ there are almost no true hits (0.14% of the silhouette rays), and a ±64 texel window contains 88–92% of the true hits.

#fig(
  "out/figures/hybrid_relief.png",
  [Hybrid mode: the network's guess, the ±64 texel search window around it, and the outcome of each ray (rejected, hit in window, fallback, discarded).],
)<fig-hybrid>

#figure(
  kind: "algorithm",
  supplement: [Algorithm],
  align(left, block(stroke: 0.5pt, inset: 8pt, width: 100%)[
    ```
    (tStart, tEnd) = intersectBox(camPos, dir)
    (h, t) = netEval(entry, dir)                  // once per fragment
    if h < -3:            discard                 // confident miss
    guess = tStart + t * (tEnd - tStart)
    [lo, hi] = [guess - 64 texels, guess + 64 texels] ∩ [tStart, tEnd]
    k = march(lo, hi)                             // same step size as Relief
    if k > 0:             shade(hit)              // surface found in the window
    elif k == 0:          march(tStart, lo); shade(hit)   // window began inside the solid
    elif h >= 0:          march(tStart, tEnd); shade(hit) // fallback: full search
    else:                 discard                 // unsure and nothing found
    ```
  ]),
  caption: [Hybrid fragment shader.],
)<alg-hybrid>

@fig-rationale summarizes why this combination works: the cutoff on $h$ removes about half of the rays at the cost of a single network evaluation, and the window around the guess contains most hits, so the expensive full search is needed for very few rays.

#fig(
  "out/figures/hybrid_rationale.png",
  [Rationale for Hybrid: cost against quality of each mode, distribution of the distance between the guess and the true hit, and the fraction of true hits below each logit cutoff.],
)<fig-rationale>

= Experimental setup

All experiments use the _garden gnome_ model, which has thin parts (ears, hat brim, lantern cage) and a complex silhouette. Training was run with PyTorch and SlangPy on CUDA. Rendering was measured on an NVIDIA Titan Xp, at 1280×720, using the D3D12 backend, from four camera positions on an orbit around the object.

*Speed.* GPU time of the render pass, measured with timestamp queries, one frame per submission. Each measurement draws for at least 0.5 s before timing, so that the GPU clocks have recovered from idle (with a fixed number of warm-up frames, idle clocks inflated some numbers by up to 15×). The reported value is the mean over views of each view's median over 60 frames; three consecutive runs agree within about 3%.

*Search work.* Number of `insideSolid` calls per ray entering the box, counted with atomic counters in the shader, and for Hybrid, the share of rays that take each branch of @alg-hybrid.

*Image quality.* All modes are compared with _Standard_, the original mesh rasterized with its textures, which is the ground truth that both the relief bake and the networks approximate. Relief's own error against Standard is therefore the best a network imitating it can reach. The metrics are:
- PSNR and SSIM @wang2004ssim, computed only over the object region (pixels where either image shows the object): the frame is about 90% background, which all modes get right, and whole-frame values would hide the differences;
- silhouette IoU, plus _missing_ pixels (object in Standard, background in the mode) and _extra_ pixels (the opposite), as a share of Standard's object pixels;
- _color differs_: share of object pixels where some channel differs by more than 8/255.

= Results

== Training

@tab-train shows the training results. Each step up in width gains about one point of hit accuracy and 2–4 texels of median position error. On silhouette rays, however, accuracy stays around 60% for all sizes: these are rays within four texels of an edge, deliberately the hardest cases, and the network can only place the edge approximately. Train and validation metrics differ by less than 0.4 points at every size, so there is no overfitting: the networks are limited by capacity, not by data. Consistently, retraining with a larger dataset (2M rays) improved the results only marginally. @fig-curves shows the training curves.

#figure(
  table(
    columns: 7,
    align: (left, right, right, right, right, right, right),
    inset: 5pt,
    table.header[Network][Train time][Final loss][Hit acc. train / val][Silhouette acc. val][$t$ error median (texels)][$t$ error p95 (texels)],
    [32x2], [61 s], [0.799], [95.41% / 95.47%], [59.0%], [20.5], [116.8],
    [48x2], [73 s], [0.727], [96.36% / 96.22%], [61.4%], [18.9], [100.1],
    [64x2], [89 s], [0.677], [97.14% / 96.83%], [63.2%], [16.1], [94.3],
  ),
  caption: [Training results (30 epochs, 1.96M training rays, 40k validation rays). Accuracy and $t$ error are measured on uniformly sampled rays; silhouette accuracy on rays sampled near silhouettes.],
)<tab-train>

#fig(
  "figures/training_curves.png",
  [Training loss and validation metrics per epoch for the three network sizes. _(Plot from the `history` field of each model's `meta.json`.)_],
)<fig-curves>

== Rendering speed

@tab-speed shows the GPU time per frame. Neural mode is the fastest at every size, since it runs no search at all, but its quality is not acceptable (@sec-quality). Hybrid with the 32x2 network is 1.30× faster than Relief. With 48x2 and 64x2, Hybrid is slower than Relief: the better guess saves search work, but the larger network costs more to evaluate than that saves.

Part of the cost is not the network evaluation itself: compiling a network into the shader increases its register usage even when the network is not run. Relief drawn with the shader that contains the network takes 1.22, 1.46 and 1.63 ms for 32x2, 48x2 and 64x2, against 1.38 ms without it.

#figure(
  table(
    columns: 5,
    align: (left, left, right, right, right),
    inset: 6pt,
    table.header[Mode][Network][GPU time (ms)][Δ vs Relief (ms)][Speed-up],
    [Relief], [–], [1.377], [–], [1.00×],
    [Neural], [32x2], [0.366], [−1.011], [3.76×],
    [Neural], [48x2], [0.657], [−0.720], [2.10×],
    [Neural], [64x2], [1.126], [−0.251], [1.22×],
    [Hybrid], [32x2], [*1.063*], [*−0.314*], [*1.30×*],
    [Hybrid], [48x2], [1.499], [+0.122], [0.92×],
    [Hybrid], [64x2], [1.982], [+0.605], [0.69×],
  ),
  caption: [GPU time per frame (Titan Xp, 1280×720, mean over 4 views). Speed-up above 1 is faster than Relief.],
)<tab-speed>

== Search work

@tab-work explains Hybrid's speed. The cutoff on $h$ removes 41–49% of the rays that enter the box with no search at all, and 34–36% of them find the surface inside the window. Only 2.5–3.9% fall back to the full search. As a result, Hybrid performs 83–88% fewer `insideSolid` calls than Relief (23.6–32.5 against 194.1 per ray). A better network shifts work from the search to the rejection: from 32x2 to 64x2, the rejected share grows from 41% to 49% and the discarded share falls from 18% to 11%.

#figure(
  table(
    columns: 8,
    align: (left, right, right, right, right, right, right, right),
    inset: 5pt,
    table.header[Mode][`insideSolid` / ray][vs Relief][Rejected ($h < -3$)][Hit in window][Searched before window][Full-search fallback][Discarded (unsure)],
    [Relief], [194.1], [100%], [–], [–], [–], [–], [–],
    [Hybrid 32x2], [32.5], [16.7%], [41.1%], [33.5%], [3.2%], [3.9%], [18.3%],
    [Hybrid 48x2], [26.4], [13.6%], [46.0%], [34.5%], [2.8%], [2.5%], [14.2%],
    [Hybrid 64x2], [23.6], [12.2%], [49.3%], [35.7%], [1.6%], [2.7%], [10.8%],
  ),
  caption: [Search work per ray entering the bounding box. Neural mode runs no search (0 calls). The Hybrid columns are shares of the rays entering the box.],
)<tab-work>

== Image quality <sec-quality>

@tab-quality compares every mode with the original mesh. Relief itself reaches 32.5 dB and a silhouette IoU of 0.999: this is the error of the bake, and the ceiling for both neural modes. Neural mode stays at 13–15 dB with an SSIM around 0.6, and changes the silhouette of 7–11% of the object pixels. Hybrid reaches 29.0–29.5 dB, an SSIM of 0.97 and an IoU of 0.997–0.998, within about 3 dB of Relief, and its share of pixels with a visibly different color (1.5%) is close to Relief's (1.1%).

#figure(
  table(
    columns: 8,
    align: (left, left, right, right, right, right, right, right),
    inset: 5pt,
    table.header[Mode][Network][PSNR (dB)][SSIM][Silhouette IoU][Missing][Extra][Color differs],
    [Relief], [–], [32.50], [0.983], [0.9989], [0.08%], [0.03%], [1.09%],
    [Neural], [32x2], [13.30], [0.561], [0.8953], [6.19%], [4.79%], [37.61%],
    [Neural], [48x2], [14.71], [0.600], [0.9270], [4.73%], [2.78%], [35.36%],
    [Neural], [64x2], [15.00], [0.620], [0.9303], [4.14%], [3.05%], [32.82%],
    [Hybrid], [32x2], [29.00], [0.971], [0.9966], [0.31%], [0.02%], [1.55%],
    [Hybrid], [48x2], [29.24], [0.973], [0.9976], [0.22%], [0.03%], [1.53%],
    [Hybrid], [64x2], [29.48], [0.974], [0.9973], [0.24%], [0.03%], [1.50%],
  ),
  caption: [Image quality against Standard (the original mesh), averaged over 4 views. PSNR, SSIM and _color differs_ cover only the object region.],
)<tab-quality>

@fig-qualitative shows the renders and their difference from Standard. In Neural mode two kinds of artifact appear. The first is wrong hit/miss decisions at silhouettes and thin parts: the ears are missing, and the hat brim, shirt hem and hand have ragged edges; in the difference image the silhouette is shifted, red on one side and blue on the other. The second is a hit placed in front of or behind the surface: since the baked maps are axis projections, an off-surface point reads its color from a shifted texel, which smears the texture (the lantern, the belt buckle and the boots). Large smooth regions such as the face look correct, because a small depth error there barely changes the texel that is read.

Hybrid removes both artifacts, because every shaded hit is found by the relief search. Its remaining error is a small number of holes (the _missing_ column, 0.2–0.3%), which correspond to true hits that the network rejected with $h < -3$, or that fell outside the window with $-3 <= h < 0$.

#figure(
  grid(
    columns: 4,
    gutter: 4pt,
    img("out/profile/garden_gnome_4k/images/view0_standard.png", height: 3.2cm),
    img("out/profile/garden_gnome_4k/images/view0_relief.png", height: 3.2cm),
    img("out/profile/garden_gnome_4k/images/view0_neural_64x2.png", height: 3.2cm),
    img("out/profile/garden_gnome_4k/images/view0_hybrid_64x2.png", height: 3.2cm),
    align(center)[_reference_],
    img("out/profile/garden_gnome_4k/images/view0_relief_diff.png", height: 3.2cm),
    img("out/profile/garden_gnome_4k/images/view0_neural_64x2_diff.png", height: 3.2cm),
    img("out/profile/garden_gnome_4k/images/view0_hybrid_64x2_diff.png", height: 3.2cm),
    align(center)[Standard], align(center)[Relief], align(center)[Neural 64x2], align(center)[Hybrid 64x2],
  ),
  caption: [Renders (top) and difference from Standard (bottom) for one view. Gray: color difference (4× the largest channel difference). Red: object missing. Blue: extra object.],
)<fig-qualitative>

#figure(
  grid(
    columns: 3,
    gutter: 4pt,
    img("crops/neural_ears.png", height: 3cm),
    img("crops/neural_lantern.png", height: 3cm),
    img("crops/hybrid_holes.png", height: 3cm),
    align(center)[(a)], align(center)[(b)], align(center)[(c)],
  ),
  caption: [Close-ups: (a) Neural, missing ears and ragged silhouette; (b) Neural, texture smearing on the lantern; (c) Hybrid, the small holes left by rejected hits. _(Crops to be taken from the viewer.)_],
)<fig-closeups>

== Speed–quality trade-off

@fig-tradeoff places every mode on a plot of GPU time against PSNR. Neural is fast but far from the quality of Relief; Hybrid has close to Relief's quality, and only Hybrid 32x2 is also faster. Among the Hybrid modes, the larger networks gain only 0.5 dB, while their cost grows faster than the search work they save. For this model, the smallest network is the best choice.

#fig(
  "figures/tradeoff.png",
  [GPU time per frame against PSNR for every mode and network size. _(Plot from `out/profile/garden_gnome_4k/results.json`; left panel of `out/figures/hybrid_rationale.png`.)_],
)<fig-tradeoff>

= Discussion and limitations

*Network cost against saved work.* The speedup of Hybrid depends on the balance between the cost of the network and the search it saves. Search work falls with network size (from 32.5 to 23.6 calls per ray), but the network cost grows faster, and compiling the network in also raises the register pressure of the whole shader. The current gain is therefore modest (1.30×) and only for the smallest network.

*Silhouettes remain hard for small MLPs.* Even with half of the dataset sampled near silhouettes, silhouette accuracy stays around 60%. The hit function is discontinuous, and a small MLP with a frequency encoding is still biased toward smooth functions. More data barely helps (the networks are capacity-limited). This is the main reason why the network cannot replace the search, and why the hybrid scheme is needed.

*Fixed thresholds.* The logit cutoff ($-3$) and the window (±64 texels) were tuned on one model. They trade holes for speed: a lower cutoff or a larger window would reduce the remaining holes at a higher cost.

*Scope of the evaluation.* All results come from a single model (the garden gnome), a single GPU and four views. One network must be trained per model, and the training rays only cover cameras outside the bounding box; a camera inside the box is outside the training distribution.

= Conclusion and future work

This work proposed using a small neural network to accelerate the ray search of relief mapping. A network trained per model predicts, from the ray, whether it hits the object and where, and is evaluated once per fragment with its weights in constant memory. Using the network alone (Neural mode) is fast, but a network small enough for a fragment shader cannot represent silhouettes and thin parts accurately, and image quality drops to 13–15 dB. Using it instead as a starting point for the classical search (Hybrid mode) keeps the quality close to the original technique (29.0–29.5 dB against 32.5 dB, silhouette IoU 0.997) while performing 83–88% fewer search steps, and with the 32x2 network it renders 1.30× faster than relief mapping.

Several directions could increase the speedup:

- *Cheaper inference:* 16-bit weights and activations, or cooperative evaluation in which the threads of a warp share the matrix products (as in hardware-accelerated MLPs @zeltner2024neural);
- *Learned encodings:* feature grids such as multiresolution hash encodings @muller2022instant may represent silhouettes better than frequency encodings, at a similar cost;
- *Adaptive window:* predicting the uncertainty of $t$ together with $t$ itself, so that the search window adapts per ray instead of being fixed at ±64 texels;
- *Broader evaluation:* more models, GPUs and resolutions, and a network that generalizes across models instead of being trained per model.

#bibliography("refs.bib", style: "ieee")
