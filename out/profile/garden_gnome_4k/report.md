# Benchmark: garden_gnome_4k

NVIDIA TITAN Xp, 1280x720, 4 views around the orbit, 60 timed frames per measurement (after 10 warm-up), linearSteps=256. 2026-12-04 16:33, took 43 s.

Speed is compared with **Relief**, the search the networks replace. Image quality is compared with **Standard**, the original mesh rasterized: the ground truth the relief impostor and the networks approximate. GPU times are the mean over views of each view's median. Image metrics are averaged over views; PSNR, SSIM and *color differs* cover only the object region (pixels where either image shows the object), since the background is trivially right.

## Speed (GPU ms per frame)

| Mode | Network | Params | GPU ms | vs Relief (ms) | Speed-up vs Relief |
|---|---|---:|---:|---:|---:|
| Relief | - | - | 1.377 | +0.000 | 1.00x |
| Neural | 32x2 | 4418 | 0.366 | -1.011 | 3.76x |
| Hybrid | 32x2 | 4418 | 1.063 | -0.314 | 1.30x |
| Neural | 48x2 | 7394 | 0.657 | -0.720 | 2.10x |
| Hybrid | 48x2 | 7394 | 1.499 | +0.122 | 0.92x |
| Neural | 64x2 | 10882 | 1.126 | -0.251 | 1.22x |
| Hybrid | 64x2 | 10882 | 1.982 | +0.605 | 0.69x |

*Speed-up* above 1 is faster than Relief. Relief here uses the shader without a network; drawn with each network's shader (the network compiled in but not run) it takes: 32x2 1.222 ms, 48x2 1.464 ms, 64x2 1.632 ms.

## Image quality vs Standard

| Mode | Network | PSNR (dB) | SSIM | Silhouette IoU | Missing | Extra | Color differs |
|---|---|---:|---:|---:|---:|---:|---:|
| Relief | - | 32.50 | 0.9832 | 0.9989 | 0.08% | 0.03% | 1.09% |
| Neural | 32x2 | 13.30 | 0.5614 | 0.8953 | 6.19% | 4.79% | 37.61% |
| Hybrid | 32x2 | 29.00 | 0.9707 | 0.9966 | 0.31% | 0.02% | 1.55% |
| Neural | 48x2 | 14.71 | 0.5997 | 0.9270 | 4.73% | 2.78% | 35.36% |
| Hybrid | 48x2 | 29.24 | 0.9726 | 0.9976 | 0.22% | 0.03% | 1.53% |
| Neural | 64x2 | 15.00 | 0.6196 | 0.9303 | 4.14% | 3.05% | 32.82% |
| Hybrid | 64x2 | 29.48 | 0.9743 | 0.9973 | 0.24% | 0.03% | 1.50% |

*Relief*'s row is the error of the baked relief itself, the best a network imitating it can reach. *Missing* / *Extra*: object pixels of Standard that the mode lacks / adds, as a share of Standard's object pixels. *Color differs*: pixels both show where a channel is off by more than 8/255. The same comparisons against Relief are in results.json (`vs_relief`).

## Search work

| Mode | Network | insideSolid calls / ray | vs Relief | Rejected (no search) | Hit in window | Searched before window | Full-search fallback | Discarded (unsure) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Relief | - | 194.1 | 100.00% | - | - | - | - | - |
| Neural | 32x2 | 0.0 | 0.00% | - | - | - | - | - |
| Hybrid | 32x2 | 32.5 | 16.72% | 41.13% | 33.53% | 3.16% | 3.88% | 18.29% |
| Neural | 48x2 | 0.0 | 0.00% | - | - | - | - | - |
| Hybrid | 48x2 | 26.4 | 13.62% | 45.97% | 34.54% | 2.83% | 2.46% | 14.20% |
| Neural | 64x2 | 0.0 | 0.00% | - | - | - | - | - |
| Hybrid | 64x2 | 23.6 | 12.15% | 49.28% | 35.65% | 1.60% | 2.66% | 10.80% |

insideSolid calls (depth-map tests of the relief search) per ray entering the box; Neural runs no search. The Hybrid shares are of the rays entering the box.

## Training

Relief has no network to train; Neural and Hybrid of one size share the same network.

| Network | Params | Train rays | Epochs | Train time | Final train loss | Hit acc. train / val | Silhouette acc. train / val | t error median train / val (texels) | t error p95 val (texels) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32x2 | 4418 | 1960000 | 30 | 61 s | 0.7991 | 95.41% / 95.47% | 59.01% / 59.02% | 19.93 / 20.54 | 116.8 |
| 48x2 | 7394 | 1960000 | 30 | 73 s | 0.7267 | 96.36% / 96.22% | 61.79% / 61.42% | 18.08 / 18.88 | 100.1 |
| 64x2 | 10882 | 1960000 | 30 | 89 s | 0.6765 | 97.14% / 96.83% | 63.37% / 63.22% | 15.47 / 16.09 | 94.3 |

Train metrics are measured on a sample of training rays as large as the validation set; the gap to validation shows overfitting. Hit accuracy and t error are on uniformly sampled rays; silhouette accuracy on the rays sampled near silhouettes. `-`: not in meta.json (trained before these were recorded; retrain to fill in).

## Images

The final frame of each mode, per view, cropped to the region where any of them shows the object (the full frames are rendered at the benchmark resolution). Under each, its difference from Standard, the reference. Each difference pixel is computed from the two 8-bit sRGB frames, as displayed:

- **Both show the object:** gray, brightness = 4 x the largest absolute difference among the R, G and B channels, clipped to 255. Black means identical; white means a channel is off by 64/255 or more. A gray level above 32 is the *color differs* threshold of the quality table (> 8/255).
- **Red (missing):** Standard shows the object there and the mode shows background, i.e. a hole or a silhouette that is too small.
- **Blue (extra):** the mode shows the object where Standard shows background, i.e. a silhouette that is too large.
- **Black:** both show background.

A pixel is background when it has exactly the clear color, read from an empty frame. Red and blue are the *Missing* and *Extra* pixels of the quality table.

### View 1

| | Standard | Relief | Neural 32x2 | Hybrid 32x2 | Neural 48x2 | Hybrid 48x2 | Neural 64x2 | Hybrid 64x2 |
|---|---|---|---|---|---|---|---|---|
| Render | <img src="images/view0_standard.png" width="150"> | <img src="images/view0_relief.png" width="150"> | <img src="images/view0_neural_32x2.png" width="150"> | <img src="images/view0_hybrid_32x2.png" width="150"> | <img src="images/view0_neural_48x2.png" width="150"> | <img src="images/view0_hybrid_48x2.png" width="150"> | <img src="images/view0_neural_64x2.png" width="150"> | <img src="images/view0_hybrid_64x2.png" width="150"> |
| Diff vs Standard | reference | <img src="images/view0_relief_diff.png" width="150"> | <img src="images/view0_neural_32x2_diff.png" width="150"> | <img src="images/view0_hybrid_32x2_diff.png" width="150"> | <img src="images/view0_neural_48x2_diff.png" width="150"> | <img src="images/view0_hybrid_48x2_diff.png" width="150"> | <img src="images/view0_neural_64x2_diff.png" width="150"> | <img src="images/view0_hybrid_64x2_diff.png" width="150"> |

### View 2

| | Standard | Relief | Neural 32x2 | Hybrid 32x2 | Neural 48x2 | Hybrid 48x2 | Neural 64x2 | Hybrid 64x2 |
|---|---|---|---|---|---|---|---|---|
| Render | <img src="images/view1_standard.png" width="150"> | <img src="images/view1_relief.png" width="150"> | <img src="images/view1_neural_32x2.png" width="150"> | <img src="images/view1_hybrid_32x2.png" width="150"> | <img src="images/view1_neural_48x2.png" width="150"> | <img src="images/view1_hybrid_48x2.png" width="150"> | <img src="images/view1_neural_64x2.png" width="150"> | <img src="images/view1_hybrid_64x2.png" width="150"> |
| Diff vs Standard | reference | <img src="images/view1_relief_diff.png" width="150"> | <img src="images/view1_neural_32x2_diff.png" width="150"> | <img src="images/view1_hybrid_32x2_diff.png" width="150"> | <img src="images/view1_neural_48x2_diff.png" width="150"> | <img src="images/view1_hybrid_48x2_diff.png" width="150"> | <img src="images/view1_neural_64x2_diff.png" width="150"> | <img src="images/view1_hybrid_64x2_diff.png" width="150"> |

### View 3

| | Standard | Relief | Neural 32x2 | Hybrid 32x2 | Neural 48x2 | Hybrid 48x2 | Neural 64x2 | Hybrid 64x2 |
|---|---|---|---|---|---|---|---|---|
| Render | <img src="images/view2_standard.png" width="150"> | <img src="images/view2_relief.png" width="150"> | <img src="images/view2_neural_32x2.png" width="150"> | <img src="images/view2_hybrid_32x2.png" width="150"> | <img src="images/view2_neural_48x2.png" width="150"> | <img src="images/view2_hybrid_48x2.png" width="150"> | <img src="images/view2_neural_64x2.png" width="150"> | <img src="images/view2_hybrid_64x2.png" width="150"> |
| Diff vs Standard | reference | <img src="images/view2_relief_diff.png" width="150"> | <img src="images/view2_neural_32x2_diff.png" width="150"> | <img src="images/view2_hybrid_32x2_diff.png" width="150"> | <img src="images/view2_neural_48x2_diff.png" width="150"> | <img src="images/view2_hybrid_48x2_diff.png" width="150"> | <img src="images/view2_neural_64x2_diff.png" width="150"> | <img src="images/view2_hybrid_64x2_diff.png" width="150"> |

### View 4

| | Standard | Relief | Neural 32x2 | Hybrid 32x2 | Neural 48x2 | Hybrid 48x2 | Neural 64x2 | Hybrid 64x2 |
|---|---|---|---|---|---|---|---|---|
| Render | <img src="images/view3_standard.png" width="150"> | <img src="images/view3_relief.png" width="150"> | <img src="images/view3_neural_32x2.png" width="150"> | <img src="images/view3_hybrid_32x2.png" width="150"> | <img src="images/view3_neural_48x2.png" width="150"> | <img src="images/view3_hybrid_48x2.png" width="150"> | <img src="images/view3_neural_64x2.png" width="150"> | <img src="images/view3_hybrid_64x2.png" width="150"> |
| Diff vs Standard | reference | <img src="images/view3_relief_diff.png" width="150"> | <img src="images/view3_neural_32x2_diff.png" width="150"> | <img src="images/view3_hybrid_32x2_diff.png" width="150"> | <img src="images/view3_neural_48x2_diff.png" width="150"> | <img src="images/view3_hybrid_48x2_diff.png" width="150"> | <img src="images/view3_neural_64x2_diff.png" width="150"> | <img src="images/view3_hybrid_64x2_diff.png" width="150"> |
