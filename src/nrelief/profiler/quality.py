"""Image agreement between a render and the reference (Relief) render of the same view.

Frames are mostly background, which every mode gets right, so averaging over the whole frame
would make every mode look nearly perfect. PSNR, SSIM and the color check are therefore taken
over the object region only: the pixels where either image shows the object.
"""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

COLOR_TOLERANCE = 8  # of 255: a pixel "differs" when a channel is further apart than this
SSIM_WINDOW = 11
SSIM_SIGMA = 1.5
SSIM_C1 = 0.01**2
SSIM_C2 = 0.03**2


def object_mask(img: np.ndarray, background: np.ndarray) -> np.ndarray:
    return ~(img == background).all(-1)


def _gauss() -> np.ndarray:
    x = np.arange(SSIM_WINDOW) - SSIM_WINDOW // 2
    g = np.exp(-(x**2) / (2 * SSIM_SIGMA**2))
    return g / g.sum()


def _blur(x: np.ndarray) -> np.ndarray:
    """Separable Gaussian blur, 'valid' borders (the output is SSIM_WINDOW - 1 smaller)."""
    g = _gauss()
    x = sliding_window_view(x, SSIM_WINDOW, axis=0) @ g
    return sliding_window_view(x, SSIM_WINDOW, axis=1) @ g


def _luma(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float64) @ np.array([0.299, 0.587, 0.114]) / 255.0


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """SSIM (Wang et al. 2004, Gaussian window) of the luma of two RGB images; the map is
    SSIM_WINDOW - 1 pixels smaller than the images in each dimension."""
    x, y = _luma(a), _luma(b)
    mx, my = _blur(x), _blur(y)
    vx = _blur(x * x) - mx * mx
    vy = _blur(y * y) - my * my
    cov = _blur(x * y) - mx * my
    return ((2 * mx * my + SSIM_C1) * (2 * cov + SSIM_C2)) / (
        (mx * mx + my * my + SSIM_C1) * (vx + vy + SSIM_C2)
    )


def compare(img: np.ndarray, ref: np.ndarray, background: np.ndarray) -> dict:
    """Agreement of `img` with `ref` (both (H, W, 3) uint8):
    - iou: object pixels in both / in either (silhouette agreement, 1 = identical);
    - missing / extra: share of the reference's object pixels that `img` lacks / adds;
    - psnr_db, ssim: over the object region (pixels where either shows the object);
    - color_differs: share of pixels both cover where a channel is off by > COLOR_TOLERANCE."""
    a, b = object_mask(img, background), object_mask(ref, background)
    union, both = a | b, a & b
    n_ref = max(int(b.sum()), 1)
    diff = img.astype(np.float64) - ref.astype(np.float64)
    mse = float((diff[union] ** 2).mean()) / 255.0**2 if union.any() else 0.0
    half = SSIM_WINDOW // 2
    region = union[half:-half, half:-half]
    ssim = ssim_map(img, ref)[region]
    return {
        "iou": float(both.sum() / max(int(union.sum()), 1)),
        "missing": float((b & ~a).sum() / n_ref),
        "extra": float((a & ~b).sum() / n_ref),
        "psnr_db": float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf"),
        "ssim": float(ssim.mean()) if ssim.size else 1.0,
        "color_differs": float((np.abs(diff).max(-1) > COLOR_TOLERANCE)[both].mean())
        if both.any() else 0.0,
    }


DIFF_GAIN = 4.0  # gray level = DIFF_GAIN x the largest channel difference (64/255 and up: white)
DIFF_MISSING = (255, 40, 40)  # red: the reference shows the object, the image doesn't
DIFF_EXTRA = (40, 140, 255)  # blue: the image shows the object, the reference doesn't


def diff_image(img: np.ndarray, ref: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Difference of `img` from `ref` as an RGB image, for inspection:
    - where both show the object: gray, DIFF_GAIN x the largest absolute difference of the three
      8-bit channels (black = identical, white = off by 64/255 or more);
    - silhouette errors: DIFF_MISSING / DIFF_EXTRA where only the reference / only the image
      shows the object;
    - where both show background: black."""
    d = np.abs(img.astype(np.int16) - ref.astype(np.int16)).max(-1).astype(np.float64)
    g = np.clip(d * DIFF_GAIN, 0, 255).astype(np.uint8)
    out = np.repeat(g[..., None], 3, axis=-1)
    a, b = object_mask(img, background), object_mask(ref, background)
    out[b & ~a] = DIFF_MISSING
    out[a & ~b] = DIFF_EXTRA
    return np.ascontiguousarray(out)


def crop_box(images: list[np.ndarray], background: np.ndarray, margin: int = 16):
    """(y0, y1, x0, x1) bounding every object pixel of `images`, plus `margin`; the whole frame
    if none shows the object."""
    mask = np.zeros(images[0].shape[:2], bool)
    for img in images:
        mask |= object_mask(img, background)
    h, w = mask.shape
    if not mask.any():
        return 0, h, 0, w
    ys, xs = np.nonzero(mask.any(1))[0], np.nonzero(mask.any(0))[0]
    return (max(ys[0] - margin, 0), min(ys[-1] + 1 + margin, h),
            max(xs[0] - margin, 0), min(xs[-1] + 1 + margin, w))
