"""Relief mapping on the gnome: (1) bake = sorted surface crossings per texel ray, (2) render =
ray march with insideSolid, then bisection. Uses the real bake (out/bake/garden_gnome_4k.npz)."""
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from nrelief.bake.core import load_bake
from nrelief.gfx.mesh import Mesh

B = load_bake("out/bake/garden_gnome_4k.npz")
D = [b["depth"] for b in B]
RES = D[0].shape[0]
mesh = Mesh("assets/gnome/garden_gnome_4k.gltf")
EXT = mesh.pos.max(0) - mesh.pos.min(0)
ZC = 0.5  # slice through the box (normalized z)


def inside(q):
    """Same test as relief.slang insideSolid: odd number of crossings before q on all 3 axes."""
    ok = np.ones(q.shape[:-1], bool)
    for a in range(3):
        u, v = (a + 1) % 3, (a + 2) % 3
        ix = np.clip((q[..., u] * RES).astype(int), 0, RES - 1)
        iy = np.clip((q[..., v] * RES).astype(int), 0, RES - 1)
        ok &= ((D[a][iy, ix, :] < q[..., a:a + 1]).sum(-1) % 2) == 1
    return ok


# Reference palette, light mode
TEXT, TEXT2, SURF = "#191919", "#666666", "#ffffff"
EDGE, BOX = "#9a9a9a", "#666666"
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"

n = 900
xs = (np.arange(n) + 0.5) / n
X, Y = np.meshgrid(xs, xs)
mask = inside(np.stack([X, Y, np.full_like(X, ZC)], -1))
extent = [0, EXT[0], 0, EXT[1]]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXT})
fig, axs = plt.subplots(1, 2, figsize=(13.3, 7.5), dpi=150, facecolor=SURF)


def base(ax, title):
    ax.imshow(np.where(mask, 1.0, np.nan), origin="lower", extent=extent, cmap="Greys",
              vmin=0, vmax=7, interpolation="nearest")
    ax.contour(X * EXT[0], Y * EXT[1], mask.astype(float), [0.5], colors=EDGE, linewidths=1.0)
    ax.add_patch(plt.Rectangle((0, 0), EXT[0], EXT[1], fill=False, ec=BOX, lw=1.4,
                               ls=(0, (5, 3))))
    ax.set_xlim(-0.22, EXT[0] + 0.05)
    ax.set_ylim(-0.01, EXT[1] + 0.12)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", fontsize=17, fontweight="bold", color=TEXT, pad=12)
    ax.text(EXT[0], EXT[1] + 0.012, "bounding box", ha="right", va="bottom", color=TEXT2,
            fontsize=11)


# ---- Panel 1: bake ------------------------------------------------------------------------------
ax = axs[0]
base(ax, "1. Bake: surface crossings per texel")
iz = int(ZC * RES)
for yn in (0.76, 0.62, 0.43, 0.27, 0.09):
    iy = int(yn * RES)
    y = yn * EXT[1]
    row = D[0][iz, iy]
    hits = np.sort(row[np.isfinite(row)]) * EXT[0]
    ax.plot([-0.02, EXT[0] + 0.02], [y, y], color=BLUE, lw=1.2, alpha=0.55, zorder=3)
    ax.annotate("", (-0.02, y), (-0.06, y),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2), zorder=3)
    for a, b in zip(hits[0::2], hits[1::2]):  # inside between an entry and the next exit
        ax.plot([a, b], [y, y], color=BLUE, lw=3.2, solid_capstyle="butt", zorder=4)
    ax.scatter(hits, np.full_like(hits, y), s=46, color=ORANGE, ec=SURF, lw=1.2, zorder=5)
    ax.text(-0.07, y, f"{len(hits)} hits", ha="right", va="center", fontsize=11, color=TEXT2)
ax.text(0.0, -0.01, "One ray per texel (1024x1024 grid) along each axis X, Y, Z.\n"
        "Each texel stores its sorted crossing depths (up to 4).",
        fontsize=11, color=TEXT2, va="top", transform=ax.transAxes)
ax.legend(handles=[
    Line2D([], [], color=BLUE, lw=1.2, alpha=0.55, label="texel ray (along X)"),
    Line2D([], [], color=BLUE, lw=3.2, label="inside the solid"),
    Line2D([], [], ls="", marker="o", ms=7, color=ORANGE, mec=SURF, label="stored depth"),
], loc="upper left", frameon=False, fontsize=11)

# ---- Panel 2: render (ray march) ----------------------------------------------------------------
ax = axs[1]
base(ax, "2. Render: march the view ray")
cam = np.array([-0.15, 0.52])
target = np.array([0.12, 0.33])
d = (target - cam) / np.linalg.norm(target - cam)
inv = 1 / d
t0, t1 = (0 - cam) * inv, (EXT[:2] - cam) * inv
t_start, t_end = np.minimum(t0, t1).max(), np.maximum(t0, t1).min()


def q(t):
    return np.array([*(cam + d * t) / EXT[:2], ZC])


def P(t):
    return cam + d * t


STEPS = 24  # 256 in the viewer
ts = t_start + (t_end - t_start) * np.arange(STEPS + 1) / STEPS
ins = np.array([inside(q(t)) for t in ts])
k = int(np.argmax(ins))
lo_t, hi_t = ts[k - 1], ts[k]
for _ in range(10):  # REFINE_STEPS bisections
    mid = 0.5 * (lo_t + hi_t)
    lo_t, hi_t = (lo_t, mid) if inside(q(mid)) else (mid, hi_t)
hit = P(hi_t)

ax.plot(*np.c_[cam, P(t_end)], color=BLUE, lw=1.4, zorder=3)
ax.plot(*cam, marker="o", ms=9, color=TEXT, zorder=6)
ax.text(cam[0], cam[1] + 0.02, "camera", ha="center", va="bottom", fontsize=11, color=TEXT2)
ax.scatter(*np.array([P(t) for t in ts[:k]]).T, s=40, facecolor=SURF, ec=BLUE, lw=1.4, zorder=5)
ax.scatter(*np.array([P(t) for t in ts[k + 1:]]).T, s=30, color=ORANGE, lw=0, zorder=5,
           alpha=0.3)
ax.scatter(*P(ts[k]), s=60, color=ORANGE, ec=SURF, lw=1.2, zorder=6)
ax.scatter(*hit, s=280, marker="*", color=VIOLET, ec=SURF, lw=1.2, zorder=7)
ax.text(*(P(t_start) + np.array([-0.008, -0.012])), "enter box\n(tStart)", fontsize=10.5,
        color=TEXT2, ha="right", va="top")
ax.text(*(P(t_end) + np.array([0.012, -0.004])), "exit box (tEnd)", fontsize=10.5, color=TEXT2,
        va="top")
ax.annotate("hit: bisection between\nthe last step outside\nand the first inside",
            hit, (-0.215, 0.30), fontsize=11, color=TEXT, va="center",
            arrowprops=dict(arrowstyle="-", color=TEXT2, lw=1), zorder=8)
ax.text(0.0, -0.01,
        f"Uniform steps along the ray ({STEPS} here, 256 in the viewer). Each step asks\n"
        "insideSolid(q): odd number of stored depths before q, on all 3 axes?\n"
        "The hit then takes color and normal from the baked layer it lands on.",
        fontsize=11, color=TEXT2, va="top", transform=ax.transAxes)
ax.legend(handles=[
    Line2D([], [], ls="", marker="o", ms=7, mfc=SURF, mec=BLUE, mew=1.4, label="step outside"),
    Line2D([], [], ls="", marker="o", ms=8, color=ORANGE, mec=SURF, label="step inside"),
    Line2D([], [], ls="", marker="*", ms=15, color=VIOLET, mec=SURF, label="hit"),
], loc="lower left", bbox_to_anchor=(0.0, 0.02), frameon=False, fontsize=11)

fig.tight_layout(w_pad=3)
os.makedirs("out/figures", exist_ok=True)
out = "out/figures/relief_mapping.png"
fig.savefig(out, facecolor=SURF, bbox_inches="tight", pad_inches=0.25)
print("saved", out, "| first inside step", k, "of", STEPS)
