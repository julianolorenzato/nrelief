"""Neural relief on the gnome: (1) one network evaluation per ray instead of marching,
(2) many rays: the network's hits against the relief search. Real bake + trained 64x2 model."""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, os.path.dirname(__file__))
from netnp import load_net, net_eval  # noqa: E402

from nrelief.bake.core import load_bake  # noqa: E402
from nrelief.gfx.mesh import Mesh  # noqa: E402

B = load_bake("out/bake/garden_gnome_4k.npz")
D = [b["depth"] for b in B]
RES = D[0].shape[0]
mesh = Mesh("assets/gnome/garden_gnome_4k.gltf")
EXT = mesh.pos.max(0) - mesh.pos.min(0)
ZC = 0.5
NET = load_net("64x2")


def inside(q):
    ok = np.ones(q.shape[:-1], bool)
    for a in range(3):
        u, v = (a + 1) % 3, (a + 2) % 3
        ix = np.clip((q[..., u] * RES).astype(int), 0, RES - 1)
        iy = np.clip((q[..., v] * RES).astype(int), 0, RES - 1)
        ok &= ((D[a][iy, ix, :] < q[..., a:a + 1]).sum(-1) % 2) == 1
    return ok


TEXT, TEXT2, SURF = "#191919", "#666666", "#ffffff"
EDGE, BOX, MUTED = "#9a9a9a", "#666666", "#c4c4c4"
BLUE, ORANGE, VIOLET = "#257de0", "#f47230", "#6a4ce2"

n = 900
xs = (np.arange(n) + 0.5) / n
X, Y = np.meshgrid(xs, xs)
mask = inside(np.stack([X, Y, np.full_like(X, ZC)], -1))
extent = [0, EXT[0], 0, EXT[1]]
cam = np.array([-0.15, 0.52])


def box_segment(d):
    inv = 1 / d
    t0, t1 = (0 - cam) * inv, (EXT[:2] - cam) * inv
    return np.minimum(t0, t1).max(), np.maximum(t0, t1).min()


def q_of(p):
    return np.array([*(p / EXT[:2]), ZC])


def relief_hit(d, steps=256):
    """The relief search (reference): uniform steps, then 10 bisections. None if no hit."""
    ts_, te_ = box_segment(d)
    ts = ts_ + (te_ - ts_) * np.arange(steps + 1) / steps
    ins = inside(np.array([q_of(cam + d * t) for t in ts]))
    if not ins.any():
        return None
    k = int(np.argmax(ins))
    if k == 0:
        return ts[0]
    lo_t, hi_t = ts[k - 1], ts[k]
    for _ in range(10):
        mid = 0.5 * (lo_t + hi_t)
        lo_t, hi_t = (lo_t, mid) if inside(q_of(cam + d * mid)) else (mid, hi_t)
    return hi_t


def neural_hit(d):
    """One network evaluation: (logit, ray parameter of the predicted hit)."""
    ts_, te_ = box_segment(d)
    entry = q_of(cam + d * ts_)[None]
    dq = np.array([d[0] / EXT[0], d[1] / EXT[1], 0.0])
    dq /= np.linalg.norm(dq)
    logit, t = net_eval(NET, np.clip(entry, 0, 1), dq[None])
    return float(logit[0]), ts_ + float(t[0]) * (te_ - ts_)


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
    ax.plot(*cam, marker="o", ms=9, color=TEXT, zorder=6)
    ax.text(cam[0], cam[1] + 0.02, "camera", ha="center", va="bottom", fontsize=11, color=TEXT2)


# ---- Panel 1: one ray, one evaluation ------------------------------------------------------------
ax = axs[0]
base(ax, "1. Neural: one evaluation per ray")
target = np.array([0.12, 0.33])  # same ray as the relief figure
d = (target - cam) / np.linalg.norm(target - cam)
t_start, t_end = box_segment(d)
logit, t_net = neural_hit(d)
t_ref = relief_hit(d)
P = lambda t: cam + d * t  # noqa: E731

ax.plot(*np.c_[cam, P(t_end)], color=BLUE, lw=1.4, zorder=3)
ax.scatter(*P(t_start), s=90, marker="s", color=BLUE, ec=SURF, lw=1.2, zorder=6)
ax.scatter(*P(t_ref), s=260, marker="*", facecolor=SURF, ec=VIOLET, lw=1.4, zorder=7)
ax.scatter(*P(t_net), s=260, marker="*", color=VIOLET, ec=SURF, lw=1.2, zorder=8)
ax.text(*(P(t_start) + np.array([0.012, 0.012])), "entry point\n+ direction", fontsize=10.5,
        color=TEXT2, ha="left", va="bottom")
ax.text(*(P(t_end) + np.array([0.012, -0.004])), "exit box", fontsize=10.5, color=TEXT2,
        va="top")

# The network as a small flow of boxes, left of the bounding box
flow = ["(entry, dir)  6", "sin/cos encoding  102", "MLP  64 x 2, ReLU", "(hit logit, t)  2"]
x0, w, h, gap, ytop = -0.212, 0.19, 0.032, 0.022, 0.30
for i, label in enumerate(flow):
    y = ytop - i * (h + gap)
    ax.add_patch(FancyBboxPatch((x0, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.008",
                                fc="#eef3fb" if i in (0, 3) else "#f4f4f4",
                                ec=BLUE if i in (0, 3) else EDGE, lw=1.1, zorder=5))
    ax.text(x0 + w / 2, y - h / 2, label, ha="center", va="center", fontsize=10.5, zorder=6)
    if i < len(flow) - 1:
        ax.annotate("", (x0 + w / 2, y - h - gap + 0.002), (x0 + w / 2, y - h - 0.002),
                    arrowprops=dict(arrowstyle="-|>", color=TEXT2, lw=1.1), zorder=6)
ax.annotate("", (x0 + w / 2, ytop + 0.003), P(t_start) + np.array([-0.004, -0.004]),
            arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.1, ls=(0, (3, 2)),
                            connectionstyle="arc3,rad=0.25"), zorder=4)
ybot = ytop - 3 * (h + gap) - h
ax.text(x0 + 0.002, ybot - 0.012, f"logit = {logit:+.1f} > 0: hit\n"
        "t = where, as a fraction\nof the in-box segment", fontsize=10, color=TEXT, va="top", linespacing=1.4)
ax.legend(handles=[
    Line2D([], [], ls="", marker="*", ms=15, color=VIOLET, mec=SURF, label="network hit"),
    Line2D([], [], ls="", marker="*", ms=15, mfc=SURF, mec=VIOLET, mew=1.4,
           label="relief search hit (reference)"),
], loc="upper left", frameon=False, fontsize=11)
ax.text(0.0, -0.01, "No marching and no depth-map reads: the network maps the ray straight to\n"
        "(hit?, where). Color and normal are then read from the bake at that point.",
        fontsize=11, color=TEXT2, va="top", transform=ax.transAxes)

# ---- Panel 2: many rays ----------------------------------------------------------------------------
ax = axs[1]
base(ax, "2. Many rays: network vs. relief search")
ang0 = np.arctan2(*(np.array([0.0, EXT[1] + 0.0]) - cam)[::-1])
ang1 = np.arctan2(*(np.array([EXT[0] * 0.6, 0.0]) - cam)[::-1])
agree = 0
rays = np.linspace(ang0, ang1, 34)
for a in rays:
    d = np.array([np.cos(a), np.sin(a)])
    t_start, t_end = box_segment(d)
    if t_end < t_start:
        continue
    logit, t_net = neural_hit(d)
    t_ref = relief_hit(d)
    net_hits = logit > 0
    agree += net_hits == (t_ref is not None)
    if net_hits:
        ax.plot(*np.c_[cam, cam + d * t_net], color=BLUE, lw=0.8, alpha=0.5, zorder=3)
        ax.scatter(*(cam + d * t_net), s=36, color=VIOLET, ec=SURF, lw=0.8, zorder=6)
    else:
        ax.plot(*np.c_[cam, cam + d * t_end], color=MUTED, lw=0.8, zorder=2)
    if t_ref is not None:
        ax.scatter(*(cam + d * t_ref), s=36, facecolor="none", ec=ORANGE, lw=1.3, zorder=7)
ax.legend(handles=[
    Line2D([], [], ls="", marker="o", ms=7, color=VIOLET, mec=SURF, label="network hit"),
    Line2D([], [], ls="", marker="o", ms=7, mfc="none", mec=ORANGE, mew=1.3,
           label="relief hit"),
    Line2D([], [], color=MUTED, lw=1.2, label="network: miss"),
], loc="lower left", bbox_to_anchor=(0.0, 0.02), frameon=False, fontsize=11)
ax.text(0.0, -0.01, f"The trained 64x2 network on {len(rays)} rays of this slice. Same cost for "
        "every ray;\nthe error is in where it lands (blurrier silhouettes, hits off the surface).",
        fontsize=11, color=TEXT2, va="top", transform=ax.transAxes)

fig.tight_layout(w_pad=3)
os.makedirs("out/figures", exist_ok=True)
out = "out/figures/neural_relief.png"
fig.savefig(out, facecolor=SURF, bbox_inches="tight", pad_inches=0.25)
print("saved", out, "| hit/miss agreement", agree, "of", len(rays))
