"""Hybrid relief on the gnome: (1) the network's guess, then a short relief search in a window
around it, (2) many rays, colored by what Hybrid did with each. Same logic as gfx.slang
(RenderMode::Hybrid). Real bake + trained 64x2 model."""
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

# gfx.slang constants
LOGIT_MIN, FALLBACK_LOGIT, WINDOW_TEXELS, STEPS, REFINE = -3.0, 0.0, 64.0, 256, 10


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
BLUE, ORANGE, VIOLET, AQUA = "#257de0", "#f47230", "#6a4ce2", "#00b894"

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


def march(d, lo, hi, steps):
    """relief.slang marchSegment: (index of the first step inside or -1, hitT, step params)."""
    dt = (hi - lo) / steps
    ts = lo + dt * np.arange(steps + 1)
    ins = inside(np.array([q_of(cam + d * t) for t in ts]))
    if not ins.any():
        return -1, hi, ts
    i = int(np.argmax(ins))
    a, b = (ts[i], ts[i]) if i == 0 else (ts[i - 1], ts[i])
    for _ in range(REFINE):
        mid = 0.5 * (a + b)
        a, b = (a, mid) if inside(q_of(cam + d * mid)) else (mid, b)
    return i, b, ts[: i + 1]


def hybrid(d):
    """gfx.slang RenderMode::Hybrid for the ray `d`. Returns a dict describing what happened."""
    t_start, t_end = box_segment(d)
    entry = np.clip(q_of(cam + d * t_start), 0, 1)[None]
    dq = np.array([d[0] / EXT[0], d[1] / EXT[1], 0.0])
    logit, t = net_eval(NET, entry, (dq / np.linalg.norm(dq))[None])
    logit, t = float(logit[0]), float(t[0])
    r = {"t_start": t_start, "t_end": t_end, "logit": logit}
    if logit < LOGIT_MIN:
        return {**r, "case": "reject"}
    guess = t_start + t * (t_end - t_start)
    delta = WINDOW_TEXELS / (RES * np.linalg.norm(dq))
    lo, hi = max(t_start, guess - delta), min(t_end, guess + delta)
    dt = (t_end - t_start) / STEPS
    win_steps = int(np.clip(np.ceil((hi - lo) / dt), 1, STEPS))
    first, hit_t, ts = march(d, lo, hi, win_steps)
    r.update(guess=guess, lo=lo, hi=hi, steps=ts, first=first)
    if first > 0 or (first == 0 and lo == t_start):
        return {**r, "case": "window", "hit": hit_t}
    if first == 0:
        _, hit_t, _ = march(d, t_start, lo, int(np.clip(np.ceil((lo - t_start) / dt), 1, STEPS)))
        return {**r, "case": "before", "hit": hit_t}
    if logit >= FALLBACK_LOGIT:
        first, hit_t, _ = march(d, t_start, t_end, STEPS)
        return {**r, "case": "fallback", "hit": hit_t if first >= 0 else None}
    return {**r, "case": "empty"}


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


# ---- Panel 1: one ray -------------------------------------------------------------------------------
ax = axs[0]
base(ax, "1. Hybrid: guess, then search a window")
target = np.array([0.12, 0.33])  # same ray as the other figures
d = (target - cam) / np.linalg.norm(target - cam)
r = hybrid(d)
P = lambda t: cam + d * t  # noqa: E731


def draw_ray(a, zoom):
    a.plot(*np.c_[cam, P(r["t_end"])], color=BLUE, lw=1.4, zorder=3)
    a.plot(*np.c_[P(r["lo"]), P(r["hi"])], color=VIOLET, lw=26 if zoom else 9, alpha=0.2,
           solid_capstyle="butt", zorder=2)
    steps = np.array([P(t) for t in r["steps"]])
    if zoom:
        a.scatter(*steps[:-1].T, s=40, facecolor=SURF, ec=BLUE, lw=1.4, zorder=5)
        a.scatter(*steps[-1], s=60, color=ORANGE, ec=SURF, lw=1.2, zorder=6)
    a.scatter(*P(r["guess"]), s=130 if zoom else 70, marker="D", facecolor=SURF, ec=VIOLET,
              lw=1.6, zorder=7)
    a.scatter(*P(r["hit"]), s=300 if zoom else 200, marker="*", color=VIOLET, ec=SURF, lw=1.2,
              zorder=8)


draw_ray(ax, zoom=False)
ax.text(*(P(r["t_end"]) + np.array([0.012, -0.004])), "exit box", fontsize=10.5, color=TEXT2,
        va="top")

# Zoom on the window, bottom left
axins = ax.inset_axes([-0.215, 0.015, 0.2, 0.30], transform=ax.transData)
axins.imshow(np.where(mask, 1.0, np.nan), origin="lower", extent=extent, cmap="Greys", vmin=0,
             vmax=7, interpolation="nearest")
axins.contour(X * EXT[0], Y * EXT[1], mask.astype(float), [0.5], colors=EDGE, linewidths=1.0)
draw_ray(axins, zoom=True)
p0, p1 = P(r["steps"][0]), P(r["guess"])
c = 0.5 * (p0 + p1)
half = 0.75 * np.linalg.norm(p1 - p0) + 0.002
axins.set_xlim(c[0] - half, c[0] + half)
axins.set_ylim(c[1] - half * 1.5, c[1] + half * 1.5)
axins.set_xticks([])
axins.set_yticks([])
for sp in axins.spines.values():
    sp.set_edgecolor(TEXT2)
ax.indicate_inset_zoom(axins, edgecolor=TEXT2, alpha=0.8)
lab = dict(fontsize=10, color=TEXT, zorder=9, textcoords=axins.transAxes,
           arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.8))
axins.annotate("network guess", P(r["guess"]), (0.45, 0.12), **lab)
axins.annotate("hit", P(r["hit"]), (0.08, 0.30), **lab)
axins.annotate(f"{len(r['steps'])} steps", P(r["steps"][2]), (0.05, 0.88), **lab)
axins.text(0.95, 0.70, "window:\n+-64 texels\naround\nthe guess", transform=axins.transAxes,
           fontsize=10, color=VIOLET, ha="right", va="top", zorder=9)

ax.text(-0.215, EXT[1] + 0.115,
        f"1. Network guess (here logit {r['logit']:+.1f}). logit < -3: discard, no search.\n"
        "2. Relief search only in a window of +-64 texels around the guess.\n"
        "3. Window empty: full search if logit >= 0, else discard.",
        fontsize=10.5, color=TEXT, va="top", linespacing=1.5)
ax.text(0.0, -0.01, f"{len(r['steps'])} relief steps here instead of the full search's 256: "
        "the network says\nwhere to look, the search puts the hit exactly on the surface.",
        fontsize=11, color=TEXT2, va="top", transform=ax.transAxes)

# ---- Panel 2: many rays ---------------------------------------------------------------------------
ax = axs[1]
base(ax, "2. Many rays: what Hybrid does")
CASES = {  # case -> (color, label)
    "window": (VIOLET, "hit in window"),
    "before": (ORANGE, "searched before window"),
    "fallback": (AQUA, "full-search fallback"),
    "reject": (MUTED, "discarded: logit < -3"),
    "empty": (TEXT2, "discarded: window empty"),
}
ang0 = np.arctan2(*(np.array([0.0, EXT[1]]) - cam)[::-1])
ang1 = np.arctan2(*(np.array([EXT[0] * 0.6, 0.0]) - cam)[::-1])
rays = np.linspace(ang0, ang1, 34)
counts = dict.fromkeys(CASES, 0)
for a in rays:
    d = np.array([np.cos(a), np.sin(a)])
    r = hybrid(d)
    counts[r["case"]] += 1
    color = CASES[r["case"]][0]
    if r["case"] in ("reject", "empty"):
        ax.plot(*np.c_[cam, cam + d * r["t_end"]], color=color, lw=0.8,
                ls="-" if r["case"] == "reject" else (0, (3, 2)), zorder=2)
        continue
    ax.plot(*np.c_[cam + d * r["lo"], cam + d * r["hi"]], color=VIOLET, lw=5, alpha=0.18,
            solid_capstyle="butt", zorder=3)
    end = r["hit"] if r.get("hit") is not None else r["t_end"]
    ax.plot(*np.c_[cam, cam + d * end], color=BLUE, lw=0.8, alpha=0.5, zorder=3)
    if r.get("hit") is not None:
        ax.scatter(*(cam + d * r["hit"]), s=36, color=color, ec=SURF, lw=0.8, zorder=6)
handles = [Line2D([], [], ls="", marker="o", ms=7, color=CASES[c][0], mec=SURF,
                  label=f"{CASES[c][1]} ({counts[c]})") for c in ("window", "before", "fallback")
           if counts[c]]
handles += [Line2D([], [], color=CASES[c][0], lw=1.2, ls="-" if c == "reject" else (0, (3, 2)),
                   label=f"{CASES[c][1]} ({counts[c]})") for c in ("reject", "empty") if counts[c]]
handles.append(Line2D([], [], color=VIOLET, lw=5, alpha=0.18, label="searched window"))
ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(-0.02, 1.02), frameon=False,
          fontsize=10, ncol=2, columnspacing=1.2)
ax.text(0.0, -0.01, f"The trained 64x2 network on {len(rays)} rays of this slice. Hits land on "
        "the surface\nlike Relief, with a fraction of its steps; the guess only picks where "
        "to search.", fontsize=11, color=TEXT2, va="top", transform=ax.transAxes)

fig.tight_layout(w_pad=3)
os.makedirs("out/figures", exist_ok=True)
out = "out/figures/hybrid_relief.png"
fig.savefig(out, facecolor=SURF, bbox_inches="tight", pad_inches=0.25)
print("saved", out, "| cases", counts)
