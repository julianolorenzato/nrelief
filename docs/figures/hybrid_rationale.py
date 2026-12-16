"""Why Hybrid works: (A) cost vs. quality of Relief, Neural and Hybrid (out/profile results),
(B) how close the network's guess lands to the true hit (the search window), (C) how safely a
very negative logit means a miss (the rejection threshold). B and C use the trained 64x2 model on
the uniform rays of the dataset."""
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from netnp import load_net, net_eval  # noqa: E402

WINDOW, LOGIT_MIN = 64.0, -3.0  # gfx.slang HYBRID_WINDOW_TEXELS, HYBRID_LOGIT_MIN
TEXT, TEXT2, SURF, GRID = "#191919", "#666666", "#ffffff", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

# ---- data -------------------------------------------------------------------------------------
prof = json.load(open("out/profile/garden_gnome_4k/results.json"))
base, nets = prof["baseline"], prof["networks"]
points = [("Relief", None, base["relief_work"]["inside_solid_per_ray"],
           base["relief_quality"]["vs_standard"]["psnr_db"])]
for size, n in nets.items():
    points.append(("Neural", size, 0.0, n["quality"]["neural"]["vs_standard"]["psnr_db"]))
    points.append(("Hybrid", size, n["hybrid_work"]["inside_solid_per_ray"],
                   n["quality"]["hybrid"]["vs_standard"]["psnr_db"]))

d = np.load("out/dataset/garden_gnome_4k.npz")
u = ~d["boundary"]
entry, dirs = d["entry"][u].astype(float), d["dir"][u].astype(float)
hit, t_true = d["hit"][u], d["t"][u]
with np.errstate(divide="ignore", invalid="ignore"):
    exit_t = np.where(dirs > 0, (1 - entry) / dirs, np.where(dirs < 0, -entry / dirs, np.inf))
seg = np.maximum(exit_t.min(1), 0)
res = int(d["resolution"])
logit, t_pred = net_eval(load_net("64x2"), entry, dirs)
searched = hit & (logit >= LOGIT_MIN)
err = np.abs(t_pred - t_true)[searched] * seg[searched] * res  # texels along the ray
in_window = (err <= WINDOW).mean()
rejected = logit < LOGIT_MIN
lost = (rejected & hit).sum() / hit.sum()

# ---- figure -----------------------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "text.color": TEXT,
                     "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2})
fig = plt.figure(figsize=(13.3, 7.5), dpi=150, facecolor=SURF)
gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1], hspace=0.55, wspace=0.28)
fig.suptitle("Why Hybrid: the network is a cheap hint, the relief search keeps it exact",
             x=0.06, ha="left", fontsize=18, fontweight="bold", color=TEXT, y=0.99)


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", color=TEXT, pad=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# A: cost vs. quality
ax = fig.add_subplot(gs[:, 0])
style(ax, "A. Cost vs. quality (gnome, 4 views)")
colors = {"Relief": BLUE, "Neural": ORANGE, "Hybrid": AQUA}
for mode in colors:
    pts = [p for p in points if p[0] == mode]
    ax.scatter([p[2] for p in pts], [p[3] for p in pts], s=90, color=colors[mode], ec=SURF,
               lw=1.5, zorder=3)
    x, y = np.mean([p[2] for p in pts]), max(p[3] for p in pts)
    sizes = ", ".join(p[1] for p in pts if p[1])
    label = mode + (f"\n({sizes})" if sizes else "")
    ax.annotate(label, (x, y), (12, 8 if mode != "Neural" else 14), textcoords="offset points",
                fontsize=12, color=TEXT, fontweight="bold" if mode == "Hybrid" else None)
ax.set_xlabel("depth-map tests per ray (insideSolid calls)")
ax.set_ylabel("PSNR vs. the original mesh (dB)")
ax.set_xlim(-12, 215)
ax.set_ylim(10, 35)
ax.text(0.02, 0.02, "Relief: exact but ~194 tests per ray.\nNeural: no tests, but far from "
        "the surface.\nHybrid: close to Relief's quality with ~1/7 of its tests.",
        transform=ax.transAxes, fontsize=11, color=TEXT2, va="bottom")

# B: where the guess lands
ax = fig.add_subplot(gs[0, 1])
style(ax, "B. The guess lands close to the surface")
bins = np.linspace(0, 200, 51)
ax.hist(np.clip(err, 0, 200), bins=bins, color=BLUE, ec=SURF, lw=0.5)
ax.axvspan(0, WINDOW, color=AQUA, alpha=0.15, lw=0)
ax.axvline(WINDOW, color=AQUA, lw=2)
ax.text(WINDOW + 4, ax.get_ylim()[1] * 0.92, f"search window: +-{WINDOW:.0f} texels\n"
        f"{100 * in_window:.0f}% of the hits fall inside", fontsize=11, color=TEXT, va="top")
ax.set_xticks([0, 50, 100, 150, 200], ["0", "50", "100", "150", "200+"])
ax.set_xlabel("distance from the network's guess to the true hit (texels)")
ax.set_ylabel("rays")
ax.set_yticks([])

# C: when the network is sure of a miss
ax = fig.add_subplot(gs[1, 1])
style(ax, "C. A very negative logit is a sure miss")
bins = np.linspace(-25, 15, 61)
ax.hist(np.clip(logit[~hit], -25, 15), bins=bins, color=ORANGE, alpha=0.85, label="true miss")
ax.hist(np.clip(logit[hit], -25, 15), bins=bins, color=BLUE, alpha=0.85, label="true hit")
ax.axvline(LOGIT_MIN, color=TEXT, lw=1.5, ls=(0, (4, 2)))
ax.set_ylim(0, ax.get_ylim()[1] * 1.55)
ax.text(-25, ax.get_ylim()[1] * 0.97,
        f"logit < -3: discarded, no search\n{100 * rejected.mean():.0f}% of the rays, "
        f"only {100 * lost:.3f}% of the hits", fontsize=11, color=TEXT, ha="left", va="top")
ax.set_xlabel("network hit logit")
ax.set_ylabel("rays")
ax.set_yticks([])
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.8), frameon=False, fontsize=11)

n_rays = f"{len(hit):,}".replace(",", " ")
fig.text(0.06, 0.005, "A: out/profile (Titan Xp, 1280x720). B, C: trained 64x2 network on "
         f"{n_rays} uniform dataset rays.", fontsize=10, color=TEXT2)
os.makedirs("out/figures", exist_ok=True)
out = "out/figures/hybrid_rationale.png"
fig.savefig(out, facecolor=SURF, bbox_inches="tight", pad_inches=0.25)
print(f"saved {out} | in window {in_window:.3f}, rejected {rejected.mean():.3f}, lost {lost:.5f}")
