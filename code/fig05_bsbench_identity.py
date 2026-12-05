# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Replication package note: paths are resolved from this file, so the archive
# runs wherever it is unpacked.  The working tree this was developed in used
# absolute Windows paths; those are the only lines that differ.  The record
# fields are the ones written to results/bsbench_haldiff.json.
# ---------------------------------------------------------------------------
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_DATA = _os.path.join(_ROOT, "results")
_FIGS = _os.path.join(_ROOT, "figures")
_CODE = _os.path.dirname(_os.path.abspath(__file__))
"""Third independent bench: a ball-screw axis measured by another group.

Both panels answer the same objection.  Equation (bidir) is written for a
steering column, so a reader is entitled to ask whether the half-difference law
belongs to steering or to the mechanics steering happens to be made of.  The
data are the constant-velocity round trips of the ball-screw test bench
deposited by Hinze and Zeh (DaRUS-3003, CC BY 4.0): a 400 kg table on a 0.7 m
axis driven by a SIEMENS motor, logged at 1 kHz.

  (a) half-difference against speed.  Nineteen speeds from 15 to 750 mm/s
      lie on the two-term form at R^2 = 0.996; the single 1 mm/s run leaves the
      line upward by 20%.  That excursion is the Stribeck branch, which the
      two-term form does not claim to describe and which sits far outside any
      steering operating point.
  (b) half-difference against position at five speeds.  The level moves with
      speed by 234%, the shape does not move at all: the term knows how fast
      the axis travels and not where it is.
"""
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Point sizes are set per artist below; the fonts come from the paper's style
# file so this figure lettering matches the rest.
from venue_style import force_fonts  # noqa: E402

force_fonts()

SRC = _os.path.join(_DATA, "bsbench_haldiff.json")
OUT_DIR = _FIGS
TAG = "fig05_bsbench_identity"

BLUE = "#2b6cb0"
GREEN = "#2f855a"
GREY = "#4a5568"
RED = "#9b2c2c"


def ink(a):
    return (a, a, a)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.7)
        ax.spines[s].set_color(ink(0.25))
    ax.tick_params(width=0.6, length=2.6, labelsize=6.3, colors=ink(0.25))
    ax.grid(axis="y", color="0.92", lw=0.5)
    ax.set_axisbelow(True)


_doc = json.load(io.open(SRC, encoding="utf-8"))
recs = sorted(_doc["runs"], key=lambda r: r["v"])
v = np.array([r["v"] for r in recs])
hd = np.array([r["half_mean"] for r in recs])
sd = np.array([r["half_sd"] for r in recs])
nb = np.array([r["n_bins"] for r in recs])

keep = v >= 0.010
A = np.c_[np.ones(keep.sum()), v[keep]]
c, *_ = np.linalg.lstsq(A, hd[keep], rcond=None)
pred = A @ c
r2 = 1 - ((hd[keep] - pred) ** 2).sum() / ((hd[keep] - hd[keep].mean()) ** 2).sum()
n = int(keep.sum())
s2 = ((hd[keep] - pred) ** 2).sum() / (n - 2)
se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))

fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.52))
plt.subplots_adjust(left=0.082, right=0.985, top=0.845, bottom=0.190, wspace=0.30)

# ===================== (a) half-difference against speed ====================
ax = axes[0]
xx = np.array([8.0, 800.0])
ax.plot(xx, c[0] + c[1] * xx * 1e-3, "-", color=GREEN, lw=1.35, zorder=2)

ax.errorbar(v[keep] * 1e3, hd[keep], yerr=sd[keep] / np.sqrt(nb[keep]), fmt="o",
            ms=4.0, color=BLUE, ecolor=ink(0.55), elinewidth=0.65, capsize=1.6,
            markeredgecolor="white", markeredgewidth=0.6, zorder=4)
ax.axhline(hd[keep].mean(), ls=(0, (1.8, 2.0)), color=GREY, lw=0.9, zorder=1)
ax.text(797, hd[keep].mean() + 4.0, r"$B=0$", fontsize=6.1, color=GREY,
        va="bottom", ha="right")

sl = v <= 0.0015
ax.errorbar(v[sl] * 1e3, hd[sl], yerr=sd[sl] / np.sqrt(nb[sl]), fmt="s", ms=4.8,
            color="white", ecolor=ink(0.55), elinewidth=0.7, capsize=1.6,
            markeredgecolor=RED, markeredgewidth=1.05, zorder=5, clip_on=False)
dev = 100.0 * (hd[sl][0] / (c[0] + c[1] * v[sl][0]) - 1)
from matplotlib.lines import Line2D
handles = [
    Line2D([0], [0], marker="o", color=BLUE, ls="none", ms=4.4,
           markeredgecolor="white", markeredgewidth=0.6),
    Line2D([0], [0], marker="s", color=RED, ls="none", ms=4.8, markerfacecolor="white",
           markeredgewidth=1.05),
]
ax.legend(handles,
          ["constant-velocity round trips, $n=%d$" % n,
           r"1 mm s$^{-1}$: $+%.0f\%%$, Stribeck branch" % dev],
          fontsize=5.6, frameon=False, loc="upper left",
          bbox_to_anchor=(0.015, 0.760), handlelength=1.05,
          borderpad=0.08, labelspacing=0.30, handletextpad=0.5)

ax.set_xlim(-22, 812)
ax.set_ylim(72, 302)
ax.set_xlabel(r"axis speed $|v|$   (mm s$^{-1}$)", fontsize=6.9)
ax.set_ylabel(r"$\frac{1}{2}(F^{+}-F^{-})$   (N)", fontsize=7.8)
ax.set_title("(a)  half-difference scales with speed", fontsize=7.3, pad=4)
style(ax)
ax.text(0.038, 0.960,
        r"$F_f=%.1f$ N" % c[0] + "\n"
        + r"$B=%.0f$ N s m$^{-1}$" % c[1] + "\n"
        + r"$R^{2}=%.3f$   $n=%d$" % (r2, n),
        transform=ax.transAxes, fontsize=6.0, va="top", color=ink(0.15),
        linespacing=1.36)

# ======================= (b) half-difference against position ==============
ax = axes[1]
pick = [0.015, 0.0999, 0.2499, 0.4999, 0.7499]
cols = ["#74a9cf", "#2b8cbe", "#2171b5", "#08519c", "#08306b"]
labs = []
for sp, col in zip(pick, cols):
    r = min(recs, key=lambda q: abs(q["v"] - sp))
    xs = np.array(r["bins_x"]) * 1e3
    ys = np.array(r["bins_half"])
    xs, ys = xs[1:-1], ys[1:-1]      # first and last bin abut the reversal
    ax.plot(xs, ys, "-o", ms=2.2, lw=1.05, color=col,
            markerfacecolor="white", markeredgewidth=0.5, zorder=3)
    ax.annotate("%.0f" % round(r["v"] * 1e3), (xs[-1], ys[-1]),
                textcoords="offset points", xytext=(4, -0.5), fontsize=5.6,
                color=col, va="center")
# the quoted spread is over every fourteen-bin run, not just the five drawn
cvs = [q["cv"] for q in recs if q["n_bins"] >= 10]
ax.text(0.985, 0.045, "labels: $|v|$ in mm s$^{-1}$   ·   within-run CV %.1f–%.1f%%"
        % (100 * min(cvs), 100 * max(cvs)),
        transform=ax.transAxes, fontsize=5.5, ha="right", color=ink(0.35))

ax.set_xlim(-15, 780)
ax.set_ylim(72, 302)
ax.set_xlabel(r"position along the axis   (mm)", fontsize=6.9)
ax.set_ylabel(r"$\frac{1}{2}(F^{+}-F^{-})$   (N)", fontsize=7.8)
ax.set_title("(b)  level follows speed, not position", fontsize=7.3, pad=4)
style(ax)

fig.savefig(os.path.join(OUT_DIR, TAG + ".pdf"), dpi=600)
fig.savefig(os.path.join(OUT_DIR, TAG + ".png"), dpi=330)
print("F_f=%.2f +- %.2f N   B=%.1f +- %.1f   R2=%.4f   n=%d"
      % (c[0], se[0], c[1], se[1], r2, n))
print("slowest point deviation %+.1f%%" % dev)
print("speed span %.1fx, level span %+.1f%%"
      % (v.max() / v.min(), 100 * (hd.max() / hd.min() - 1)))
print("written", TAG)
