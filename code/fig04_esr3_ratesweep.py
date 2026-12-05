# -*- coding: utf-8 -*-
# ---------------------------------------------------------------------------
# Replication package note: paths are resolved from this file, so the archive
# runs wherever it is unpacked.  The working tree this was developed in used
# absolute Windows paths; those are the only lines that differ.
# ---------------------------------------------------------------------------
import os as _os
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
_DATA = _os.path.join(_ROOT, "results")
_FIGS = _os.path.join(_ROOT, "figures")
_CODE = _os.path.dirname(_os.path.abspath(__file__))
"""Figure for the controlled rate sweep.

Three panels, each answering one question a reviewer would ask:

  (a) does the half-difference really scale with the rate?  Seven robot rates,
      one point each, with the regression that turns Proposition 2 into numbers,
      and the B = 0 line the earlier draft would have implied;
  (b) where does the friction sit?  Stacked column/rack split from the
      rack-disconnected runs, with the EPS-powered runs overlaid -- powering the
      EPS removes about five sixths of it, which only makes sense if the term is
      mechanical;
  (c) what is left in the mean branch when the tyres are absent?  A periodic
      ripple with the same period at two independent rates: that is f_cog(x).
"""
import io
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Point sizes are set per artist below; the fonts come from the paper's style
# file so this figure lettering matches the rest.
from venue_style import force_fonts  # noqa: E402

force_fonts()

RES = _os.path.join(_DATA, "esr3_rate_sweep.json")
COG = _os.path.join(_DATA, "esr3_cogging.json")
OUT_DIR = _FIGS
TAG = "fig04_esr3_ratesweep"

BLUE = "#2b6cb0"
ORANGE = "#c05621"
GREEN = "#2f855a"
GREY = "#4a5568"
RED = "#9b2c2c"
PURPLE = "#6b46c1"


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


def fit(x, y):
    A = np.vstack([np.ones_like(x), x]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ c
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - np.mean(y)) ** 2)
    return c, r2


recs = json.load(io.open(RES, encoding="utf-8"))
cog = json.load(io.open(COG, encoding="utf-8"))
base = sorted([r for r in recs if r["tag"] == "baseline"], key=lambda r: r["nominal"])
eps = sorted([r for r in recs if r["tag"] == "EPS powered"], key=lambda r: r["nominal"])
disc = sorted([r for r in recs if r["tag"] == "rack disconnected"],
              key=lambda r: r["nominal"])

fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.34))
plt.subplots_adjust(left=0.072, right=0.990, top=0.855, bottom=0.185, wspace=0.36)

# ================= (a) half-difference against rate =====================
ax = axes[0]
x = np.array([r["v_median"] for r in base])
y = np.array([r["half_mean"] for r in base])
err = np.array([r["half_std"] / np.sqrt(max(len(r["bins"]), 1)) for r in base])
c, r2 = fit(x, y)
xx = np.linspace(0, 50, 100)
ax.plot(xx, c[0] + c[1] * xx, "-", color=GREEN, lw=1.25, zorder=1)
ax.errorbar(x, y, yerr=err, fmt="o", ms=4.0, color=BLUE, ecolor=ink(0.50),
            elinewidth=0.7, capsize=1.8, markeredgecolor="white",
            markeredgewidth=0.6, zorder=3)
ax.set_xlim(0, 50)
ax.set_ylim(3.55, 4.50)
ax.set_xlabel(r"robot rate $|v|$  (deg s$^{-1}$)", fontsize=6.8)
ax.set_ylabel(r"$\frac{1}{2}(T^{+}-T^{-})$   (N m)", fontsize=7.6)
ax.set_title("(a)  half-difference scales with rate", fontsize=7.3, pad=4)
style(ax)
ax.text(0.05, 0.955,
        r"$F_f=%.2f$ N m" % c[0] + "\n"
        + r"$B=%.4f$ N m s/deg" % c[1] + "\n"
        + r"$R^{2}=%.3f$" % r2,
        transform=ax.transAxes, fontsize=5.9, va="top", color=ink(0.15),
        linespacing=1.30)
# the hypothesis rejected by this figure
ax.axhline(np.mean(y), ls=(0, (1.6, 2.0)), color=GREY, lw=0.85, zorder=0)
ax.text(49.0, np.mean(y) - 0.045, r"$B=0$", fontsize=5.8, color=GREY,
        ha="right", va="top")

# ================= (b) friction decomposition + EPS =====================
ax = axes[1]
bb = {r["nominal"]: r for r in base}
dd = {r["nominal"]: r for r in disc}
ee = {r["nominal"]: r for r in eps}
rates = sorted(set(bb) & set(dd))
xs = np.arange(len(rates))
fb = np.array([bb[r]["half_mean"] for r in rates])
fd = np.array([dd[r]["half_mean"] for r in rates])
rack = fb - fd
w = 0.58
ax.bar(xs, fd, w, color=BLUE, alpha=0.88, lw=0, label="column side")
ax.bar(xs, rack, w, bottom=fd, color=ORANGE, alpha=0.88, lw=0,
       label="rack side")
for i, b in enumerate(fb):
    ax.text(xs[i], b + 0.12, "%.2f" % b, ha="center", fontsize=5.6, color=ink(0.22))
# EPS-powered results, offset to the right of each bar so the marker is not
# lost inside the column that it is being compared against
ex = [rates.index(r) for r in rates if r in ee]
if ex:
    ev = [ee[rates[i]]["half_mean"] for i in ex]
    ex_off = [i + 0.30 for i in ex]
    ax.plot(ex_off, ev, "^", ms=4.8, color=RED, markeredgecolor="white",
            markeredgewidth=0.6, ls="none", zorder=5)
    for i, v in zip(ex_off, ev):
        ax.annotate("%.2f" % v, (i, v), textcoords="offset points",
                    xytext=(5, 0), fontsize=5.5, color=RED, va="center")
ax.set_xticks(xs)
ax.set_xticklabels(["%d" % r for r in rates], fontsize=6.2)
ax.set_xlim(-0.62, len(rates) - 0.38)
ax.set_ylim(0, 5.6)
ax.set_xlabel(r"robot rate  (deg s$^{-1}$)", fontsize=6.8)
ax.set_ylabel(r"friction   (N m)", fontsize=7.6)
ax.set_title("(b)  where the friction sits", fontsize=7.3, pad=4)
style(ax)
hand = [Line2D([0], [0], color=BLUE, lw=5, alpha=0.88),
        Line2D([0], [0], color=ORANGE, lw=5, alpha=0.88),
        Line2D([0], [0], marker="^", color=RED, ls="none", ms=4.6,
               markeredgecolor="white")]
ax.legend(hand, ["column side", "rack side", "EPS powered"],
          fontsize=5.5, frameon=False, loc="upper left",
          handlelength=1.0, borderpad=0.08, labelspacing=0.20)

# ================= (c) cogging on a tyre-free bench =====================
ax = axes[2]
r0 = base[0]
a = np.array([b["abs_angle"] for b in r0["bins"]])
m = np.array([b["mean"] for b in r0["bins"]])
h = np.array([b["half"] for b in r0["bins"]])
ax.plot(a, h, "-s", ms=2.0, lw=0.9, color=ORANGE, label="half-difference",
        markerfacecolor="white", markeredgewidth=0.5, zorder=2)
ax.plot(a, m, "-o", ms=2.0, lw=0.9, color=BLUE, label=r"mean branch $=f_{\rm cog}$",
        markerfacecolor="white", markeredgewidth=0.5, zorder=3)
ax.axhline(0.0, color=ink(0.45), lw=0.75, zorder=0)
# mark the dominant cogging period found independently in both runs
if cog:
    per = list(cog.values())[0]["peaks"][0]["period_deg"]
    for k in range(1, 5):
        ax.axvline(k * per, color=PURPLE, lw=0.55, ls=(0, (2.4, 2.0)),
                   alpha=0.75, zorder=1)
    ax.annotate(r"$%.0f^{\circ}$" % per, (per, 5.05), fontsize=5.6,
                color=PURPLE, ha="center", va="bottom")
ax.set_xlim(0, 540)
ax.set_ylim(-2.9, 5.6)
ax.set_xlabel(r"$|\theta|$   (deg)", fontsize=6.8)
ax.set_ylabel(r"torque   (N m)", fontsize=7.6)
ax.set_title("(c)  no tyres: the residue is cogging", fontsize=7.3, pad=4)
ax.legend(fontsize=5.5, frameon=False, loc="lower right",
          handlelength=1.3, borderpad=0.08, labelspacing=0.22)
style(ax)

fig.savefig(os.path.join(OUT_DIR, TAG + ".pdf"), dpi=600)
fig.savefig(os.path.join(OUT_DIR, TAG + ".png"), dpi=330)
print("F_f=%.4f B=%.6f R2=%.4f" % (c[0], c[1], r2))
print("column", [round(float(v), 3) for v in fd])
print("rack  ", [round(float(v), 3) for v in rack])
print("eps   ", [(r, round(ee[r]["half_mean"], 3)) for r in rates if r in ee])
print("eps share removed:", [(r, round(1 - ee[r]["half_mean"] / bb[r]["half_mean"], 3))
                             for r in rates if r in ee])
print("written", TAG + ".pdf")
