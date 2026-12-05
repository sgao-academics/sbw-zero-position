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
"""Figure: every static estimator the paper argues against, implemented and run
on the same data stream as the observer.

A reviewer is entitled to say "we use a better static method", so the baselines
are not straw men: they run from the naive first crossing to a stroke-wide least
squares line, which is the most generous static estimator available and is
accurate at low noise.  Three noise levels, three seeds, nine true zeros.

The result that matters is the crossover.  The raw-sample observer is the best
of the seven at the sensor resolution the vehicle actually has (5 um), and the
1 mm binned form overtakes it once noise is an order of magnitude worse --
because averaging is exactly what suppresses noise and exactly what erases the
detent.  That is the trade-off the design makes, stated where it flips.

Panels
  (a) median |error| for all seven estimators at three noise levels
  (b) the two bidirectional forms against the strongest static one, so the
      crossover is visible rather than asserted
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "static_baselines.json")
OUT = _os.path.join(_FIGS, "fig11_static.pdf")
TOL = 0.5

d = json.load(io.open(SRC, encoding="utf-8"))
noises = d["noises"]

ORDER = [
    ("bidir_raw", "raw bidirectional (observer)"),
    ("bidir_bin", "binned bidirectional, 1 mm"),
    ("lsq_zero", "stroke-wide line fit"),
    ("zero_mean", "both-direction crossing mean"),
    ("hyst_mid", "envelope midpoint"),
    ("zero_smooth", "first crossing, smoothed"),
    ("zero_raw", "first crossing, raw"),
]
HIGHLIGHT = {"bidir_raw": V.SERIES[1], "bidir_bin": V.SERIES[3]}
MARK = ["o", "s", "^"]
GREY = ["#8A8A8A", "#B4B4B4", "#D6D6D6"]


def med(key, noise):
    return d["%s@%gum" % (key, noise)]["median_abs"]


fig = plt.figure(figsize=(7.16, 2.42))
gs = fig.add_gridspec(1, 2, width_ratios=[1.30, 1.0], wspace=0.24,
                      left=0.205, right=0.985, top=0.87, bottom=0.175)

# ---- (a) strip plot, one row per estimator --------------------------------
ax = fig.add_subplot(gs[0, 0])
for i, (k, _lab) in enumerate(ORDER):
    vals = [med(k, n) for n in noises]
    ax.plot([min(vals), max(vals)], [i, i], color="#D0D0D0", lw=0.8, zorder=2)
    for j, (n, val) in enumerate(zip(noises, vals)):
        col = HIGHLIGHT.get(k, GREY[j])
        ax.plot([val], [i], marker=MARK[j], ms=3.4, color=col, mec=V.INK,
                mew=0.45, zorder=4)
ax.set_xscale("log")
ax.axvline(TOL, color=V.SERIES[2], lw=1.0, ls=(0, (5, 1.6)), zorder=1)
ax.text(TOL * 1.18, -1.02, r"$0.5^\circ$", fontsize=6.1, color=V.SERIES[2],
        va="center", ha="left")
ax.set_yticks(np.arange(len(ORDER)))
ax.set_yticklabels([lab for _, lab in ORDER], fontsize=6.5)
ax.invert_yaxis()
ax.set_ylim(len(ORDER) - 0.45, -1.25)
ax.set_xlabel(r"median $|\varepsilon|$ ($^\circ$)")
ax.set_title("(a) seven static estimators", fontsize=7.8, pad=4)
ax.set_xlim(5e-4, 2e1)
V.tidy(ax, minor=False)
# key for the three noise levels, laid out in the empty band above the first row
_xk = [6.2e-4, 2.6e-3, 1.05e-2]
for j in range(3):
    ax.plot([_xk[j]], [-1.02], marker=MARK[j], ms=3.4, color=GREY[j],
            mec=V.INK, mew=0.45, zorder=5, ls="none")
    ax.text(_xk[j] * 1.7, -1.02, ["5", "50", "500"][j], fontsize=5.9,
            va="center")
ax.text(_xk[2] * 4.6, -1.02, r"$\mu$m", fontsize=5.9, va="center")

# ---- (b) the crossover -----------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
xs = np.array(noises, dtype=float)
for k, lab, col, mk in (
        ("bidir_raw", "raw (observer)", V.SERIES[1], "o"),
        ("bidir_bin", "binned 1 mm", V.SERIES[3], "s"),
        ("lsq_zero", "stroke-wide line", V.SERIES[0], "^")):
    ys = np.array([med(k, n) for n in noises])
    ax2.loglog(xs, ys, "-" + mk, color=col, lw=1.35, ms=3.4, mec="white",
               mew=0.5, label=lab, zorder=5)
ax2.axhline(TOL, color=V.SERIES[2], lw=1.0, ls=(0, (5, 1.6)), zorder=3)
ax2.axvline(5.0, color="#8A8A8A", lw=0.8, ls=(0, (2, 1.5)), zorder=2)
ax2.text(5.0, 4.6, " vehicle sensor", fontsize=5.9, color="#5A5A5A",
         rotation=90, va="top")
ax2.set_xlabel(r"position noise ($\mu$m)")
ax2.set_ylabel(r"median $|\varepsilon|$ ($^\circ$)")
ax2.set_title("(b) the trade-off has a crossover", fontsize=7.8, pad=4)
ax2.set_xlim(4, 700)
ax2.set_ylim(5e-4, 8)
ax2.legend(loc="lower right", fontsize=6.0, borderpad=0.3)
V.tidy(ax2, minor=False)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.10)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
for k, lab in ORDER:
    print("  %-32s 5um %.4f   50um %.4f   500um %.4f"
          % (lab, med(k, 5.0), med(k, 50.0), med(k, 500.0)))
