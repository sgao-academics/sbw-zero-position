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
"""Figure: the estimator's cost, measured through its own code path.

Both forms are in the paper: a batch regression that solves the problem once at
the end of the sweep, and a recursive form that updates per sample.  The batch
cost is linear in the retained sample count -- the candidate-period scan is 21
least-squares solves on the same matrix, and the covariance is a 9 x 9 inverse
-- so the whole comparison with a 200 us control step is arithmetic.

Measured on this machine, so the absolute numbers are machine-dependent; the
slope and the fact that it is linear are not.

Panels
  (a) batch cost against sample count, with the linear fit
  (b) how many control periods that is, which is what decides whether the batch
      form can run in the loop
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "cost.json")
OUT = _os.path.join(_FIGS, "fig17_cost.pdf")

d = json.load(io.open(SRC, encoding="utf-8"))
rows = d["rows"]
ns = np.array([r["n"] for r in rows], dtype=float)
ms = np.array([r["ms"] for r in rows], dtype=float)
step_us = d["control_step_us"]
slope = d["fit"]["slope_ms_per_sample"]
icpt = d["fit"]["intercept_ms"]

fig = plt.figure(figsize=(7.16, 2.32))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30,
                      left=0.085, right=0.982, top=0.87, bottom=0.185)

# ---- (a) cost against n ----------------------------------------------------
ax = fig.add_subplot(gs[0, 0])
ax.plot(ns / 1e3, ms, "o", ms=3.6, mfc=V.SERIES[1], mec="white", mew=0.5,
        zorder=5, label="measured")
xx = np.linspace(0, ns.max() * 1.03, 50)
ax.plot(xx / 1e3, slope * xx + icpt, "-", color=V.SERIES[0], lw=1.1,
        zorder=4, label="linear fit")
ax.set_xlabel(r"retained samples ($10^3$)")
ax.set_ylabel("batch cost (ms)")
ax.set_title("(a) linear in the sample count", fontsize=7.8, pad=4)
ax.legend(loc="upper left", fontsize=6.1, borderpad=0.3)
V.tidy(ax)
ax.text(0.96, 0.12, "%.2f $\\mu$s per sample\n$R^2$ = %.3f"
        % (slope * 1e3, d["fit"]["r2"]), transform=ax.transAxes, fontsize=6.2,
        ha="right", linespacing=1.4)

# ---- (b) in units of the control period ------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
per = ms * 1e3 / step_us
ax2.semilogy(ns / 1e3, per, "-o", color=V.SERIES[1], lw=1.35, ms=3.4,
             mec="white", mew=0.5, zorder=5)
ax2.axhline(1.0, color=V.SERIES[2], lw=1.0, ls=(0, (5, 1.6)), zorder=3)
ax2.text(ns.min() / 1e3, 1.15, " one control step", fontsize=6.1,
         color=V.SERIES[2], va="bottom")
ax2.axhline(d["us_per_step"] / step_us, color=V.SERIES[3], lw=1.0,
            ls=(0, (1, 1.3)), zorder=3)
ax2.text(ns.max() / 1e3, d["us_per_step"] / step_us * 1.25,
         "recursive, %.1f $\\mu$s " % d["us_per_step"], fontsize=6.1,
         color=V.SERIES[3], ha="right", va="bottom")
ax2.set_xlabel(r"retained samples ($10^3$)")
ax2.set_ylabel("control periods")
ax2.set_title("(b) why the recursive form exists", fontsize=7.8, pad=4)
V.tidy(ax2, minor=False)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
print("slope %.3f us/sample  intercept %.2f ms  per-step %.2f us"
      % (slope * 1e3, icpt, d["us_per_step"]))
print("baseline 16k samples -> %.1f ms = %.0f control periods"
      % (slope * 16000 + icpt, (slope * 16000 + icpt) * 1e3 / step_us))
