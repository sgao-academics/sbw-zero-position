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
"""Figure: the stiffness the fit returns is the stiffness the plant has.

Two quantities in the regression are independent: the zero position comes from
the intercept, the stiffness from the slope.  The plant's torsional stiffness
k_t maps to a rack stiffness 2 k_t / L_arm^2 through the steering geometry, so
the two can be compared without any further assumption.  A model that is right
in structure reproduces the identity across 494 Latin-hypercube points with
k_t, friction, noise, period and detent amplitude all varying at once; a model
that is wrong in structure cannot, because the slope would absorb whatever
else is periodic in position.

This is the check that makes the zero estimate credible rather than merely
small.  The panel is drawn on the admitted points only, since a refused point
has no slope.

Panels
  (a) identified stiffness against the identity, one point per admitted run
  (b) the same as relative error, against the size of the detent
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "joint_robustness.json")
OUT = _os.path.join(_FIGS, "fig10_closure.pdf")
L_ARM = 0.089

d = json.load(io.open(SRC, encoding="utf-8"))
# a refused run is stored as null, not NaN, so it has to be excluded before
# isfinite is asked about it
rows = [r for r in d["rows"]
        if r["err"] is not None and np.isfinite(r["err"])
        and r["K"] is not None and r["K"] > 0]
K = np.array([r["K"] for r in rows])
kt = np.array([r["k_t"] for r in rows])
A6 = np.array([r["A6"] for r in rows])
Ktrue = 2 * kt / L_ARM ** 2
rel = K / Ktrue - 1.0

fig = plt.figure(figsize=(7.16, 2.34))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.30,
                      left=0.085, right=0.982, top=0.87, bottom=0.185)

# ---- (a) identity ----------------------------------------------------------
ax = fig.add_subplot(gs[0, 0])
ax.plot(Ktrue / 1e3, K / 1e3, "o", ms=1.8, mfc=V.SERIES[1], mec="none",
        alpha=0.55, zorder=4)
lim = [min(Ktrue.min(), K.min()) / 1e3 * 0.96, max(Ktrue.max(), K.max()) / 1e3 * 1.04]
ax.plot(lim, lim, "-", color=V.INK, lw=0.9, zorder=3)
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_xlabel(r"$2k_t/L_{\rm arm}^2$ (kN m$^{-1}$)")
ax.set_ylabel(r"identified $K$ (kN m$^{-1}$)")
ax.set_title("(a) %d admitted runs" % len(rows), fontsize=7.8, pad=4)
V.tidy(ax)
ax.text(0.05, 0.94, "median $|\\Delta K|$ = %.2f%%\n95th %.2f%%"
        % (100 * np.median(np.abs(rel)), 100 * np.percentile(np.abs(rel), 95)),
        transform=ax.transAxes, fontsize=6.2, va="top", linespacing=1.4)

# ---- (b) relative error against the detent ---------------------------------
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(A6, rel * 100, "o", ms=1.8, mfc=V.SERIES[1], mec="none", alpha=0.5,
         zorder=4)
edges = np.linspace(A6.min(), A6.max(), 9)
cen, smed = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (A6 >= a) & (A6 < b)
    if m.sum() > 3:
        cen.append(0.5 * (a + b))
        smed.append(np.median(rel[m]) * 100)
ax2.plot(cen, smed, "-s", color=V.SERIES[0], lw=1.2, ms=2.8, mec="white",
         mew=0.5, zorder=5)
ax2.axhline(0, color=V.INK, lw=0.8, zorder=3)
ax2.set_xlabel(r"detent first harmonic $A_6$ (N)")
ax2.set_ylabel(r"$K$ error (%)")
ax2.set_title("(b) no dependence on the detent", fontsize=7.8, pad=4)
V.tidy(ax2)
r = np.corrcoef(A6, rel)[0, 1]
ax2.text(0.04, 0.95, "rank $r$ = %+.2f" % r, transform=ax2.transAxes,
         fontsize=6.2, color="#5A5A5A", va="top",
         bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.4))

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
print("median |dK| %.3f%%   95th %.3f%%   max %.3f%%"
      % (100 * np.median(np.abs(rel)), 100 * np.percentile(np.abs(rel), 95),
         100 * np.abs(rel).max()))
