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
"""Figure: the zero estimate as a distribution, not a single number.

The paper used to report one realisation (0.0038 deg), and a 23-sample change
in the retained set moved it to 0.0018 deg.  Neither number is a property of
the estimator; the distribution is.  This figure reports it over 800
realisations with the true zero drawn over the accessible window.

Panels
  (a) distribution of the signed error, against the single number the paper
      used to quote
  (b) |error| against the true zero: the error grows with the operating offset,
      which is the curvature of the tyre aligning force showing up as an
      unmodelled intercept -- still two orders below the acceptance limit
  (c) empirical CDF of |error| with the reported half-width marked
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "mc_zero_positions.json")
OUT = _os.path.join(_FIGS, "fig07_mc.pdf")
LEGACY = 0.0038                 # the single realisation the paper quoted
CI95 = 0.0096                   # reported delta-method half-width

d = json.load(io.open(SRC, encoding="utf-8"))
s = d["summary"]
rows = d["rows"]
err = np.array([r["err"] for r in rows])
d0 = np.array([r["d0"] for r in rows])
ae = np.abs(err)

fig = plt.figure(figsize=(7.16, 2.34))
gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.0, 1.0],
                      wspace=0.36, left=0.068, right=0.982,
                      top=0.87, bottom=0.185)

# ---- (a) distribution of the signed error ---------------------------------
ax = fig.add_subplot(gs[0, 0])
bins = np.linspace(err.min() - 2e-4, err.max() + 2e-4, 34)
ax.hist(err * 1e3, bins=bins * 1e3, color="#C9C9C9", edgecolor=V.INK,
        linewidth=0.5, zorder=3)
top = ax.get_ylim()[1]
for q, lab, ha in ((5, "P5", "right"), (95, "P95", "left")):
    xq = np.percentile(err, q) * 1e3
    ax.axvline(xq, color=V.SERIES[1], lw=0.9, ls=(0, (4, 1.6)), zorder=4)
    ax.text(xq, top * 1.02, lab, fontsize=6.0, color=V.SERIES[1], ha=ha,
            va="bottom")
ax.axvline(np.median(err) * 1e3, color=V.SERIES[1], lw=0.9, zorder=4)
ax.set_xlabel(r"zero error ($10^{-3}$ deg)")
ax.set_ylabel("count")
ax.set_title("(a) %d realisations" % s["n"], fontsize=7.8, pad=4)
ax.set_ylim(0, top * 1.06)
V.tidy(ax)
ax.text(0.97, 0.95,
        "median %.4f$^\\circ$\nP95 %.4f$^\\circ$"
        % (s["err"]["median"], s["err"]["abs_p95"]),
        transform=ax.transAxes, fontsize=6.0, va="top", ha="right", color=V.INK,
        linespacing=1.35)

# ---- (b) error against the true zero --------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(d0, ae * 1e3, "o", ms=1.5, mfc=V.SERIES[1], mec="none", alpha=0.5,
         zorder=3)
edges = np.linspace(-8, 8, 9)
cen, med = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = (d0 >= a) & (d0 < b)
    if m.sum() > 5:
        cen.append(0.5 * (a + b))
        med.append(np.median(ae[m]) * 1e3)
ax2.plot(cen, med, "-o", color=V.SERIES[0], lw=1.2, ms=2.6, mec="white",
         mew=0.5, zorder=5, label="binned median")
slope = np.polyfit(np.abs(d0), ae * 1e3, 1)[0]
ax2.text(0.03, 0.96, r"$|\varepsilon| \approx %.2f\,|x_0|$" % slope,
         transform=ax2.transAxes, fontsize=6.2, va="top", color=V.INK)
ax2.text(0.03, 0.855, "worst %.1f$\\times10^{-3}$ deg\n$= %.0f\\times$ inside "
         "$0.5^\\circ$" % (ae.max() * 1e3, 0.5 / ae.max()),
         transform=ax2.transAxes, fontsize=6.0, va="top", color="#5A5A5A",
         linespacing=1.35)
ax2.set_xlabel(r"true zero $x_0$ ($^\circ$)")
ax2.set_ylabel(r"$|\varepsilon|$ ($10^{-3}$ deg)")
ax2.set_title("(b) grows with the offset", fontsize=7.8, pad=4)
ax2.set_ylim(0, ae.max() * 1e3 * 1.18)
V.tidy(ax2)

# ---- (c) empirical CDF -----------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
xs = np.sort(ae) * 1e3
ax3.plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=V.SERIES[1], lw=1.3,
         zorder=4)
ax3.axvline(LEGACY * 1e3, color="#7A7A7A", lw=0.9, ls=(0, (1, 1.3)), zorder=3)
# kept inside ylim: text is not clipped by matplotlib, so a y above the axis
# limit is drawn on the page and the tight bounding box then grows to include it
ax3.text(LEGACY * 1e3, 0.97, "single run\n%.4f$^\\circ$" % LEGACY,
         fontsize=5.8, color="#5A5A5A", va="top", ha="center",
         linespacing=1.3)
ax3.axvline(CI95 * 1e3, color=V.SERIES[0], lw=1.0, ls=(0, (5, 1.6)), zorder=3)
ax3.text(CI95 * 1e3, 0.55, "reported $\\sigma_{x_0}$\n%.4f$^\\circ$" % CI95,
         fontsize=5.8, color=V.SERIES[0], va="center", ha="right",
         linespacing=1.3)
ax3.set_xlim(0, 10.6)
ax3.set_xlabel(r"$|\varepsilon|$ ($10^{-3}$ deg)")
ax3.set_ylabel("fraction of realisations")
ax3.set_title("(c) all inside the bar", fontsize=7.8, pad=4)
ax3.set_ylim(0, 1.05)
V.tidy(ax3)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.10)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
print("median %.5f  P95 |e| %.5f  max %.5f  within CI %.1f%%  slope %.3f e-3/deg"
      % (s["err"]["median"], s["err"]["abs_p95"], s["err"]["abs_max"],
         100 * s["coverage"]["frac_err_within_own_ci95"], slope))
