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
"""Figure: where the feedforward stops helping, and what was hiding it."""
import sys
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import venue_style as V

V.apply()
DATA = _os.path.join(_DATA, "ff_band.json")
FIGS = _FIGS
PREV = _FIGS

with open(DATA, encoding="utf-8") as f:
    D = json.load(f)
G = D["gain"]
A = D["a"]
B = D["b"]
C = D["c"]
SPEEDS = sorted(G, key=float)
V_ALL = [float(k) for k in SPEEDS]

fig = plt.figure(figsize=(7.05, 2.30))
gs = fig.add_gridspec(1, 3, width_ratios=[1.20, 1.0, 1.0], wspace=0.44,
                      left=0.098, right=0.984, top=0.855, bottom=0.195)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])

# ---- (a) the same plant, two estimators ----------------------------------
gpll = [G[k]["pll"] for k in SPEEDS]
gband = [G[k]["band"] for k in SPEEDS]
ax1.plot(V_ALL, gband, color=V.SERIES[2], ls=(0, (4.0, 1.5)), marker="s",
         ms=2.8, mec="white", mew=0.4, lw=1.15, label="band estimator")
ax1.plot(V_ALL, gpll, color=V.SERIES[0], ls="-", marker="o", ms=3.0,
         mec="white", mew=0.4, lw=1.30,
         label=r"lock-in at $2\pi x/\lambda$")
ax1.axhline(1.0, color="#B8B8B8", lw=0.7, zorder=1)
ax1.set_yscale("log")
ax1.set_xlabel(r"scan speed (mm s$^{-1}$)")
ax1.set_ylabel("reduction vs no\nfeedforward ($\\times$)", linespacing=2.1)
ax1.set_xlim(0, 62)
ax1.set_ylim(0.62, 1.4e4)
ax1.set_yticks([1, 10, 100, 1000])
ax1.set_yticklabels(["1", "10", "100", "1000"])
ax1.axvspan(43, 62, color="#F2F2F2", zorder=0)
ax1.legend(loc="lower left", handlelength=2.6, fontsize=5.7, labelspacing=0.20,
           borderpad=0.30, bbox_to_anchor=(0.005, 0.005))
ax1.annotate("", xy=(55, 3.2), xytext=(55, 1.0),
             arrowprops=dict(arrowstyle="-", color=V.SERIES[0], lw=0.7,
                             shrinkA=0, shrinkB=0))
# keep the words inside the shaded band; 45 straddled its left edge at 43
ax1.text(47.0, 1.75, "blind\nhere", fontsize=5.6, color="#5A5A5A",
         ha="center", va="center", linespacing=1.25)
V.tidy(ax1)

# ---- (b) with the plant's detent switched off ----------------------------
VB = sorted({r["v_mm_s"] for r in B})
on = [next(r for r in B if r["v_mm_s"] == v and r["detent"])["band_deg"]
      for v in VB]
off = [next(r for r in B if r["v_mm_s"] == v and not r["detent"])["band_deg"]
       for v in VB]
x = np.arange(len(VB))
w = 0.36
ax2.bar(x - w / 2, on, width=w * 0.94, color=V.SERIES[1], edgecolor=V.INK,
        linewidth=0.45, label="detent on", zorder=3)
ax2.bar(x + w / 2, off, width=w * 0.94, color="#D8D8D8", edgecolor=V.INK,
        linewidth=0.45, hatch="///", label="detent off", zorder=3)
ax2.set_yscale("log")
ax2.set_xticks(x)
ax2.set_xticklabels(["%.0f" % v for v in VB])
ax2.set_xlabel(r"scan speed (mm s$^{-1}$)")
ax2.set_ylabel("error in the band\n(deg)")
ax2.set_ylim(1.4e-5, 0.30)
ax2.set_yticks([1e-5, 1e-4, 1e-3, 1e-2])
ax2.legend(loc="upper left", fontsize=5.5, handlelength=1.5,
           handletextpad=0.45, borderpad=0.26, labelspacing=0.16,
           bbox_to_anchor=(0.005, 0.995))
ax2.annotate("at 55 the loop's own line\nis all that is left",
             xy=(3.20, 0.0235), xytext=(0.985, 0.975),
             textcoords="axes fraction", fontsize=5.4, color="#3A3A3A",
             ha="right", va="top", linespacing=1.3,
             arrowprops=dict(arrowstyle="-|>", lw=0.55, color="#6A6A6A",
                             shrinkA=3, shrinkB=2,
                             mutation_scale=5.5))
V.tidy(ax2)

# ---- (c) what sets that band ---------------------------------------------
fm = [r["f_max"] for r in C]
pk = [r["peak_hz"] for r in C]
ax3.plot(fm, pk, color=V.SERIES[0], marker="o", ms=3.0, mec="white", mew=0.4,
         lw=1.25, label="measured")
ax3.set_xscale("log")
ax3.set_xlabel(r"spring plateau $F_{\mathrm{p}}$ (N)")
ax3.set_ylabel("frequency of the band\npeak (Hz)")
ax3.set_xlim(430, 6700)
ax3.set_ylim(0, 195)
ax3.set_yticks([0, 50, 100, 150])
ax3.legend(loc="upper left", fontsize=5.6, handlelength=2.0, borderpad=0.26,
           labelspacing=0.18)
ax3.text(0.97, 0.06, "detent off\nthe loop's own line", transform=ax3.transAxes,
         fontsize=5.4, color="#5A5A5A", ha="right", va="bottom",
         linespacing=1.25)
V.tidy(ax3)

V.panel_letter(ax1, "a", x=-0.135, y=1.02)
V.panel_letter(ax2, "b", x=-0.185, y=1.02)
V.panel_letter(ax3, "c", x=-0.215, y=1.02)

for d in (FIGS, PREV):
    os.makedirs(d, exist_ok=True)
    # this panel's two-line y label is the widest in the paper; savefig.bbox is
    # "tight" with 0.02 in of padding, which leaves the label flush to the trim
    fig.savefig(os.path.join(d, "fig16_ff_band.pdf"), pad_inches=0.05)
    fig.savefig(os.path.join(d, "fig16_ff_band_preview.png"), pad_inches=0.05)
print("wrote fig16_ff_band.pdf")
for k in SPEEDS:
    print("  v=%3s  band %8.1f x   phase %8.1f x" % (k, G[k]["band"], G[k]["pll"]))
