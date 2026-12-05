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
"""Figure: the detent feedforward, at what fraction, and up to what speed."""
import sys
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import venue_style as V

V.apply()
DATA = _os.path.join(_DATA, "ff_gain.json")
FIGS = _FIGS
PREV = _FIGS

with open(DATA, encoding="utf-8") as f:
    D = json.load(f)
rows = D["rows"]
SPEEDS = sorted({r["v_mm_s"] for r in rows})
STRAT = [("off", "no feedforward", V.SERIES[2], (0, (1.0, 1.3))),
         ("half", r"identified $\times$ 0.62", V.SERIES[0], (0, (4.0, 1.5))),
         ("est", r"identified $\times$ 1", V.SERIES[1], "-"),
         ("true", r"true amplitude", V.SERIES[3], (0, (6.0, 1.4, 1.2, 1.4)))]

fig = plt.figure(figsize=(7.05, 2.24))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30,
                      left=0.072, right=0.982, top=0.86, bottom=0.185)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])


def get(v, s):
    return [r for r in rows if r["v_mm_s"] == v and r["strategy"] == s][0]


# ---- (a) residual at the detent frequency, per speed ----------------------
for s, lab, col, ls in STRAT:
    ax1.plot(SPEEDS, [get(v, s)["amp_deg"] for v in SPEEDS], color=col, ls=ls,
             marker="o", ms=3.0, mec="white", mew=0.4, lw=1.2, label=lab,
             zorder=4 if s == "est" else 3)
ax1.set_yscale("log")
ax1.set_xlabel(r"scan speed (mm s$^{-1}$)")
ax1.set_ylabel("error at the detent\nfrequency (deg)")
ax1.set_ylim(6e-6, 0.62)
ax1.set_xlim(0, 62)
ax1.axvspan(42, 62, color="#F2F2F2", zorder=0)
ax1.text(52, 0.30, "no gain", fontsize=5.8, ha="center", color="#5A5A5A")
ax1.legend(loc="upper left", handlelength=2.5, fontsize=5.9, labelspacing=0.2,
           borderpad=0.3, bbox_to_anchor=(0.005, 0.995))
V.tidy(ax1)

# ---- (b) the same as a reduction against no feedforward -------------------
w = 0.20
xs = np.arange(len(SPEEDS))
for j, (s, lab, col, _ls) in enumerate(STRAT[1:]):
    vals = []
    for v in SPEEDS:
        off = get(v, "off")["amp_deg"]
        vals.append(100.0 * (1 - get(v, s)["amp_deg"] / off))
    ax2.bar(xs + (j - 1) * w, vals, width=w * 0.92, color=col, edgecolor=V.INK,
            linewidth=0.5, label=lab, zorder=3)
ax2.axhline(0, color=V.INK, lw=0.7)
ax2.set_xticks(xs)
ax2.set_xticklabels(["%.0f" % v for v in SPEEDS])
ax2.set_xlabel(r"scan speed (mm s$^{-1}$)")
ax2.set_ylabel("reduction against\nno feedforward (%)")
ax2.set_ylim(-14, 132)
ax2.set_yticks([0, 25, 50, 75, 100])
ax2.legend(loc="upper right", fontsize=5.8, handletextpad=0.4, borderpad=0.3,
           labelspacing=0.18, ncol=1)
ax2.text(0.02, 0.955, "the band stops resolving the detent\n"
         r"above 40 mm s$^{-1}$, not the feedforward",
         transform=ax2.transAxes, fontsize=5.6, va="top", color="#4A4A4A",
         linespacing=1.3)
V.tidy(ax2)

V.panel_letter(ax1, "a", x=-0.145, y=1.02)
V.panel_letter(ax2, "b", x=-0.155, y=1.02)

for d in (FIGS, PREV):
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "fig15_ff_gain.pdf"))
    fig.savefig(os.path.join(d, "fig15_ff_gain_preview.png"))
print("wrote fig15_ff_gain.pdf")
for v in SPEEDS:
    print("  v=%3.0f  off %.5f  half %.5f  est %.5f  true %.5f deg"
          % (v, get(v, "off")["amp_deg"], get(v, "half")["amp_deg"],
             get(v, "est")["amp_deg"], get(v, "true")["amp_deg"]))
