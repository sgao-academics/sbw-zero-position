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
"""Figure: which of the three quantities the fit returns is actually identified.

The observer returns a zero position, a detent period and a detent amplitude.
The first two are properties of the rack.  The third is not: swept over the
calibration speed it moves between 56 % and 120 % of the plant value in a
deterministic, repeatable way (seed-to-seed sd < 0.25 N), so it is a property of
the operating point and of the model's misspecification, not of the hardware.

That matters downstream: the return-to-centre law applies the detent
feed-forward at the fraction the observer reports, so the fraction is only
meaningful at the speed it was measured at.

Panels
  (a) fitted first harmonic against scan speed, with the plant value and the
      fraction the paper uses
  (b) zero error over the same sweep: the quantity that is identified does not
      inherit the instability
  (c) the same amplitude against observer bandwidth, which only fails below
      150 rad/s and takes the period with it
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "detent_recovery.json")
OUT = _os.path.join(_FIGS, "fig08_identify.pdf")

d = json.load(io.open(SRC, encoding="utf-8"))
A6 = d["A6_true"]
by_v = d["by_speed"]
by_om = d["by_bandwidth"]
USED = 0.62

fig = plt.figure(figsize=(7.16, 2.30))
gs = fig.add_gridspec(1, 3, wspace=0.40, left=0.070, right=0.982,
                      top=0.87, bottom=0.185)

# ---- (a) amplitude against speed -------------------------------------------
ax = fig.add_subplot(gs[0, 0])
v = np.array([r["key"] for r in by_v]) * 1e3
a1 = np.array([r["A1_mean"] for r in by_v])
sd = np.array([r["A1_sd"] for r in by_v])
ax.axhspan(0.5 * A6, 1.25 * A6, color="#EFEFEF", zorder=1)
ax.axhline(A6, color=V.SERIES[3], lw=1.1, ls=(0, (5, 1.6)), zorder=3)
ax.text(6.0, A6 + 0.9, "plant %.0f N" % A6, fontsize=6.1,
        color=V.SERIES[3], va="bottom")
ax.errorbar(v, a1, yerr=sd, fmt="-o", color=V.SERIES[1], lw=1.3, ms=3.0,
            capsize=2.0, elinewidth=0.7, mec="white", mew=0.5, zorder=5)
# The level the closed loop applies.  It is the whole-stream fit of Table 4
# (15.5 N, 62 per cent), not the per-speed point of this scan (16.3 N, 65 per
# cent): the two differ only in the retained sample set, and the label says
# which one is drawn so the 5 per cent gap between line and curve reads as what
# it is rather than as an error.
ax.axhline(USED * A6, color=V.SERIES[0], lw=1.0, ls=(0, (1, 1.3)), zorder=4)
ax.text(56, USED * A6 - 2.4, "applied: %.0f%% " % (100 * USED)
        + r"($%.1f$ N)" % (USED * A6), fontsize=6.0, color=V.SERIES[0],
        ha="right", va="top")
ax.axvline(20.0, color="#8A8A8A", lw=0.8, ls=(0, (2, 1.5)), zorder=2)
ax.text(20.0, 3.0, " calibration", fontsize=5.9, color="#5A5A5A", rotation=90,
        va="bottom")
ax.set_xlabel(r"scan speed (mm s$^{-1}$)")
ax.set_ylabel("fitted 1st harmonic (N)")
ax.set_title("(a) amplitude is not a rack constant", fontsize=7.8, pad=4)
ax.set_ylim(0, 34)
ax.set_xlim(0, 60)
ax.set_xticks([4, 10, 20, 40, 55])
V.tidy(ax)
ax.text(0.97, 0.06, "sd $<0.25$ N over 6 seeds", transform=ax.transAxes,
        fontsize=6.0, ha="right", color="#5A5A5A")

# ---- (b) zero error over the same sweep ------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
zer = np.array([r["err_abs_mean"] for r in by_v])
ax2.semilogy(v, zer, "-o", color=V.SERIES[1], lw=1.3, ms=3.0, mec="white",
             mew=0.5, zorder=5)
# The 0.5 deg acceptance line used to be drawn here, outside the y range, so
# only its label was rendered and it floated above the panel title. Neither the
# caption nor the text mentions it -- the error stays at 0.001-0.057 deg, two
# orders below that line -- so the line is gone rather than the data squeezed.
ax2.axhline(1e-3, color="#8A8A8A", lw=0.7, ls=(0, (1, 1.3)), zorder=3)
ax2.text(56, 1.15e-3, r"$10^{-3}$", fontsize=5.9, color="#5A5A5A", ha="right",
         va="bottom")
ax2.set_xlabel(r"scan speed (mm s$^{-1}$)")
ax2.set_ylabel(r"mean $|\varepsilon|$ ($^\circ$)")
ax2.set_title("(b) the zero survives it", fontsize=7.8, pad=4)
ax2.set_ylim(5e-4, 2e-1)
ax2.set_xlim(0, 60)
ax2.set_xticks([4, 10, 20, 40, 55])
V.tidy(ax2, minor=False)
ax2.text(0.03, 0.97, "spread %.0f$\\times$, worst $%.3f^\\circ$"
         % (zer.max() / zer.min(), zer.max()), transform=ax2.transAxes,
         fontsize=6.0, ha="left", va="top", color="#5A5A5A")

# ---- (c) amplitude against bandwidth ---------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
om = np.array([r["key"] for r in by_om])
a1b = np.array([r["A1_mean"] for r in by_om])
lam = np.array([r["lam_mean"] for r in by_om])
ax3.plot(om, a1b, "-s", color=V.SERIES[1], lw=1.3, ms=3.0, mec="white",
         mew=0.5, zorder=5)
# A horizontal 62 per cent line used to sit here and cut the curve at 16.4 N
# while claiming 15.5, which reads as arithmetic that does not close.  What the
# panel has to say is which bandwidth is used, so it says that instead.
ax3.axvline(250.0, color=V.SERIES[0], lw=0.9, ls=(0, (2, 1.5)), zorder=3)
ax3.text(258.0, 7.4, "used", fontsize=6.0, color=V.SERIES[0], ha="left",
         va="bottom")
ax3.set_xlabel(r"observer bandwidth (rad s$^{-1}$)")
ax3.set_ylabel("fitted 1st harmonic (N)", color=V.SERIES[1])
ax3.tick_params(axis="y", colors=V.SERIES[1])
ax3.set_title("(c) flat above 150 rad s$^{-1}$", fontsize=7.8, pad=4)
ax3.set_ylim(6, 20)
V.tidy(ax3)
bad = om[np.abs(lam - d["lam_mm"]) > 1e-3]
for x in om:
    i = int(np.argmin(np.abs(om - x)))
    if abs(lam[i] - d["lam_mm"]) > 1e-3:
        ax3.plot([x], [a1b[i]], marker="x", ms=5.2, color=V.SERIES[2],
                 mew=1.1, zorder=6)
ax3.text(0.04, 0.95, r"$\lambda$ = %.4f mm" % d["lam_mm"],
         transform=ax3.transAxes, fontsize=6.0, va="top", color=V.INK)
ax3.text(0.04, 0.16, "period lost below\n150 rad s$^{-1}$",
         transform=ax3.transAxes, fontsize=5.9, va="bottom", color=V.SERIES[2],
         linespacing=1.3)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
print("A1 range %.2f .. %.2f N  (%.0f%% .. %.0f%% of %.0f)"
      % (a1.min(), a1.max(), 100 * a1.min() / A6, 100 * a1.max() / A6, A6))
print("zero error range %.5f .. %.5f deg" % (zer.min(), zer.max()))
print("bandwidth: lambda %s" % np.round(lam, 4).tolist())
