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
"""Figure: what a calibration survives when the bus is not clean.

A service tool runs on a vehicle, not on a bench with a quiet CAN bus.  Two
faults are injected, because they break the estimator in different ways:

  dropout  the estimator's sample stream becomes irregular but every sample it
           gets is honest
  jitter   a sample is delivered twice for the same instant, so that instant
           carries double weight in the fit

The dropout sweep is taken past the point of failure on purpose.  At 70 % loss
the observer stops producing an estimate at all: the velocity estimate never
settles inside its own gate, so nothing is admitted.  That is the designed
behaviour -- a refusal, not a confident wrong answer -- and a curve that stopped
at 50 % would have hidden it.

Panels
  (a) error against dropout rate, with the retained sample count
  (b) error against duplicate-sample jitter: the estimator barely notices,
      which is the point of regressing on raw samples rather than averaging
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "dropout.json")
OUT = _os.path.join(_FIGS, "fig12_dropout.pdf")

d = json.load(io.open(SRC, encoding="utf-8"))
bd = d["by_drop"]
bj = d["by_jitter"]

fig = plt.figure(figsize=(7.16, 2.34))
gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.52,
                      left=0.075, right=0.930, top=0.87, bottom=0.185)

# ---- (a) dropout -----------------------------------------------------------
ax = fig.add_subplot(gs[0, 0])
r = np.array([x["rate"] for x in bd]) * 100
m = np.array([x["err_abs_mean"] for x in bd])
mx = np.array([x["err_abs_max"] for x in bd])
nk = np.array([x["n_kept_mean"] for x in bd])
ok = np.array([x["ok_rate"] for x in bd])
good = ok > 0.5
ax.semilogy(r[good], m[good], "-o", color=V.SERIES[1], lw=1.35, ms=3.4,
            mec="white", mew=0.5, zorder=5, label=r"mean $|\varepsilon|$")
ax.semilogy(r[good], mx[good], "--^", color=V.SERIES[1], lw=0.9, ms=2.8,
            mec="white", mew=0.4, alpha=0.75, zorder=4, label="worst case")
ax.plot([r[~good][0]], [m[good][-1]], marker="x", ms=6.5, mew=1.3,
        color=V.SERIES[2], zorder=6)
ax.text(r[~good][0] - 5.0, m[good][-1], "refuses,\nno estimate", fontsize=6.0,
        color=V.SERIES[2], ha="right", va="center", linespacing=1.3)
ax.set_xlabel("dropped samples (%)")
ax.set_ylabel(r"$|\varepsilon|$ ($^\circ$)")
ax.set_title("(a) dropout", fontsize=7.8, pad=4)
ax.set_ylim(1.5e-3, 4e-2)
ax.legend(loc="upper left", fontsize=6.0, borderpad=0.3)
V.tidy(ax, minor=False)

axb = ax.twinx()
axb.plot(r[good], nk[good] / 1e3, ":", color="#8A8A8A", lw=1.0, zorder=3)
axb.set_ylabel(r"retained samples ($10^3$)", color="#6A6A6A", fontsize=7.4)
axb.tick_params(axis="y", colors="#6A6A6A", labelsize=6.6)
axb.set_ylim(0, 20)
axb.grid(False)

# ---- (b) jitter ------------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
rj = np.array([x["rate"] for x in bj]) * 100
mj = np.array([x["err_abs_mean"] for x in bj])
mjx = np.array([x["err_abs_max"] for x in bj])
ax2.plot(rj, mj, "-o", color=V.SERIES[3], lw=1.35, ms=3.4, mec="white",
         mew=0.5, zorder=5, label=r"mean $|\varepsilon|$")
ax2.plot(rj, mjx, "--^", color=V.SERIES[3], lw=0.9, ms=2.8, mec="white",
         mew=0.4, alpha=0.75, zorder=4, label="worst case")
ax2.axhspan(mj.min(), mj.max(), color="#E8EFE8", zorder=1)
ax2.set_xlabel("duplicated samples (%)")
ax2.set_ylabel(r"$|\varepsilon|$ ($^\circ$)")
ax2.set_title("(b) jitter", fontsize=7.8, pad=4)
ax2.set_ylim(0, 0.012)
ax2.legend(loc="upper left", fontsize=6.0, borderpad=0.3)
V.tidy(ax2)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.10)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
print("dropout 0->50%%: %.4f -> %.4f deg ; 70%% ok-rate %.0f%%"
      % (m[good][0], m[good][-1], 100 * ok[~good][0]))
print("jitter range %.4f .. %.4f deg" % (mj.min(), mj.max()))
