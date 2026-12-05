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
"""Figure: does the estimate follow a zero that moves between services?

The instrument is calibrated once and used for months, so the question is not
the accuracy of one estimate but the lag behind a creeping zero.  A session is
eight sweeps of 9 s, one estimate per sweep.

Two results, and they are different results:

  * continuous drift produces a lag of exactly half a sweep -- measured 0.0077
    deg at 0.1 deg/min against 0.0075 predicted -- so the estimate reports the
    zero as it was at the start of the sweep.  Timestamping the estimate at the
    sweep start removes the lag; nothing else has to change.
  * a step is absorbed within the sweep that follows it, because a step is an
    offset in the intercept and a drift is a change in it.

Panels
  (a) estimate against time for three drift rates, with the true zero
  (b) lag against rate: the slope is the half-sweep law
  (c) 0.5 deg step after the fourth sweep
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "drift_tracking.json")
OUT = _os.path.join(_FIGS, "fig13_drift.pdf")

d = json.load(io.open(SRC, encoding="utf-8"))
drift = [s for s in d["drift"]]
T_SWEEP = drift[0]["sweep_dt_s"]

fig = plt.figure(figsize=(7.16, 2.36))
gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 0.95, 1.0], wspace=0.38,
                      left=0.070, right=0.982, top=0.87, bottom=0.185)

# ---- (a) estimate against time --------------------------------------------
ax = fig.add_subplot(gs[0, 0])
COLS = {0.0: "#8A8A8A", 0.02: V.SERIES[3], 0.05: V.SERIES[0],
        0.10: V.SERIES[1]}
for s in drift:
    col = COLS[s["rate_deg_min"]]
    t = np.array(s["trace"]["t"])
    zt = np.array(s["trace"]["z_true"])
    ze = np.array(s["trace"]["z_est_mean"])
    lab = "%.2f $^\\circ$/min" % s["rate_deg_min"]
    ax.plot(t, zt * 1e3, "-", color=col, lw=0.9, alpha=0.55, zorder=3)
    ax.plot(t, ze * 1e3, "o", color=col, ms=3.0, mec="white", mew=0.45,
            zorder=5, label=lab)
ax.set_xlabel("time in session (s)")
ax.set_ylabel(r"zero ($10^{-3}$ deg)")
ax.set_title("(a) markers estimate, lines truth", fontsize=7.8, pad=4)
ax.legend(loc="upper left", fontsize=6.0, borderpad=0.3, handletextpad=0.5,
          labelspacing=0.62)
V.tidy(ax)

# ---- (b) lag law -----------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
rr = np.array([s["rate_deg_min"] for s in drift])
ll = np.array([s["err_abs_mean"] for s in drift])
ax2.plot(rr, ll, "-o", color=V.SERIES[1], lw=1.35, ms=3.4, mec="white",
         mew=0.5, zorder=5, label="measured")
rg = np.linspace(0, rr.max() * 1.05, 50)
ax2.plot(rg, rg * T_SWEEP / 2.0 / 60.0, "--", color=V.SERIES[0], lw=1.1,
         zorder=4, label=r"$\rho\,T_{\rm sweep}/2$")
ax2.set_xlabel(r"drift rate ($^\circ$ min$^{-1}$)")
ax2.set_ylabel(r"lag ($^\circ$)")
ax2.set_title("(b) half a sweep", fontsize=7.8, pad=4)
ax2.legend(loc="upper left", fontsize=6.1, borderpad=0.3)
V.tidy(ax2)

# ---- (c) step --------------------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
st = d["step"]
ks = np.array([x["k"] for x in st])
er = np.array([x["err_mean"] for x in st])
ax3.axvline(d["step_after_k"] - 0.5, color="#8A8A8A", lw=0.8,
            ls=(0, (2, 1.5)), zorder=2)
ax3.annotate("step", xy=(d["step_after_k"] - 0.5, 0.106), xycoords="data",
             xytext=(-3.0, 0), textcoords="offset points", fontsize=6.0,
             color="#5A5A5A", rotation=90, va="bottom", ha="center")
ax3.plot(ks, er, "-o", color=V.SERIES[1], lw=1.35, ms=3.4, mec="white",
         mew=0.5, zorder=5)
ax3.axhline(0, color=V.INK, lw=0.7, zorder=3)
ax3.set_xlabel("sweep")
ax3.set_ylabel(r"error ($^\circ$)")
ax3.set_title("(c) $0.5^\\circ$ step absorbed", fontsize=7.8, pad=4)
ax3.set_ylim(-0.02, 0.02)
V.tidy(ax3)
ax3.text(0.05, 0.06, "worst $%.1f\\times10^{-3}$ deg" % (np.abs(er).max() * 1e3),
         transform=ax3.transAxes, fontsize=6.0, color="#5A5A5A")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.10)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
print("wrote", OUT)
for s in drift:
    pred = s["rate_deg_min"] * T_SWEEP / 2 / 60
    print("  rate %.2f  measured %.5f  predicted %.5f"
          % (s["rate_deg_min"], s["err_abs_mean"], pred))
print("step: worst |err| after step = %.5f deg"
      % np.abs(er).max())
