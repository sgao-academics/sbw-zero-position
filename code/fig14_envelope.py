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
"""Figure: the closed-loop envelope of the return-to-centre law."""
import sys
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import venue_style as V

V.apply()
DATA = _os.path.join(_DATA, "ctrl_envelope.json")
FIGS = _FIGS
PREV = _FIGS
REQ = 0.5

with open(DATA, encoding="utf-8") as f:
    D = json.load(f)
rows = D["rows"]
A = [r for r in rows if r["tag"] == "A"]
B = [r for r in rows if r["tag"] == "B"]
C = [r for r in rows if r["tag"] == "C"]

fig = plt.figure(figsize=(7.05, 2.30))
gs = fig.add_gridspec(1, 3, width_ratios=[1.06, 1.10, 0.90], wspace=0.40,
                      left=0.068, right=0.985, top=0.86, bottom=0.185)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])

# ---- (a) residual against offset and friction ------------------------------
MARK = {45.0: "o", 65.0: "s", 90.0: "^"}
for kt in (45.0, 65.0, 90.0):
    sel = [r for r in A if r["k_t"] == kt]
    ax1.scatter([r["offset_deg"] for r in sel], [r["Ff"] for r in sel],
                s=13, marker=MARK[kt], facecolor="none",
                edgecolor=V.SERIES[0], linewidth=0.65, alpha=0.75,
                zorder=3)
ax1.set_xlabel("initial offset from straight ahead (deg)")
ax1.set_ylabel(r"rack friction $F_f$ (N)")
ax1.set_xlim(-12.6, 12.6)
ax1.set_ylim(0, 545)
ax1.set_yticks([100, 200, 300, 400])
ax1.axvline(0.0, color="#B0B0B0", lw=0.7, zorder=1)
ax1.text(0.035, 0.965,
         "all 150 inside $0.5^\\circ$\n"
         "median $|\\varepsilon|$ 0.0051$^\\circ$",
         transform=ax1.transAxes, fontsize=5.9, va="top", color="#4A4A4A",
         linespacing=1.35)
h = [Line2D([], [], marker=MARK[k], ls="none", ms=3.6, mfc="none",
            mec=V.SERIES[0], mew=0.65, label=r"$k_t$ = %.0f" % k)
     for k in (45.0, 65.0, 90.0)]
ax1.legend(handles=h, loc="lower center", ncol=3, handletextpad=0.25,
           columnspacing=0.9, borderpad=0.25, fontsize=5.8)
V.tidy(ax1)

# ---- (b) ripple against sensor noise, per remedy --------------------------
CFG = [(0.0, 0.08, "no filter", (0, (1.0, 1.3))),
       (0.010, 0.08, r"$\tau_v$ = 10 ms", (0, (4.0, 1.5))),
       (0.010, 0.50, r"$\tau_v$ = 10 ms, $w_f$ = 0.5", "-"),
       (0.020, 0.50, r"$\tau_v$ = 20 ms, $w_f$ = 0.5", (0, (6.0, 1.4, 1.2, 1.4)))]
CO = [V.SERIES[2], V.SERIES[1], V.SERIES[3], V.SERIES[4]]
for (tau, eps, lab, ls), col in zip(CFG, CO):
    for dtms, alpha in ((0.2, 1.0), (1.0, 0.45)):
        sel = [r for r in B if r["dt_ms"] == dtms and r["Ff"] == 150.0
               and abs(r["tau_v_s"] - tau) < 1e-9
               and abs(r["ff_eps_mm"] - eps) < 1e-9]
        sel.sort(key=lambda r: r["noise_um"])
        if not sel:
            continue
        ax2.plot([r["noise_um"] for r in sel], [r["tail_p2p_deg"] for r in sel],
                 color=col, ls=ls, lw=1.05, marker="o" if dtms == 0.2 else "s",
                 ms=2.4, mec="white", mew=0.35, alpha=alpha,
                 label=lab if dtms == 0.2 else None, zorder=3)
ax2.axhline(0.05, color="#8A8A8A", lw=0.8, ls=(0, (3, 1.6)), zorder=2)
ax2.text(0.97, 0.056, "quiet at 0.05$^\\circ$", fontsize=5.8, color="#5A5A5A",
         transform=ax2.get_yaxis_transform(), ha="right", va="bottom",
         bbox=dict(boxstyle="square,pad=0.14", facecolor="white",
                   edgecolor="none", alpha=0.9))
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlabel(r"position noise ($\mu$m)")
ax2.set_ylabel("steady ripple, peak to peak (deg)")
ax2.set_xlim(38, 700)
ax2.set_ylim(1.2e-3, 2.4)
ax2.text(0.03, 0.055, "solid: 0.2 ms\nfaint: 1.0 ms", transform=ax2.transAxes,
         fontsize=5.6, va="bottom", color="#4A4A4A", linespacing=1.3,
         bbox=dict(boxstyle="square,pad=0.14", facecolor="white",
                   edgecolor="none", alpha=0.9))
ax2.legend(loc="lower right", handlelength=2.4, fontsize=5.6,
           labelspacing=0.18, borderpad=0.28)
V.tidy(ax2)

# ---- (c) the law against the platform's own PI loop -----------------------
ax3.scatter([r["t_req_s"] for r in A], [r["overshoot_deg"] for r in A],
            s=11, facecolor=V.SERIES[1], alpha=0.35, edgecolor="none",
            zorder=3, label="this law")
ax3.scatter([r["t_req_s"] for r in C], [r["overshoot_deg"] for r in C],
            s=30, marker="D", facecolor=V.SERIES[2], edgecolor="white",
            linewidth=0.5, zorder=5, label="platform PI")
ax3.set_xlabel(r"time to enter $0.5^\circ$ (s)")
ax3.set_ylabel("overshoot past target (deg)")
ax3.set_xlim(0, 0.30)
ax3.set_ylim(-0.16, 1.75)
ax3.text(0.96, 0.06, "PI saturates\nthe current on\n100 % of runs",
         transform=ax3.transAxes, fontsize=5.8, ha="right", va="bottom",
         color=V.SERIES[2], linespacing=1.3)
# the upper-right corner belongs to the PI diamonds; the empty corner is the
# upper left, where there is no data above 0.6 deg
ax3.legend(loc="upper left", handletextpad=0.3, borderpad=0.3, fontsize=6.0,
           bbox_to_anchor=(0.005, 0.995))
V.tidy(ax3)

for ax, s in zip((ax1, ax2, ax3), "abc"):
    V.panel_letter(ax, s)

for d in (FIGS, PREV):
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "fig14_envelope.pdf"))
    fig.savefig(os.path.join(d, "fig14_envelope_preview.png"))
print("wrote fig14_envelope.pdf")
print("A: %d rows, t_req %.3f-%.3f s, overshoot %+.3f..%+.3f deg"
      % (len(A), min(r["t_req_s"] for r in A), max(r["t_req_s"] for r in A),
         min(r["overshoot_deg"] for r in A), max(r["overshoot_deg"] for r in A)))
print("C: PI overshoot %.2f-%.2f deg, t %.2f-%.2f s"
      % (min(r["overshoot_deg"] for r in C), max(r["overshoot_deg"] for r in C),
         min(r["t_req_s"] for r in C), max(r["t_req_s"] for r in C)))
