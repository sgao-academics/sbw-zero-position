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
"""Figure: five quantities varying together, and what the observer does when
it can no longer see.

The published sensitivity table moves one quantity at a time.  That answers
"which one matters" but not "what happens when several are off nominal", and
the second is the only question a vehicle asks.

Two behaviours have to be kept apart.  On 106 of 600 Latin-hypercube points the
observer returns no estimate at all: it refuses.  Averaging a refusal into an
error would flatter the table, so the error is reported on the 494 admitted
points and the refusal rate is reported separately, against the quantity that
drives it.

Panels
  (a) error against sensor noise, with the acceptance threshold
  (b) refusal rate against noise: the observer stops rather than lies
  (c) the same two responses ranked against all five quantities
"""
import io
import json
import os

import numpy as np

import venue_style as V

V.apply()
import matplotlib.pyplot as plt

SRC = _os.path.join(_DATA, "joint_robustness.json")
OUT = _os.path.join(_FIGS, "fig09_joint.pdf")
TOL = 0.5

d = json.load(io.open(SRC, encoding="utf-8"))
rows = d["rows"]
n = len(rows)
err = np.array([r["err"] for r in rows], dtype=float)
fin = np.isfinite(err)
noise = np.array([r["noise"] for r in rows], dtype=float)

fig = plt.figure(figsize=(7.16, 2.32))
gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.85, 1.15], wspace=0.40,
                      left=0.072, right=0.980, top=0.87, bottom=0.185)

# ---- (a) error against sensor noise ----------------------------------------
ax = fig.add_subplot(gs[0, 0])
ax.semilogy(noise[fin], np.abs(err[fin]), "o", ms=1.6, mfc=V.SERIES[1],
            mec="none", alpha=0.55, zorder=3)
edges = np.array([5, 25, 50, 100, 200, 350, 500])
cen, med = [], []
for a, b in zip(edges[:-1], edges[1:]):
    m = fin & (noise >= a) & (noise < b)
    if m.sum() > 4:
        cen.append(np.sqrt(a * b))
        med.append(np.median(np.abs(err[m])))
ax.loglog(cen, med, "-s", color=V.SERIES[0], lw=1.3, ms=3.0, mec="white",
          mew=0.5, zorder=6, label="binned median")
ax.axhline(TOL, color=V.SERIES[2], lw=1.0, ls=(0, (5, 1.6)), zorder=4)
ax.text(5.5, TOL * 1.06, r"acceptance $0.5^\circ$", fontsize=6.1,
        color=V.SERIES[2], va="bottom")
ax.set_xlabel(r"position noise ($\mu$m)")
ax.set_ylabel(r"$|\varepsilon|$ ($^\circ$)")
ax.set_title("(a) %d of %d points" % (int(fin.sum()), n), fontsize=7.8, pad=4)
ax.set_xlim(4, 600)
ax.set_ylim(1e-3, 1.2)
V.tidy(ax, minor=False)

# ---- (b) refusal rate ------------------------------------------------------
ax2 = fig.add_subplot(gs[0, 1])
labs, rate = [], []
for a, b in zip((5, 50, 100, 200, 350), (50, 100, 200, 350, 501)):
    m = (noise >= a) & (noise < b)
    if m.sum() > 4:
        labs.append("%d-%d" % (a, b))
        rate.append(100.0 * (1 - fin[m].mean()))
x = np.arange(len(labs))
ax2.bar(x, rate, width=0.62, color="#C9C9C9", edgecolor=V.INK, linewidth=0.6,
        zorder=3)
for xi, r in zip(x, rate):
    ax2.text(xi, r + 1.2, "%.0f" % r, ha="center", fontsize=6.0, color=V.INK)
ax2.set_xticks(x)
ax2.set_xticklabels(labs, fontsize=6.2, rotation=30)
ax2.set_xlabel(r"noise ($\mu$m)")
ax2.set_ylabel("refusals (%)")
ax2.set_title("(b) it stops rather than lies", fontsize=7.8, pad=4)
ax2.set_ylim(0, 52)
V.tidy(ax2)

# ---- (c) ranked sensitivity ------------------------------------------------
ax3 = fig.add_subplot(gs[0, 2])
keys = [("noise", "noise"), ("dt", "period"), ("Ff", "$F_f$"), ("k_t", "$k_t$"),
        ("A6", "$A_6$")]
r_ref, r_err = [], []
for k, lab in keys:
    v = np.array([r[k] for r in rows], dtype=float)
    r_ref.append(np.corrcoef(v, (~fin).astype(float))[0, 1])
    r_err.append(np.corrcoef(v[fin], np.abs(err[fin]))[0, 1])
y = np.arange(len(keys))
ax3.barh(y + 0.19, r_err, height=0.34, color=V.SERIES[1], edgecolor=V.INK,
         linewidth=0.5, zorder=3, label=r"effect on $|\varepsilon|$")
ax3.barh(y - 0.19, r_ref, height=0.34, color="#C9C9C9", edgecolor=V.INK,
         linewidth=0.5, zorder=3, label="effect on refusal")
ax3.axvline(0, color=V.INK, lw=0.7, zorder=4)
ax3.set_yticks(y)
ax3.set_yticklabels([lab for _, lab in keys], fontsize=6.6)
ax3.set_xlabel("rank correlation with")
ax3.set_title("(c) what drives which", fontsize=7.8, pad=4)
ax3.set_xlim(-0.15, 0.62)
ax3.legend(loc="upper left", fontsize=5.8, borderpad=0.28)
V.tidy(ax3)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, bbox_inches="tight", pad_inches=0.10)
fig.savefig(OUT.replace(".pdf", "_preview.png"), dpi=220)
a = np.abs(err[fin])
print("wrote", OUT)
print("admitted %d/%d  median %.5f  P95 %.5f  max %.5f  within 0.1: %.1f%%"
      % (fin.sum(), n, np.median(a), np.percentile(a, 95), a.max(),
         100 * np.mean(a < TOL)))
