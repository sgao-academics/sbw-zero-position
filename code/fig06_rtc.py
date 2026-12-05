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
"""Fig. 5 -- return-to-centre law: what it does and where it stops working.

Four panels, each answering one question a reviewer would ask:
  a) does it converge, and how far does doing nothing get?
  b) what happens when the zero position it is given is wrong?
  c) how does the law behave as its confidence falls?
  d) does it respect driver intent, i.e. equation (1)?

Panel (a) plots the absolute error on a log axis.  On a linear axis the
difference between the two controlled runs (0.19 deg vs 0.07 deg) is a
fraction of a pixel while the initial error is 17 deg, so a linear panel
cannot show both -- and the figure would then be unable to support the one
claim it exists to make.
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import figlib as F
from figlib import PAL, GREY, mix, shade, ink
from rtc_control import ReturnToCentre
from verify_rtc import run, TRUE_ZERO, FF_FRICTION

FIG = _FIGS
DEG = 180.0 / np.pi
L = 0.089
MM = 1.0 / 25.4


def err_deg(x):
    return (x - TRUE_ZERO) / L * DEG


def draw(stem):
    F.style()
    fig, axs = plt.subplots(2, 2, figsize=(174 * MM, 100 * MM))
    fig.subplots_adjust(left=0.070, right=0.972, top=0.945, bottom=0.100,
                        wspace=0.235, hspace=0.42)

    C_BASE = PAL["lilac"]     # doing nothing
    C_SPR = PAL["peri"]       # spring only
    C_FF = PAL["mist"]        # spring + friction feedforward
    C_BAD = PAL["orchid"]

    # ---------------- (a) convergence, log error -------------------------
    ax = axs[0, 0]
    r0 = run(None, T=3.0)
    r1 = run(ReturnToCentre(zero=TRUE_ZERO, sigma=3e-6, cog=None), T=3.0)
    r2 = run(ReturnToCentre(zero=TRUE_ZERO, sigma=3e-6, cog=None,
                            Ff_hat=FF_FRICTION), T=3.0)
    e0 = np.abs(err_deg(r0["x"]))
    e1 = np.abs(err_deg(r1["x"]))
    e2 = np.abs(err_deg(r2["x"]))
    ax.semilogy(r0["t"], np.maximum(e0, 1e-2), "-", lw=1.1, color=C_BASE,
                label="no control")
    ax.semilogy(r1["t"], np.maximum(e1, 1e-2), "-", lw=1.1, color=C_SPR,
                label="spring only")
    ax.semilogy(r2["t"], np.maximum(e2, 1e-2), "-", lw=1.5, color=C_FF,
                label="spring + friction FF")
    ax.axhline(0.5, color=PAL["moss"], ls="--", lw=1.0)
    ax.text(2.96, 0.55, r"0.5$^{\circ}$ requirement", fontsize=6.8,
            color=shade(PAL["moss"], 0.30), ha="right", va="bottom")
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0.03, 30)
    ax.set_xlabel("time (s)", fontsize=8)
    ax.set_ylabel(r"$|$error$|$ from true zero (deg)", fontsize=8)
    ax.set_title("(a)  homing from +20 mm", fontsize=8.4, color=ink(0.10))
    ax.legend(fontsize=6.9, frameon=False, loc="upper right")
    ax.text(0.50, 0.16, "0.19$^{\\circ}$", fontsize=7.0,
            color=shade(C_SPR, 0.20), transform=ax.transAxes)
    ax.text(0.50, 0.05, "0.07$^{\\circ}$", fontsize=7.0,
            color=shade(C_FF, 0.20), transform=ax.transAxes)
    F.tidy(ax, grid="y")

    # ---------------- (b) wrong zero -------------------------------------
    ax = axs[0, 1]
    bad = TRUE_ZERO + np.deg2rad(4.5) * L
    rb = run(ReturnToCentre(zero=bad, sigma=3e-6, cog=None,
                            Ff_hat=FF_FRICTION), x0=bad + 0.006, T=3.0)
    ax.plot(rb["t"], err_deg(rb["x"]), "-", lw=1.5, color=C_BAD)
    ax.axhline(0.0, color=PAL["moss"], ls="--", lw=1.0)
    ax.axhline(4.5, color=C_BAD, ls=":", lw=1.0)
    ax.annotate("", xy=(2.55, 4.5), xytext=(2.55, 0.0),
                arrowprops=dict(arrowstyle="<->", lw=0.9, color=C_BAD))
    ax.text(2.45, 2.25, r"4.5$^{\circ}$", fontsize=7.6,
            color=shade(C_BAD, 0.18), va="center", ha="right")
    ax.text(2.96, 4.62, "believed zero", fontsize=6.9,
            color=shade(C_BAD, 0.26), ha="right", va="bottom")
    ax.text(2.96, 0.14, "true zero", fontsize=6.9, color=shade(PAL["moss"], 0.30),
            ha="right", va="bottom")
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-0.6, 9.0)
    ax.set_xlabel("time (s)", fontsize=8)
    ax.set_ylabel("error from true zero (deg)", fontsize=8)
    ax.set_title("(b)  zero position wrong by 4.5$^{\\circ}$", fontsize=8.4,
                 color=ink(0.10))
    F.tidy(ax, grid="y")

    # ---------------- (c) confidence schedule ----------------------------
    ax = axs[1, 0]
    sd = np.logspace(-3, 1.0, 300)
    g = np.array([ReturnToCentre(zero=0.0, sigma=np.deg2rad(s) * L).gain()
                  for s in sd])
    ax.axvspan(1e-3, 0.05, color=F.tint(C_FF, 0.90), lw=0, zorder=0)
    ax.axvspan(0.05, 2.0, color=F.tint(PAL["lilac"], 0.86), lw=0, zorder=0)
    ax.axvspan(2.0, 10.0, color=F.tint(C_BAD, 0.90), lw=0, zorder=0)
    ax.plot(sd, g, "-", lw=1.7, color=C_FF, zorder=3)
    for x, lab, col, yy in ((0.011, "full", shade(C_FF, 0.28), 0.55),
                            (0.32, "faded", ink(0.38), 0.55),
                            (4.4, "hold\n+ alert", shade(C_BAD, 0.22), 0.55)):
        ax.text(x, yy, lab, fontsize=7.2, color=col, ha="center", va="center")
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 10.0)
    ax.set_ylim(-0.06, 1.10)
    ax.set_xlabel(r"reported $\sigma_{x_0}$ (deg)", fontsize=8)
    ax.set_ylabel("centring authority", fontsize=8)
    ax.set_title("(c)  gain scheduling", fontsize=8.4, color=ink(0.10))
    F.tidy(ax, grid="y")

    # ---------------- (d) driver intent, as a genuine step ---------------
    ax = axs[1, 1]
    rt = ReturnToCentre(zero=TRUE_ZERO, sigma=3e-6, cog=None,
                        Ff_hat=FF_FRICTION)
    rd = run(rt, x0=TRUE_ZERO, T=3.0, delta_drv=np.deg2rad(3.0), t_step=0.5)
    tgt_mm = (TRUE_ZERO + L * np.deg2rad(3.0)) * 1e3
    ax.plot(rd["t"], rd["x"] * 1e3, "-", lw=1.5, color=C_FF)
    ax.axhline(tgt_mm, color=C_BAD, ls="--", lw=1.0)
    ax.set_xlim(0, 3.0)
    ax.set_ylim(-7.6, -1.25)
    ax.set_xlabel("time (s)", fontsize=8)
    ax.set_ylabel("rack position (mm)", fontsize=8)
    ax2 = ax.twinx()
    ax2.step([0, 0.5, 3.0], [0, 3.0, 3.0], where="post", lw=1.1, color=GREY)
    ax2.set_ylim(-0.45, 4.5)
    ax2.set_ylabel(r"$\delta_{\rm drv}$ (deg)", fontsize=8, color=ink(0.42))
    ax2.tick_params(axis="y", colors=ink(0.42), labelsize=7.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_linewidth(0.6)
    ax.set_title(r"(d)  driver intent, $x_0+L\delta_{\rm drv}$", fontsize=8.4,
                 color=ink(0.10))
    ax.text(0.55, 0.16, "rack", fontsize=7.0, color=shade(C_FF, 0.22),
            transform=ax.transAxes)
    # the label belongs to the dashed target line and must not sit on the
    # grey delta_drv step, which runs across the same part of the panel
    ax.annotate(r"target $x_0+L\delta_{\rm drv}$", xy=(0.95, tgt_mm),
                xytext=(0, 3.0), textcoords="offset points",
                fontsize=7.0, color=shade(C_BAD, 0.24), ha="left", va="bottom")
    F.tidy(ax, grid="y")

    return fig, F.save(fig, stem)


if __name__ == "__main__":
    fig, p = draw(os.path.join(FIG, "fig06_rtc"))
    print("saved", p)
