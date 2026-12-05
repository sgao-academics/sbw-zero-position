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
"""Figure: the system, the forces on the rack, and where the unknown sits.

(a) the two subsystems and the signals between them.  The point the panel has
    to make is not the topology -- that is in every paper on this subject --
    but that the rack position x is measured while the zero it is measured
    against is not.  That is the paper's problem in one picture.
(b) the force balance the law is written on, and the loop that uses it.

Nothing here is a photograph and nothing is drawn to scale: it is a schematic.
"""
import sys
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (Circle, Rectangle, Ellipse, Polygon,
                                FancyBboxPatch, FancyArrowPatch)

import venue_style as V

V.apply()
FIGS = _FIGS
PREV = _FIGS

INK = V.INK
LIGHT = "#DCDCDC"
BLUE = V.BLOCK["blue"]
GREEN = V.BLOCK["green"]
YELLOW = V.BLOCK["yellow"]
PINK = V.BLOCK["pink"]
ORANGE = V.SERIES[0]
BLUE_S = V.SERIES[1]
TEAL = "#1F6B4A"

FS = 6.2
FSM = 5.8
FSS = 5.3

fig = plt.figure(figsize=(7.05, 3.05))
gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.075,
                      left=0.008, right=0.992, top=0.988, bottom=0.012)

W, H = 34.0, 29.6


def axes(ax):
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")


def frame(ax, x, y, w, h, kind, title, tsize=FSM, ls=(0, (4, 2)), tc=None):
    face, edge = kind
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.0,rounding_size=0.8",
                       linewidth=0.8, edgecolor=edge, facecolor=face,
                       linestyle=ls, zorder=1)
    ax.add_patch(p)
    if title:
        ax.text(x + 0.5, y + h - 0.42, title, fontsize=tsize,
                color=tc or edge, fontweight="bold", ha="left", va="top",
                zorder=3)
    return p


def box(ax, x, y, w, h, text, fs=FS, fc="white", ec="#5A5A5A", lw=0.7,
        ls="-", tc=INK, z=5):
    p = FancyBboxPatch((x, y), w, h,
                       boxstyle="round,pad=0.0,rounding_size=0.5",
                       linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z,
                       linestyle=ls)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center",
            color=tc, zorder=z + 1, linespacing=1.25)
    return p


def arr(ax, p0, p1, color=INK, lw=0.75, style="-|>", ls="-", rad=0.0,
        ms=6.0, z=6):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                        linewidth=lw, color=color, linestyle=ls,
                        connectionstyle="arc3,rad=%s" % rad,
                        shrinkA=1.0, shrinkB=1.0, zorder=z)
    ax.add_patch(a)
    return a


def wheel(ax, cx, cy, r, lw=0.85):
    ax.add_patch(Circle((cx, cy), r, fill=False, lw=lw, ec=INK, zorder=6))
    ax.add_patch(Circle((cx, cy), r * 0.31, fill=False, lw=lw * 0.8, ec=INK,
                        zorder=6))
    ax.add_patch(Circle((cx, cy), r * 0.11, fc=INK, ec="none", zorder=6))
    for ang in (90, 210, 330):
        a = np.deg2rad(ang)
        ax.plot([cx + r * 0.11 * np.cos(a), cx + r * 0.31 * np.cos(a)],
                [cy + r * 0.11 * np.sin(a), cy + r * 0.31 * np.sin(a)],
                color=INK, lw=lw * 0.8, zorder=6, solid_capstyle="round")
        ax.plot([cx + r * 0.31 * np.cos(a), cx + r * 0.96 * np.cos(a)],
                [cy + r * 0.31 * np.sin(a), cy + r * 0.96 * np.sin(a)],
                color=INK, lw=lw * 0.8, zorder=6, solid_capstyle="round")


# ============================ panel (a) ====================================
axa = fig.add_subplot(gs[0])
axes(axa)

# ---- steering wheel subsystem (top) ---------------------------------------
# The three tints are near-identical in grey, so each subsystem also carries its
# own border pattern: solid, long dash, dots.  In colour the fill separates them;
# on a black-and-white print the pattern is what survives.
frame(axa, 0.4, 21.6, 33.2, 7.8, BLUE, "steering wheel subsystem", ls="-")
wheel(axa, 6.0, 25.0, 2.25)
axa.text(6.0, 27.45, r"$\theta_{sw}$", fontsize=FS, ha="center", va="bottom")
box(axa, 10.6, 22.3, 12.2, 1.75, r"angle sensor  $\theta_{sw}$", fs=FSM)
box(axa, 23.6, 22.3, 9.2, 1.75, "road-feel\nmotor (unused)", fs=FSS,
    ec="#ADADAD", tc="#8E8E8E", ls=(0, (3, 1.5)))

# ---- ECU (middle) ---------------------------------------------------------
frame(axa, 0.4, 12.2, 33.2, 8.2, YELLOW, "ECU", ls=(0, (4, 2)))
box(axa, 1.9, 16.5, 14.6, 1.95, "zero observer", fc="white", ec="#BF9000",
    fs=FSM)
box(axa, 1.9, 13.6, 14.6, 1.95, "return-to-centre law", fc="white",
    ec="#BF9000", fs=FSM)
box(axa, 18.6, 14.9, 14.0, 2.4, "gain  " + r"$g(\sigma)\in[0,1]$" + "\n"
    r"$\sigma$ large $\Rightarrow$ $g\to 0$", fs=FSS, ec="#BF9000")

# ---- steering actuator subsystem (bottom) ---------------------------------
frame(axa, 0.4, 0.4, 33.2, 9.6, GREEN, "steering actuator subsystem",
      ls=(0, (1, 1.3)))
box(axa, 17.4, 7.35, 11.2, 1.85, "steering motor", fc="white", ec="#5E8F52",
    fs=FSM)
box(axa, 12.6, 7.35, 3.8, 1.85, "gear", fc="white", ec="#5E8F52", fs=FSS)

axa.add_patch(Rectangle((14.10, 7.30), 0.60, 0.30, fc="white", ec=INK,
                        lw=0.55, zorder=7))
axa.add_patch(Circle((14.4, 6.52), 0.84, fc="white", ec=INK, lw=0.75,
                     zorder=6))
axa.add_patch(Circle((14.4, 6.52), 0.21, fc=INK, ec="none", zorder=7))
arr(axa, (17.4, 8.28), (16.4, 8.28), lw=0.6, ms=4.6, z=8)

axa.add_patch(Rectangle((4.2, 4.72), 25.4, 0.95, fc="#EFEFEF", ec=INK,
                        lw=0.8, zorder=5))
for i in range(13):
    xx = 5.4 + i * 1.85
    axa.plot([xx, xx], [5.67, 5.92], color=INK, lw=0.5, zorder=6)
axa.text(22.6, 5.19, "rack", fontsize=5.0, ha="center", va="center",
         color="#6E6E6E", zorder=8, style="italic")

for xr, xk, sgn in ((4.2, 2.1, -1), (29.6, 31.7, 1)):
    axa.plot([xr, xk], [5.19, 6.20], color=INK, lw=0.85, zorder=6,
             solid_capstyle="round")
    axa.add_patch(Circle((xk, 6.20), 0.40, fc="white", ec=INK, lw=0.6,
                         zorder=7))
    axa.add_patch(Ellipse((xk + sgn * 1.00, 6.20), width=1.00, height=3.0,
                          fc="#4A4A4A", ec=INK, lw=0.5, zorder=5, alpha=0.9))



arr(axa, (8.2, 3.55), (13.0, 3.55), lw=0.55, ms=4.8, z=8)
arr(axa, (20.6, 3.55), (15.8, 3.55), lw=0.55, ms=4.8, z=8)
axa.text(14.4, 3.45, r"$x$", fontsize=FS, ha="center", va="top")

# the unknown: a datum that is not measured
axa.plot([4.85, 4.85], [4.60, 7.05], color=PINK[1], lw=0.9,
         ls=(0, (2.2, 1.4)), zorder=8)
axa.add_patch(Polygon([[4.62, 7.05], [5.08, 7.05], [4.85, 7.55]], closed=True,
                      fc=PINK[0], ec=PINK[1], lw=0.65, zorder=8))
axa.text(5.35, 6.75, r"$x_0$ ?", fontsize=FSM, ha="left", va="center",
         color=PINK[1], fontweight="bold", zorder=9)


# signals
arr(axa, (21.6, 22.3), (16.4, 17.85), color=BLUE_S, lw=0.8, rad=0.14)
axa.text(21.9, 20.55, r"$\theta_{sw},\ T_{sw}$", fontsize=FSS, ha="left",
         va="center", color=BLUE_S)
axa.plot([14.6, 14.6], [12.2, 11.15], color=ORANGE, lw=0.85, zorder=6)
axa.plot([14.6, 22.0], [11.15, 11.15], color=ORANGE, lw=0.85, zorder=6)
arr(axa, (22.0, 11.15), (22.0, 9.22), color=ORANGE, lw=0.85)
axa.text(15.2, 10.42, r"$F_{\mathrm{motor}}$", fontsize=FSS, ha="left",
         va="center", color=ORANGE)
axa.plot([28.6, 30.0], [8.28, 8.28], color=TEAL, lw=0.85, zorder=6)
arr(axa, (30.0, 8.28), (30.0, 12.2), color=TEAL, lw=0.85)
axa.text(29.6, 9.95, r"$x,\ \hat{F}_{\mathrm{motor}}$", fontsize=FSS,
         ha="right", va="center", color=TEAL)

# ============================ panel (b) ====================================
axb = fig.add_subplot(gs[1])
axes(axb)

axb.text(0.4, 29.3, "force balance on the rack", fontsize=FSM,
         fontweight="bold", ha="left", va="top", color=INK)

axb.add_patch(Rectangle((3.4, 24.2), 26.4, 1.35, fc="#EFEFEF", ec=INK,
                        lw=0.85, zorder=5))
axb.add_patch(Rectangle((15.2, 23.85), 2.9, 2.05, fc="white", ec=INK,
                        lw=0.85, zorder=6))
axb.text(16.65, 24.87, r"$M$", fontsize=6.2, ha="center", va="center",
         zorder=7)
axb.text(8.6, 25.95, r"$m\ddot{x}$", fontsize=FSS, ha="center", va="bottom",
         color="#3A3A3A")
axb.text(24.4, 25.95, r"$b_c\dot{x}$", fontsize=FSS, ha="center", va="bottom",
         color="#3A3A3A")

arr(axb, (0.7, 24.87), (3.4, 24.87), color=ORANGE, lw=1.1, ms=7.2)
axb.text(0.6, 25.55, r"$F_{\mathrm{motor}}$", fontsize=FSS, ha="left",
         va="bottom", color=ORANGE)
arr(axb, (32.8, 24.87), (29.8, 24.87), color=BLUE_S, lw=1.1, ms=7.2)
axb.text(33.0, 25.55, r"$F_{\mathrm{align}}$", fontsize=FSS, ha="right",
         va="bottom", color=BLUE_S)

arr(axb, (12.8, 22.95), (15.2, 22.95), color="#C0392B", lw=0.95, ms=6.2)
arr(axb, (20.3, 22.95), (17.9, 22.95), color="#C0392B", lw=0.95, ms=6.2)
axb.text(16.55, 22.52, r"$F_f$", fontsize=FSS, ha="center", va="top",
         color="#C0392B")

xs = np.linspace(4.6, 29.0, 500)
axb.plot(xs, 20.68 + 0.40 * np.sin(2 * np.pi * (xs - 4.6) / 2.5),
         color="#6C5B7B", lw=0.85, zorder=4)
axb.annotate("", xy=(17.4, 21.82), xytext=(17.4, 21.14),
             arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#6C5B7B",
                             mutation_scale=5.4))
axb.text(30.2, 20.85, r"$f_{\mathrm{cog}}(x)$", fontsize=FSS, ha="left",
         va="center", color="#6C5B7B")
axb.text(30.2, 20.15, r"$\lambda=0.524$ mm", fontsize=5.0, ha="left",
         va="center", color="#6C5B7B")
axb.text(3.4, 18.45,
         r"$M\ddot{x} = F_{\mathrm{motor}} - f_{\mathrm{cog}}(x) - b_c\dot{x}"
         r" + F_{\mathrm{align}} - F_f\,\mathrm{sgn}(\dot{x})$",
         fontsize=FSM, ha="left", va="center", color=INK)

axb.plot([1.0, 33.0], [17.25, 17.25], color=LIGHT, lw=0.7, ls=(0, (3, 2)))

axb.text(0.4, 16.85, "what the law knows", fontsize=FSM, fontweight="bold",
         ha="left", va="top", color=INK)

box(axb, 1.6, 12.95, 11.0, 2.25, "plant\n(rack dynamics)", fs=FSS)
box(axb, 16.4, 12.95, 15.4, 2.25, r"$x,\ \hat{F}_{\mathrm{motor}}$",
    fs=FSM, ec=TEAL, tc=TEAL)
box(axb, 1.6, 9.10, 11.0, 2.25, "zero observer\n" + r"$\rightarrow x_0,\ \sigma$",
    fs=FSS, ec="#BF9000")
box(axb, 16.4, 9.10, 13.6, 2.25, r"gain  $g(\sigma)$", fs=FSM, ec="#BF9000")

arr(axb, (12.6, 14.08), (16.4, 14.08), lw=0.75)
arr(axb, (24.1, 12.95), (24.1, 11.35), lw=0.75)
arr(axb, (16.4, 10.23), (12.6, 10.23), lw=0.75)
arr(axb, (7.1, 9.10), (7.1, 5.95), lw=0.75)
arr(axb, (30.0, 9.10), (30.0, 5.95), lw=0.75, ls=(0, (4, 1.8)))

box(axb, 1.6, 2.30, 30.20, 3.55,
    r"$F = -b_c\dot{x} - gF_{\mathrm{p}}\tanh\frac{x-x_{\mathrm{ref}}}{d_{\mathrm{sat}}}"
    r" - g\hat{F}_f\tanh\frac{e}{\varepsilon}$" "\n"
    r"$+\ \hat{f}_{\mathrm{cog}}(x)$",
    fs=FSM, ec=ORANGE, tc=INK)
axb.text(1.7, 1.45,
         r"$\sigma$ large $\Rightarrow g\to0$: hold position, do not steer",
         fontsize=5.0, ha="left", va="center", color="#8A6A00")

for ax, s in ((axa, "(a)"), (axb, "(b)")):
    ax.text(-0.028, 1.004, s, transform=ax.transAxes, fontsize=8.4,
            fontweight="bold", ha="left", va="bottom", color=INK)

for d in (FIGS, PREV):
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, "fig02_system.pdf"))
    fig.savefig(os.path.join(d, "fig02_system_preview.png"))
print("wrote fig02_system.pdf")
