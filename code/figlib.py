# -*- coding: utf-8 -*-
"""figlib -- framework/pipeline drawing kit for the SBW paper.

The layout language is lifted from the Figure-1 gallery surveyed at
fig.lingyansci.com (3528 Figures, ICLR/ICML/NeurIPS/CVPR/ACL/AAAI 2023-2026).

Four idioms recur in essentially all of the 403 pipeline and 524 architecture
figures, and they are what makes those figures look designed rather than
assembled:

  1. large rounded stage containers, a light tint of one hue, with the stage
     title inside the container at the top-left (never in a header bar);
  2. white nodes inside with a thin stroke of the same hue -- flat, no
     gradient, no shadow;
  3. right-angled or gently curved connectors in neutral grey with a solid
     triangular head;
  4. no axes, no grid, no outer frame.

Two further idioms are borrowed from the strongest individual examples:

  5. the operator's defining formula sits *above* its node (NeurIPS 2024
     digital-twin figure), so the reader gets semantics and maths in one
     glance;
  6. real signal thumbnails sit *inside* the framework (AAAI 2024 inertial
     sensor figure, ICML 2025 LipsNet++), so the diagram is evidence, not
     decoration.

Colour comes only from palette.py.  Change the drawing, never the palette.
"""
import sys

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

import os

CORE = r"C:\Users\高帅东\Desktop\作图心得与模板\00_核心规范"
if CORE not in sys.path:
    sys.path.insert(0, CORE)

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from palette import FRAME, GREY, GRID, INK, PAL, TRACK  # noqa: E402
from venue_style import FONTS  # noqa: E402  single source for the fonts

WHITE = "#FFFFFF"
MM = 1.0 / 25.4
W_FULL = 174.0 * MM          # SAGE Afour full text width


# --------------------------------------------------------------- colour maths
def _rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def mix(c1, c2, t):
    a, b = _rgb(c1), _rgb(c2)
    return "#%02X%02X%02X" % tuple(round(a[i] + (b[i] - a[i]) * t) for i in range(3))


def tint(c, t):
    return mix(c, WHITE, t)


def shade(c, t):
    return mix(c, INK, t)


def ink(t=0.30):
    """Body text colour: INK pulled towards white."""
    return mix(INK, WHITE, t)


# ---------------------------------------------------------------------- setup
def style():
    plt.rcParams.update(FONTS)
    plt.rcParams.update({
        "font.size": 8,
        "axes.linewidth": 0.6,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": "#5B6478",
        "ytick.color": "#5B6478",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 400,
        "figure.dpi": 200,
        "axes.prop_cycle": plt.cycler(color=[PAL["mist"], PAL["moss"],
                                             PAL["orchid"], PAL["violet"]]),
    })


def tidy(ax, grid=None):
    """The house axis language.

    Deliberately a local copy of figstyle.tidy: importing figstyle also
    executes its module-level rcParams block, which would overwrite style()
    with a slightly different dictionary.  Three lines is cheaper than two
    competing global configuration sources.
    """
    ax.tick_params(direction="out", length=2.4, width=0.6)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def canvas(w_in, h_in, xmax, ymax):
    """Data units stay square so that rounded corners stay round."""
    fig = plt.figure(figsize=(w_in, h_in))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def save(fig, stem):
    """Vector first (journal), raster second (preview)."""
    fig.savefig(stem + ".pdf", facecolor=WHITE)
    fig.savefig(stem + ".png", facecolor=WHITE, dpi=400)
    plt.close(fig)
    return stem


# ------------------------------------------------------------------ primitives
def box(ax, x, y, w, h, fc=WHITE, ec=FRAME, lw=1.2, r=0.7, ls="-", z=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=%.4f" % r,
        fc=fc, ec=ec, lw=lw, ls=ls, zorder=z, mutation_aspect=1))


def stage(ax, x, y, w, h, title="", color=PAL["mist"], fill=0.87, edge=0.45,
          lw=1.3, r=1.5, z=1, tsize=8.6, tpad=1.5, tcolor=None):
    """Rounded stage container with its title inside, top-left."""
    box(ax, x, y, w, h, fc=tint(color, fill), ec=mix(color, WHITE, edge),
        lw=lw, r=r, z=z)
    if title:
        ax.text(x + tpad, y + h - tpad, title, fontsize=tsize,
                fontweight="bold", color=tcolor or shade(color, 0.35),
                va="top", ha="left", zorder=z + 1)


def node(ax, x, y, w, h, title, sub=None, color=PAL["mist"], r=0.7,
         lw=1.25, ec_t=0.12, tsize=8.2, ssize=6.8, z=3, bold=True):
    """White node with a thin same-hue stroke."""
    box(ax, x, y, w, h, fc=WHITE, ec=mix(color, WHITE, ec_t), lw=lw, r=r, z=z)
    if sub:
        ax.text(x + w / 2, y + h * 0.60, title, fontsize=tsize,
                fontweight="bold" if bold else "normal", color=INK,
                ha="center", va="center", zorder=z + 1)
        ax.text(x + w / 2, y + h * 0.28, sub, fontsize=ssize, color=ink(0.42),
                ha="center", va="center", zorder=z + 1)
    else:
        ax.text(x + w / 2, y + h / 2, title, fontsize=tsize,
                fontweight="bold" if bold else "normal", color=INK,
                ha="center", va="center", zorder=z + 1)


def eq_label(ax, cx, y, tex, size=7.0, color=None, z=6, ha="center"):
    """The operator's defining formula, placed above its node."""
    ax.text(cx, y, tex, fontsize=size, color=color or ink(0.30),
            ha=ha, va="bottom", zorder=z)


def badge(ax, cx, cy, text, color=PAL["mist"], r=1.15, size=7.4, z=5):
    ax.add_patch(Circle((cx, cy), r, fc=mix(color, WHITE, 0.04), ec="none", zorder=z))
    ax.text(cx, cy - 0.04, text, fontsize=size, fontweight="bold", color=WHITE,
            ha="center", va="center", zorder=z + 1)


def step_tag(ax, cx, cy, text, color=PAL["mist"], size=7.6, z=6):
    """(1) (2) (3) step marker -- square-ish rounded tag, not a circle."""
    box(ax, cx - 1.55, cy - 1.15, 3.1, 2.3, fc=mix(color, WHITE, 0.06),
        ec="none", lw=0, r=0.55, z=z)
    ax.text(cx, cy - 0.04, text, fontsize=size, fontweight="bold", color=WHITE,
            ha="center", va="center", zorder=z + 1)


def arrow(ax, pts, color=None, lw=1.5, ms=11, z=2, ls="-"):
    color = color or mix(GREY, WHITE, 0.18)
    pts = [tuple(p) for p in pts]
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]],
                color=color, lw=lw, ls=ls, solid_capstyle="round",
                zorder=z, clip_on=False)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>",
                                 mutation_scale=ms, color=color, lw=lw, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=z))


def heavy_arrow(ax, pts, color=None, lw=2.6, ms=15, z=2):
    """Main-flow connector: visibly thicker than the feedback connectors."""
    arrow(ax, pts, color=color or mix(GREY, WHITE, 0.28), lw=lw, ms=ms, z=z)


def dashed_group(ax, x, y, w, h, color=PAL["mist"], lw=1.0, r=1.0, z=1,
                 ls=(0, (4.0, 2.6))):
    box(ax, x, y, w, h, fc="none", ec=mix(color, WHITE, 0.55), lw=lw, r=r,
        ls=ls, z=z)


def trapezoid(ax, x, y, w, h, inset=0.26, fc=WHITE, ec=PAL["violet"], lw=1.25, z=3):
    """Operator drawn as a trapezoid (encoder/decoder idiom)."""
    xi = w * inset / 2.0
    verts = [(x + xi, y + h), (x + w - xi, y + h), (x + w, y), (x, y)]
    ax.add_patch(plt.Polygon(verts, closed=True, fc=fc,
                             ec=mix(ec, WHITE, 0.12), lw=lw, zorder=z))


# ------------------------------------------------------------- signal insets
def sig_inset(fig, ax, x, y, w, h, face=WHITE, z=8):
    """A real matplotlib axes placed at data coordinates (x, y, w, h).

    This is what turns the framework diagram into evidence: the thumbnail
    shows the measured signal, not a cartoon of it.
    """
    inv = fig.transFigure.inverted()
    x0, y0 = inv.transform(ax.transData.transform((x, y)))
    x1, y1 = inv.transform(ax.transData.transform((x + w, y + h)))
    ia = fig.add_axes([min(x0, x1), min(y0, y1), abs(x1 - x0), abs(y1 - y0)],
                      zorder=z)
    ia.set_facecolor(face)
    for s in ("top", "right"):
        ia.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ia.spines[s].set_color(FRAME)
        ia.spines[s].set_linewidth(0.55)
    ia.tick_params(labelsize=5.4, width=0.5, length=2.0, pad=1.4,
                   colors="#5B6478")
    ia.grid(True, color=GRID, lw=0.4, zorder=0)
    ia.set_axisbelow(True)
    return ia


def mini_xticks(ia, lo, hi, n=3, fmt="%d"):
    ia.set_xticks(np.linspace(lo, hi, n))
    ia.set_xticklabels([fmt % v for v in np.linspace(lo, hi, n)])
