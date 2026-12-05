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
"""Plotting style reverse-engineered from the Part D papers in the local corpus.

Measured facts behind these settings:
  * every result plot carries a full box (all four spines) and a light grey grid
  * grey scale dominates: the ten most common colours in a typical result page
    are #FCFCFC ... #909090; colour appears only where strategies are compared
  * ticks point outwards, axis text ~8 pt at print size; lettering is Times and
    the maths is Computer Modern, the pair the body text is set in
  * schematic figures use pale fills sampled from the papers:
      blue #C0D8FC, pink #FCE4E4, purple #E4E4FC, green #E4F0E4
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ---- pale block palette sampled from the venue schematics -------------------
BLOCK = {
    "blue":   ("#C0D8FC", "#4E7FBF"),
    "pink":   ("#FCE4E4", "#C0605F"),
    "purple": ("#E4E4FC", "#6E67A8"),
    "green":  ("#E4F0E4", "#5E8F52"),
    "yellow": ("#FFF2CC", "#BF9000"),
    "grey":   ("#EFEFEF", "#7F7F7F"),
}

INK = "#1A1A1A"
GRID = "#D9D9D9"

# distinct line styles for strategy comparison, in the venue's habit
DASHES = [
    (0, (1.0, 1.2)),          # dotted
    (0, (4.0, 1.6)),          # dashed
    (0, (6.0, 1.5, 1.2, 1.5)),  # dash-dot
    (0, (8.0, 1.6)),          # long dash
    (0, (1.0, 1.0)),          # fine dotted
]
SERIES = ["#E8722C", "#2B6CB0", "#C0392B", "#1F8A70", "#6C5B7B"]

# The body text is Times with Computer Modern maths.  Figures carry the same
# pair, so a page shows one family: Arial lettering beside a serif caption
# beside DejaVu maths was three.  Kept in its own dict because two figure
# scripts still install their own style() and only need the fonts pinned on
# top of it afterwards.
FONTS = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.unicode_minus": True,
}

RC = dict(FONTS)
RC.update({
    "font.size": 7.5,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 6.2,

    "axes.linewidth": 0.8,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.45,
    "grid.linestyle": "-",
    "grid.alpha": 1.0,

    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.minor.size": 1.7,
    "ytick.minor.size": 1.7,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.minor.width": 0.55,
    "ytick.minor.width": 0.55,
    "xtick.top": False,
    "ytick.right": False,

    "lines.linewidth": 1.3,
    "lines.solid_capstyle": "round",
    "lines.dash_capstyle": "butt",

    "legend.frameon": True,
    "legend.framealpha": 1.0,
    "legend.facecolor": "white",
    "legend.edgecolor": "#9A9A9A",
    "legend.fancybox": False,
    "legend.borderpad": 0.32,
    "legend.labelspacing": 0.22,
    "legend.handlelength": 1.7,
    "legend.handletextpad": 0.45,
    "legend.borderaxespad": 0.35,

    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def apply():
    plt.rcParams.update(RC)


def force_fonts():
    """Pin the fonts on top of whatever style() a script has already applied."""
    plt.rcParams.update(FONTS)


def grid_minor(ax, nx=2, ny=2):
    ax.xaxis.set_minor_locator(AutoMinorLocator(nx))
    ax.yaxis.set_minor_locator(AutoMinorLocator(ny))


def tidy(ax, minor=True):
    """Equal treatment of all four spines plus light grey minor grid."""
    for s in ax.spines.values():
        s.set_linewidth(0.8)
        s.set_color(INK)
        s.set_visible(True)
    if minor:
        grid_minor(ax)
    ax.tick_params(which="both", colors=INK)
    return ax


def block(ax, x, y, w, h, kind, title=None, tsize=7.6, dashed=True):
    """Pale rounded block with a coloured border, as in the venue schematics."""
    from matplotlib.patches import FancyBboxPatch
    face, edge = BLOCK[kind]
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.6,rounding_size=1.6",
        linewidth=0.9,
        edgecolor=edge,
        facecolor=face,
        linestyle=(0, (4, 2)) if dashed else "-",
        zorder=1,
    )
    ax.add_patch(p)
    if title:
        ax.text(x + 1.6, y + h - 2.0, title, fontsize=tsize, color=INK,
                fontweight="bold", ha="left", va="top", zorder=3)
    return p


def node(ax, x, y, w, h, text, fs=6.6, fc="white", ec="#4A4A4A", lw=0.8):
    from matplotlib.patches import FancyBboxPatch
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.35,rounding_size=0.9",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=4,
    )
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, fontsize=fs, ha="center", va="center",
            color=INK, zorder=5, linespacing=1.25)
    return p


def arrow(ax, p0, p1, color=INK, lw=1.0, style="-|>", ls="-", rad=0.0, zorder=6):
    from matplotlib.patches import FancyArrowPatch
    a = FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=7.5,
        linewidth=lw, color=color, linestyle=ls,
        connectionstyle="arc3,rad=%s" % rad, shrinkA=1.5, shrinkB=1.5,
        zorder=zorder,
    )
    ax.add_patch(a)
    return a


def panel_letter(ax, s, x=-0.13, y=1.06, fs=8.4):
    """Panel label, bracketed to match the captions: pass "a", get "(a)"."""
    txt = s if s.startswith("(") else "(%s)" % s
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=fs, fontweight="bold",
            ha="left", va="bottom", color=INK)
