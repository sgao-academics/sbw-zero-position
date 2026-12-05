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
"""The external-validation figure.

Three panels, one per claim:
  (a) the mean branch is saturating, not linear;
  (b) its incremental stiffness falls by a factor of about three from centre to
      30-45 deg, and the fall is the same in all three control modes -- so it
      is a property of the column, not of the controller;
  (c) the half-difference is a linear function of speed with a positive
      intercept, which is Proposition 2 with the damping term kept.
"""
import json
import os
import sys

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from figstyle import style, ink
except Exception:
    def style(): pass
    def ink(a=0.6): return "#333333"

# figstyle brings its own fonts; pin the paper's pair on top of it so this
# figure lettering matches the other sixteen.
from venue_style import force_fonts  # noqa: E402

BASE = _os.path.join(_ROOT, "data", "external", "esr2_sbw",
                     "ESR2_SteerByWireForceFeedback", "_TestRigData")
OUTDIR = _FIGS
JSONF = _os.path.join(_DATA, "esr2_l2_validation.json")

CENTRE = [
    ("_OnCenterRespOpenCtrl_vehSpd75kmh.mat", "open loop",     "#1a202c", "s"),
    ("_OnCenterRespPosCtrl_vehSpd75kmh.mat",  "position",      "#2b6cb0", "o"),
    ("_OnCenterRespTrqCtrl_vehSpd75kmh.mat",  "torque",        "#c05621", "^"),
]


def signals(path):
    d = sio.loadmat(path)
    root = [k for k in d if not k.startswith("__")][0]
    y = np.asarray(d[root][0, 0]["Y"]).ravel()
    out = {}
    for rec in y:
        nm = str(np.asarray(rec["Name"]).ravel()[0])
        if nm in out:
            continue
        out[nm] = np.asarray(rec["Data"]).ravel().astype(float)
    return out


def branch_table(ang, trq, nb=60):
    n = min(ang.size, trq.size)
    ang, trq = ang[:n], trq[:n]
    dv = np.diff(ang)
    up, dn = dv > 0, dv < 0
    edges = np.linspace(ang.min(), ang.max(), nb + 1)
    rows = []
    for b in range(nb):
        m = (ang[:-1] >= edges[b]) & (ang[:-1] < edges[b + 1])
        mu, md = m & up, m & dn
        if mu.sum() >= 20 and md.sum() >= 20:
            rows.append((0.5 * (edges[b] + edges[b + 1]),
                         np.median(trq[:-1][mu]),
                         np.median(trq[:-1][md])))
    return np.array(rows)


def main():
    style()
    force_fonts()
    data = json.load(open(JSONF, encoding="utf-8"))
    runs = {r["file"]: r for r in data["runs"]}

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    fig.subplots_adjust(left=0.068, right=0.988, bottom=0.20, top=0.905,
                        wspace=0.34)

    # ---------------- (a) mean branch
    # The tanh is fitted, not drawn by hand: A and d are solved for, so the
    # curve in the figure is the best saturating-spring approximation to the
    # measured branch rather than an illustration.
    from scipy.optimize import curve_fit

    ax = axes[0]
    first = True
    packed = []
    for fn, lab, col, mk in CENTRE:
        s = signals(os.path.join(BASE, fn))
        tab = branch_table(np.degrees(s["SteeringAngle"]), s["TS_torque"])
        th, mean = tab[:, 0], 0.5 * (tab[:, 1] + tab[:, 2])
        mean = mean - np.interp(0.0, th, mean)      # remove the sensor offset
        ax.plot(th, mean, mk + "-", ms=2.2, lw=0.9, color=col, label=lab,
                markerfacecolor="white", markeredgewidth=0.5)
        packed.append((th, mean))
        if first:
            th_fit, mean_fit = th, mean
            first = False

    def sat(th, A, d):
        return A * np.tanh(th / d)

    try:
        popt, _ = curve_fit(sat, th_fit, mean_fit, p0=[5.0, 11.0], maxfev=8000)
        xx = np.linspace(th_fit.min(), th_fit.max(), 300)
        ax.plot(xx, sat(xx, *popt), ":", lw=1.2, color="#2f855a",
                label=r"$%.2f\tanh(\theta/%.1f^{\circ})$" % tuple(popt))
        print("tanh fit A=%.3f N m, d=%.2f deg" % tuple(popt))
    except Exception as e:
        print("tanh fit failed:", e)

    ax.set_xlabel(r"steering angle $\theta$ (deg)")
    ax.set_ylabel("mean torque (N m)")
    ax.set_title("(a)  mean branch", fontsize=7.6)
    ax.legend(fontsize=5.4, frameon=False, loc="upper left",
              handlelength=1.5, borderpad=0.1, labelspacing=0.25)
    ax.set_xlim(-50, 50)

    # ---------------- (b) incremental stiffness
    ax = axes[1]
    for fn, lab, col, mk in CENTRE:
        r = runs.get(fn)
        if not r:
            continue
        lo = [x[0] for x in r["slopes"]]
        kk = [x[2] for x in r["slopes"]]
        ax.plot(np.array(lo) + 2.5, kk, mk + "-", ms=2.6, lw=0.9, color=col,
                label=lab, markerfacecolor="white", markeredgewidth=0.5)
    ax.set_xlabel(r"$|\theta|$ window centre (deg)")
    ax.set_ylabel(r"$dT/d\theta$  (N m/deg)")
    ax.set_title("(b)  incremental stiffness", fontsize=7.6)
    ax.set_ylim(0.09, 0.41)
    ax.set_yticks([0.10, 0.20, 0.30, 0.40])
    ax.grid(axis="y", color="0.90", lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=6.0, frameon=False, loc="upper right",
              handlelength=1.5, borderpad=0.1, labelspacing=0.25)

    # ---------------- (c) half-difference against speed
    ax = axes[2]
    for r in data["runs"]:
        L = r["speed_law"]
        if not L:
            continue
        col = "#2b6cb0" if r["kind"] == "FRF" else "#c05621"
        ls = {"open loop": ":", "position ctrl": "-", "torque ctrl": "--"}[r["mode"]]
        v = np.array(L["v"])
        h = np.array(L["h"])
        ax.plot(v, h, ls, lw=0.95, color=col, alpha=0.9)
        ax.plot(v, L["Ff"] + L["B"] * v, ".", ms=1.8, color=col, alpha=0.75)
    ax.set_xlabel(r"$|d\theta/dt|$  (deg/s)")
    ax.set_ylabel(r"$\frac{1}{2}|T^+ - T^-|$  (N m)")
    ax.set_title("(c)  half-difference vs speed", fontsize=7.6)
    # Two dimensions are encoded: colour = excitation, dash = control mode.
    # A six-entry legend would crowd the panel, so each dimension gets a
    # three-entry key placed in the upper-left dead space.
    from matplotlib.lines import Line2D
    col_handles = [Line2D([0], [0], color="#2b6cb0", lw=1.3),
                   Line2D([0], [0], color="#c05621", lw=1.3)]
    ls_handles = [Line2D([0], [0], color="0.35", lw=1.1, ls=":"),
                  Line2D([0], [0], color="0.35", lw=1.1, ls="-"),
                  Line2D([0], [0], color="0.35", lw=1.1, ls="--")]
    leg1 = ax.legend(col_handles,
                     ["large-amplitude", "on-centre"],
                     fontsize=5.5, frameon=False, loc="upper left",
                     handlelength=1.3, borderpad=0.08, labelspacing=0.22,
                     title="excitation", title_fontsize=5.2)
    leg1._legend_box.align = "left"
    ax.add_artist(leg1)
    ax.legend(ls_handles, ["open", "position", "torque"],
              fontsize=5.5, frameon=False, loc="lower right",
              handlelength=1.5, borderpad=0.08, labelspacing=0.22,
              title="control", title_fontsize=5.2)

    for ax in axes:
        ax.tick_params(direction="out", length=2.2, width=0.55, labelsize=6.8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # There used to be a running title here.  The caption already opens with the
    # same sentence -- "External check ... on the ITEAM steer-by-wire
    # force-feedback rig, 75 km/h, column torque sensor" -- so the printed page
    # carried the line twice.  The rig is named in the caption; the panel area
    # takes the space instead.
    fig.text(0.068, 0.012,
             "torque zero set at $\\theta=0$; stiffness from the quasi-static "
             "on-centre runs only (the frequency-response runs reach "
             "$670^{\\circ}$/s, where inertia dominates)",
             fontsize=6.0, color=ink(0.42), ha="left")

    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUTDIR, "fig03_l2_validation." + ext), dpi=420)
    print("written", os.path.join(OUTDIR, "fig03_l2_validation.png"))


if __name__ == "__main__":
    main()
