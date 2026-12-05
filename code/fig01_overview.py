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
"""Fig. 1 -- system overview: from the physical limit to the return-to-centre law.

Layout language (see figlib.py for provenance):
  * four rounded stage containers, title inside at top-left;
  * the defining relation of each operator sits under/beside it;
  * real signals are embedded in stages 1-3, so the diagram carries evidence;
  * neutral grey connectors, main flow thicker than feedback.

The embedded signals come from the same run_case() that produces Tab. 3-4:
    python fig01_overview.py            # builds from cache
    python fig01_overview.py --refresh  # re-runs the 7-DOF model (~20 s)
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import figlib as F
from figlib import PAL, GREY, mix, tint, shade, ink

FIG = _FIGS
DATA = _os.path.join(_ROOT, "data", "cache")
_os.makedirs(DATA, exist_ok=True)
CACHE = os.path.join(DATA, "fig1_signals.npz")

DEG = 180.0 / np.pi
L_ARM = 0.089


# ------------------------------------------------------------------ signals
def build_signals(refresh=False):
    if os.path.exists(CACHE) and not refresh:
        d = np.load(CACHE)
        return {k: d[k] for k in d.files}

    from verify_observer_v2 import run_case
    est, meta = run_case(delta0_deg=-4.5)
    obs = meta["obs"]
    out = dict(
        x=np.asarray(obs._x, dtype=float),
        s=np.asarray(obs._s, dtype=float),
        f=np.asarray(obs._f, dtype=float),
        zero=float(est.zero), K=float(est.K), sigma=float(est.sigma),
        friction=float(est.friction), lam=float(est.cog["lam"]),
        A1=float(est.cog["A1"]), ph1=float(est.cog["ph1"]),
        A2=float(est.cog["A2"]), ph2=float(est.cog["ph2"]),
        A3=float(est.cog.get("A3", 0.0)), ph3=float(est.cog.get("ph3", 0.0)),
        true_zero=np.deg2rad(-4.5) * L_ARM,
    )
    np.savez(CACHE, **out)
    return out


def branch_means(x, s, f, w=4.0e-5):
    """Median of f in position bins, separately for +x and -x travel."""
    edges = np.arange(x.min(), x.max() + w, w)
    xc, mp, mn = [], [], []
    for b in range(len(edges) - 1):
        m = (x >= edges[b]) & (x < edges[b + 1])
        if m.sum() < 8:
            continue
        pm, nm = m & (s > 0), m & (s < 0)
        if pm.sum() < 4 or nm.sum() < 4:
            continue
        xc.append(0.5 * (edges[b] + edges[b + 1]))
        mp.append(np.median(f[pm]))
        mn.append(np.median(f[nm]))
    return np.array(xc), np.array(mp), np.array(mn)


def detent_fold(x, f, s, zero, K, Ffr, lam, nb=48):
    """Phase-fold the detent to recover its waveform.

    Two things have to be right, and both were wrong the first time:

    1. *Folding, not position binning.*  At 1 kHz and 20 mm/s the rack advances
       0.02 mm per sample, so a position bin fine enough to preserve the
       0.524 mm period holds one sample.  Averaging there is meaningless; the
       same trap as the binned observer in Sec. 4.  Phase folding pools all
       152 periods, so each of the 48 phase bins holds about 340 samples.

    2. *The direction term carries a sign.*  Est.friction stores |c|.  If the
       regression returned a negative c, subtracting +|c|s leaves a residual
       2F_f s = 354 N, which swamps the detent entirely.  The sign is
       estimated here from the branch medians, which differ by 2F_f and are
       therefore unambiguous.
    """
    zb = K * (x - zero)
    d = np.median((f - zb)[s > 0]) - np.median((f - zb)[s < 0])
    c_dir = float(np.sign(d))
    resid = f - (zb + c_dir * Ffr * s)

    # Drop the ends of the stroke.  The direction flag is inferred from the
    # observer's velocity estimate, and reversal is exactly where that
    # estimate is least reliable: a miss-assigned sign adds 2*F_f = 354 N to
    # the residual.  Reversals sit at fixed positions, hence at fixed detent
    # phases, so a handful of bad samples would masquerade as a real harmonic.
    keep = np.abs(x) < 0.90 * np.abs(x).max()

    ph = np.mod(x / lam, 1.0)
    pc, pm = [], []
    for b in range(nb):
        m = keep & (ph >= b / nb) & (ph < (b + 1) / nb)
        if m.sum() >= 40:
            v = resid[m]
            med = np.median(v)
            mad = np.median(np.abs(v - med)) + 1e-9
            inl = np.abs(v - med) < 5.0 * 1.4826 * mad
            if inl.sum() >= 20:
                pc.append((b + 0.5) / nb)
                pm.append(np.median(v[inl]))
    return np.array(pc), np.array(pm), c_dir


# ------------------------------------------------------------------ drawing
def draw(sig, stem):
    F.style()
    XMAX, YMAX = 132.0, 70.0
    fig, ax = F.canvas(F.W_FULL, F.W_FULL * YMAX / XMAX, XMAX, YMAX)
    fig.patch.set_facecolor("white")

    C_PHY = PAL["lilac"]     # the constraint that is not ours
    C_MET = PAL["mist"]      # the method
    C_RES = PAL["moss"]      # the result
    C_WARN = PAL["orchid"]   # what has to be removed

    Y0, H = 5.0, 57.0
    SW, GAP = 29.5, 4.0
    xs = [1.0 + i * (SW + GAP) for i in range(4)]

    for x, t, c in zip(xs, ["(1)  Physical limit", "(2)  Bidirectional sweep",
                            "(3)  Online observer", "(4)  Outputs and control"],
                       [C_PHY, C_MET, C_MET, C_RES]):
        F.stage(ax, x, Y0, SW, H, t, color=c, tsize=8.6, tpad=1.7)

    # ---------------- stage 1: the stick band ----------------------------
    x1 = xs[0]
    ia = F.sig_inset(fig, ax, x1 + 2.3, 33.0, SW - 4.6, 20.5)
    ia.plot(sig["x"] * 1e3, sig["f"], ".", ms=0.30,
            color=mix(C_MET, "#FFFFFF", 0.62), rasterized=True, zorder=1)
    xc, mp, mn = branch_means(sig["x"], sig["s"], sig["f"])
    ia.plot(xc * 1e3, mp, "-", lw=1.05, color=C_MET, zorder=3)
    ia.plot(xc * 1e3, mn, "--", lw=1.05, color=mix(C_MET, "#FFFFFF", 0.18), zorder=3)
    ia.annotate("", xy=(-30, float(np.interp(-0.030, xc, mp))),
                xytext=(-30, float(np.interp(-0.030, xc, mn))),
                arrowprops=dict(arrowstyle="<->", lw=0.8,
                                color=mix(C_MET, "#FFFFFF", 0.05)))
    ia.text(-28.5, 0.5 * (np.interp(-0.030, xc, mp) + np.interp(-0.030, xc, mn)),
            r"$2F_f$", fontsize=6.6, color=shade(C_MET, 0.25), va="center")
    ia.axhline(0, color=F.FRAME, lw=0.5, ls=":", zorder=0)
    ia.set_xticks([-40, 0, 40])
    ia.set_yticklabels([])
    ia.set_xticklabels([])
    ia.tick_params(length=1.6, width=0.4)
    ia.set_title("rack force vs travel", fontsize=6.8, color=ink(0.35), pad=2.0)

    ax.text(x1 + SW / 2, 28.6,
            r"$\delta_{\max}=1.05^{\circ}$ at $v_x>0.3$ m/s",
            fontsize=7.4, color=shade(C_PHY, 0.42), ha="center", va="center",
            zorder=6)
    ax.text(x1 + SW / 2, 23.2, r"$K_{\rm roll}/K_{\rm eff}=84$", fontsize=7.6,
            color=shade(C_PHY, 0.42), ha="center", va="center", zorder=6)
    ax.text(x1 + SW / 2, 17.8, "motor limit 2.25 kN", fontsize=7.5,
            color=ink(0.40), ha="center", va="center", zorder=6)
    ax.text(x1 + SW / 2, 12.4, "calibration: quasi-static only",
            fontsize=7.5, fontweight="bold", color=ink(0.18), ha="center",
            va="center", zorder=6)
    ax.text(x1 + SW / 2, 7.8, "the only accessible entry point", fontsize=7.2,
            color=ink(0.48), ha="center", va="center", zorder=6)

    # ---------------- stage 2: symmetric / antisymmetric -----------------
    x2 = xs[1]
    ia2 = F.sig_inset(fig, ax, x2 + 2.3, 33.0, SW - 4.6, 20.5)
    hd = 0.5 * (mp - mn)
    ia2.plot(xc * 1e3, 0.5 * (mp + mn), "-", lw=1.15, color=C_MET, zorder=3)
    ia2.plot(xc * 1e3, hd, "-", lw=1.05, color=C_WARN, zorder=3)
    ia2.axhline(0, color=F.FRAME, lw=0.5, ls=":", zorder=0)
    ia2.text(-38, float(np.mean(hd)) + 65, r"$\frac{1}{2}(f^{+}\!-\!f^{-})$",
             fontsize=6.6, color=shade(C_WARN, 0.20), va="bottom")
    ia2.text(-38, -330, r"$\frac{1}{2}(f^{+}\!+\!f^{-})$", fontsize=6.6,
             color=shade(C_MET, 0.20), va="bottom")
    ia2.set_xticks([-40, 0, 40])
    ia2.set_xticklabels([])
    ia2.set_yticklabels([])
    ia2.tick_params(length=1.6, width=0.4)
    ia2.set_title("symmetric and antisymmetric parts", fontsize=6.8,
                  color=ink(0.35), pad=2.0)

    ax.text(x2 + SW / 2, 28.6,
            r"$\frac{1}{2}(f^{+}\!+\!f^{-})=K(x-x_0)+f_{\rm cog}$",
            fontsize=7.5, color=shade(C_MET, 0.38), ha="center", va="center",
            zorder=6)
    ax.text(x2 + SW / 2, 23.0,
            r"$\frac{1}{2}(f^{+}\!-\!f^{-})=F_f+B|v|$",
            fontsize=7.5, color=shade(C_WARN, 0.38), ha="center", va="center",
            zorder=6)
    ax.text(x2 + SW / 2, 17.6, "friction cancels exactly,", fontsize=7.5,
            color=ink(0.40), ha="center", va="center", zorder=6)
    ax.text(x2 + SW / 2, 13.4, "damping does not", fontsize=7.5,
            fontweight="bold", color=ink(0.18), ha="center", va="center", zorder=6)
    ax.text(x2 + SW / 2, 8.6, "no friction model is inverted", fontsize=7.2,
            color=ink(0.48), ha="center", va="center", zorder=6)

    # ---------------- stage 3: detent residual ---------------------------
    x3 = xs[2]
    # Stage 3 is a schematic of the decomposition, not a fit result.  A
    # phase-folded measurement would be the honest evidence, but the detent
    # first harmonic (15.5 N) is the same size as the fold-to-fold scatter
    # (15.5 N) once the unmodelled higher harmonics and stick-slip are left
    # in, so it cannot carry the point.  The decomposition can.
    ia3 = F.sig_inset(fig, ax, x3 + 2.3, 33.0, SW - 4.6, 20.5)
    xm = np.linspace(0.0, 1.2e-3, 700)
    k1 = 2 * np.pi * xm / sig["lam"]
    lin = sig["K"] * xm
    lin0 = lin - lin.mean()
    cog = (sig["A1"] * np.sin(k1 + sig["ph1"])
           + sig["A2"] * np.sin(2 * k1 + sig["ph2"]))
    ia3.plot(xm * 1e3, lin0 + cog, "-", lw=1.5,
             color=mix(C_MET, "#FFFFFF", 0.52), zorder=2)
    ia3.plot(xm * 1e3, lin0, "--", lw=0.95, color=C_MET, zorder=3)
    ia3.plot(xm * 1e3, cog, "-", lw=1.0, color=C_WARN, zorder=3)
    ia3.axhline(0, color=F.FRAME, lw=0.5, ls=":", zorder=0)
    ia3.set_ylim(-34, 34)
    ia3.set_xlim(0, 1.2)
    ia3.set_yticks([-20, 0, 20])
    ia3.set_yticklabels([])
    ia3.set_xticklabels([])
    ia3.tick_params(length=1.6, width=0.4)
    ia3.legend(["sum", "elastic", "detent"], fontsize=5.5, loc="upper left",
               frameon=False, handlelength=1.6, borderpad=0.05,
               labelspacing=0.22, handletextpad=0.35)
    ia3.set_title(r"one term each:  $K$, $\lambda$, $\sigma$", fontsize=6.6,
                  color=ink(0.35), pad=2.0)

    ax.text(x3 + SW / 2, 28.6,
            r"$f=K(x-x_0)+\sum a_n\sin\frac{2\pi n x}{\lambda}+c\,s$",
            fontsize=7.2, color=shade(C_MET, 0.38), ha="center", va="center",
            zorder=6)
    ax.text(x3 + SW / 2, 23.2, r"raw samples, 1 kHz, no binning",
            fontsize=7.5, color=ink(0.40), ha="center", va="center", zorder=6)
    ax.text(x3 + SW / 2, 18.8, r"$F_{\rm motor}$, not $\hat f$", fontsize=7.5,
            color=ink(0.40), ha="center", va="center", zorder=6)
    ax.text(x3 + SW / 2, 13.4, r"$\sigma_{x_0}$ from LS covariance",
            fontsize=7.5, fontweight="bold", color=ink(0.18), ha="center",
            va="center", zorder=6)
    ax.text(x3 + SW / 2, 8.6, r"$\omega$ above detent frequency", fontsize=7.2,
            color=ink(0.48), ha="center", va="center", zorder=6)

    # ---------------- stage 4: three deliverables ------------------------
    x4 = xs[3]
    cards = [
        (r"zero position  $\hat{x}_0$", r"$0.0038^{\circ}$", "error at baseline"),
        (r"stiffness  $\hat{K}$", r"$0.013\%$", r"vs $2k_t/L_{\rm arm}^{2}$"),
        (r"detent  $A_1,\ A_2$", r"$62\%,\ 30\%$", "of truth, feedforward"),
    ]
    for i, (lab, val, sub) in enumerate(cards):
        cy = 45.0 - i * 11.4
        F.box(ax, x4 + 2.1, cy - 4.9, SW - 4.2, 9.8,
              fc=tint(C_RES, 0.945), ec=mix(C_RES, "#FFFFFF", 0.58), lw=0.9, r=0.6)
        ax.text(x4 + 3.3, cy + 3.05, lab, fontsize=6.9, color=ink(0.42),
                va="center", ha="left", zorder=6)
        ax.text(x4 + 3.3, cy + 0.15, val, fontsize=11.6, fontweight="bold",
                color=shade(C_RES, 0.38), va="center", ha="left", zorder=6)
        ax.text(x4 + 3.3, cy - 3.05, sub, fontsize=6.7, color=ink(0.50),
                va="center", ha="left", zorder=6)

    ax.text(x4 + SW / 2, 12.4, "RTC gains scheduled", fontsize=7.5,
            color=ink(0.40), ha="center", va="center", zorder=6)
    ax.text(x4 + SW / 2, 8.0, r"by the reported $\sigma$", fontsize=7.5,
            fontweight="bold", color=ink(0.18), ha="center", va="center",
            zorder=6)

    # ---------------- connectors -----------------------------------------
    for i in range(3):
        F.heavy_arrow(ax, [(xs[i] + SW + 0.35, 21.0), (xs[i + 1] - 0.35, 21.0)],
                      color=mix(GREY, "#FFFFFF", 0.20), lw=2.4, ms=13)

    # uncertainty travels from the estimator to the control law
    F.arrow(ax, [(xs[2] + SW / 2, 5.0), (xs[2] + SW / 2, 1.7),
                 (xs[3] + SW / 2, 1.7), (xs[3] + SW / 2, 4.6)],
            color=mix(C_WARN, "#FFFFFF", 0.28), lw=1.1, ms=9, ls=(0, (3, 2)))
    ax.text(0.5 * (xs[2] + xs[3]) + SW / 2, 3.1, r"$\sigma_{x_0}$", fontsize=7.0,
            color=shade(C_WARN, 0.32), ha="center", va="center", zorder=6,
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none"))

    return F.save(fig, stem)


if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    sig = build_signals(refresh=refresh)
    p = draw(sig, os.path.join(FIG, "fig01_overview"))
    print("saved", p)
    print("zero %.5f deg, K %.0f, lam %.5f mm, A1 %.1f N"
          % (sig["zero"] / L_ARM * DEG, sig["K"], sig["lam"] * 1e3, sig["A1"]))
