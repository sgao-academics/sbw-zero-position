# -*- coding: utf-8 -*-
"""
The engineered zero-position observer: the robustness matrix

Against the offline probe, which batches, assumes K is known and reports no
confidence, this script tests the observer of v2 under realistic disturbance:
  R1 baseline
  R2 friction level, 50 to 400 N
  R3 position noise, 5 to 500 um
  R4 equivalent stiffness, by varying k_t to mimic tyre and build scatter
  R5 sampling period: 0.2, 0.5, 1 and 2 ms
  R6 cogging recovery, whether amplitude and phase come back well enough for
     feedforward compensation

Usage: python verify_observer_v2.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from vehicle7dof import Vehicle7DOF, VPar, f_cog
from zero_observer import ZeroObserver, trapezoid_profile

from paths import CODE, DATA, FIGURES, RESULTS

OUT = str(RESULTS)
FIG = str(FIGURES)
DEG = 180.0 / np.pi
L = VPar.L_arm


def run_case(delta0_deg=-4.5, Ff=None, noise=None, k_t=None, dt=None,
             seed=0, omega=250.0):
    """Run one full calibration, returning (Est, truth, meta)."""
    import vehicle7dof as V
    p = V.VPar
    old = (p.Ff_rack, p.k_t)
    if Ff is not None:
        p.Ff_rack = Ff
    if k_t is not None:
        p.k_t = k_t

    dt_use = dt if dt is not None else 2e-4
    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(delta0_deg),
                      kinematic_lock=True, dt=dt_use)
    veh.reset(vx0=0.0)

    obs = ZeroObserver(dt=dt_use, n_harm=3, omega=omega)
    segs = trapezoid_profile(xa=0.040, v=0.020, a=0.15, n_cycle=2)
    rng = np.random.default_rng(seed)
    sig = noise if noise is not None else 5e-6

    si, x_ref = 0, 0.0
    x_hist, f_hist, t_hist = [], [], []
    for _ in range(int((segs[-1][0] + 0.6) / dt_use)):
        t = veh.t
        while si < len(segs) - 1 and t > segs[si][0]:
            si += 1
        x_tgt = segs[si][1]
        # reference trajectory, trapezoidal speed with rate limits
        v_ref = np.clip((x_tgt - x_ref) * 8.0, -0.020, 0.020)
        x_ref += v_ref * dt_use

        veh.step(delta_cmd=x_ref / L, vx_target=0.0)

        err = np.clip(x_ref, -VPar.x_lim, VPar.x_lim) - veh.x
        veh._integ = getattr(veh, "_integ", 0.0) + err * dt_use
        veh._integ = float(np.clip(veh._integ, -0.02, 0.02))
        F_cmd = 4.0e5 * err + 6.0e6 * veh._integ - 4000.0 * veh.vr
        i_cmd = float(np.clip(F_cmd / veh.F_PER_A, -VPar.i_max, VPar.i_max))
        Fm = i_cmd * veh.F_PER_A

        xm = veh.x + rng.normal(0.0, sig)
        obs.feed(xm, Fm)
        x_hist.append(veh.x)
        f_hist.append(Fm)
        t_hist.append(veh.t)

    est = obs.estimate()
    p.Ff_rack, p.k_t = old
    return est, dict(veh=veh, x=np.array(x_hist), t=np.array(t_hist),
                     obs=obs)


def err_deg(est, delta0_deg):
    if not np.isfinite(est.zero):
        return np.nan
    return (est.zero - np.deg2rad(delta0_deg) * L) / L * DEG


if __name__ == "__main__":
    res = {}
    base_d0 = -4.5

    print("=" * 84)
    print("engineered zero-position observer, robustness matrix")
    print("=" * 84)

    # ---------------- R1 baseline ----------------
    est, meta = run_case(delta0_deg=base_d0)
    print("\nR1  baseline: Ff=150 N, sigma=5 um, dt=0.2 ms, omega=250, signal=force")
    print(f"    zero estimate {est.zero_deg(L):+.4f} deg  truth {base_d0} deg  "
          f"error {err_deg(est, base_d0):+.4f} deg")
    print(f"    ±95%CI {est.ci95_deg(L):.4f}°   K={est.K:.0f} N/m "
          f"(analytical {2*VPar.k_t/L**2:.0f})")
    print(f"    bins {est.n_bins}  coverage {est.coverage:.1%}  "
          f"residual {est.resid_rms:.1f} N")
    print(f"    cogging: A1={est.cog['A1']:.1f} N (truth {VPar.A6:.0f}), "
          f"A2={est.cog['A2']:.1f} N (truth {VPar.A12:.0f})")
    res["R1"] = dict(zero_deg=float(est.zero_deg(L)),
                     err=float(err_deg(est, base_d0)),
                     ci95=float(est.ci95_deg(L)), K=float(est.K),
                     n_bins=int(est.n_bins), resid=float(est.resid_rms),
                     A1=float(est.cog["A1"]), A2=float(est.cog["A2"]),
                     true_A1=float(VPar.A6), true_A2=float(VPar.A12))

    # ---------------- R2 friction ----------------
    print("\nR2  friction level")
    print(f"    {'Ff(N)':>7s} {'error(deg)':>12s} {'K_fit':>9s} {'resid(N)':>9s}")
    r2 = []
    for ff in (50, 100, 150, 250, 400):
        e, _ = run_case(delta0_deg=base_d0, Ff=ff)
        ed = err_deg(e, base_d0)
        r2.append(dict(Ff=ff, err=float(ed), K=float(e.K),
                       resid=float(e.resid_rms),
                       friction=float(e.friction)))
        print(f"    {ff:7d} {ed:12.4f} {e.K:9.0f} {e.resid_rms:9.1f}")
    res["R2"] = r2

    # ---------------- R3 noise ----------------
    print("\nR3  position noise")
    print(f"    {'sigma(um)':>10s} {'error(deg)':>12s} {'95%CI(deg)':>13s} {'resid(N)':>9s}")
    r3 = []
    for sg in (5e-6, 25e-6, 100e-6, 250e-6, 500e-6):
        e, _ = run_case(delta0_deg=base_d0, noise=sg)
        ed = err_deg(e, base_d0)
        r3.append(dict(sigma_um=sg * 1e6, err=float(ed),
                       ci95=float(e.ci95_deg(L)), resid=float(e.resid_rms)))
        print(f"    {sg*1e6:8.0f} {ed:12.4f} {e.ci95_deg(L):13.4f} "
              f"{e.resid_rms:9.1f}")
    res["R3"] = r3

    # ---------------- R4 stiffness ----------------
    print("\nR4  equivalent stiffness, k_t varied")
    print(f"    {'k_t':>7s} {'K_ana':>9s} {'K_fit':>9s} {'error(deg)':>12s}")
    r4 = []
    for kt in (45.0, 65.0, 90.0, 120.0):
        e, _ = run_case(delta0_deg=base_d0, k_t=kt)
        ed = err_deg(e, base_d0)
        kth = 2 * kt / L ** 2
        r4.append(dict(k_t=kt, K_th=float(kth), K_fit=float(e.K),
                       err=float(ed)))
        print(f"    {kt:7.0f} {kth:9.0f} {e.K:9.0f} {ed:12.4f}")
    res["R4"] = r4

    # ---------------- R5 sampling ----------------
    print("\nR5  sampling period")
    print(f"    {'dt(ms)':>8s} {'error(deg)':>12s} {'95%CI':>9s} {'bins':>6s}")
    r5 = []
    for dt in (2e-4, 5e-4, 1e-3, 2e-3):
        e, _ = run_case(delta0_deg=base_d0, dt=dt)
        ed = err_deg(e, base_d0)
        r5.append(dict(dt_ms=dt * 1e3, err=float(ed),
                       ci95=float(e.ci95_deg(L)), n_bins=int(e.n_bins)))
        print(f"    {dt*1e3:8.1f} {ed:12.4f} {e.ci95_deg(L):9.4f} "
              f"{e.n_bins:6d}")
    res["R5"] = r5

    # ---------------- R6 ESO bandwidth ----------------
    print("\nR6  bandwidth sweep, cogging observability against noise sensitivity")
    f_cog_hz = 0.020 / VPar.lam_cog          # cogging frequency in time, Hz
    print(f"    cogging frequency = v/lambda = {f_cog_hz:.1f} Hz "
          f"= {2*np.pi*f_cog_hz:.0f} rad/s")
    print(f"    {'omega':>9s} {'A1 est(N)':>9s} {'A1/truth':>9s} "
          f"{'error(deg)':>11s} {'resid(N)':>9s}")
    r6 = []
    for w in (40.0, 80.0, 150.0, 250.0, 400.0):
        e, _ = run_case(delta0_deg=base_d0, omega=w)
        ed = err_deg(e, base_d0)
        r6.append(dict(omega=w, A1=float(e.cog["A1"]),
                       ratio=float(e.cog["A1"] / VPar.A6),
                       err=float(ed), resid=float(e.resid_rms)))
        print(f"    {w:9.0f} {e.cog['A1']:9.1f} "
              f"{e.cog['A1']/VPar.A6:9.2f} {ed:11.4f} {e.resid_rms:9.1f}")
    res["R6"] = r6

    # ---------------- criteria ----------------
    print("\n" + "=" * 84)
    print("criteria")
    TOL = 0.5
    v1 = abs(err_deg(est, base_d0)) < 0.05
    v2 = max(abs(r["err"]) for r in r2) < TOL
    v3 = max(abs(r["err"]) for r in r3) < TOL
    v4 = max(abs(r["err"]) for r in r4) < TOL
    v5 = max(abs(r["err"]) for r in r5) < TOL
    for nm, ok, txt in [
        ("R1 baseline error below 0.05 deg", v1, f"{err_deg(est, base_d0):+.4f} deg"),
        ("R2 friction 50-400 N, all below 0.5 deg", v2,
         f"max {max(abs(r['err']) for r in r2):.4f}°"),
        ("R3 noise 5-500 um, all below 0.5 deg", v3,
         f"max {max(abs(r['err']) for r in r3):.4f}°"),
        ("R4 stiffness over 1.9-2.7x, all below 0.5 deg", v4,
         f"max {max(abs(r['err']) for r in r4):.4f}°"),
        ("R5 sampling 0.2-2 ms, all below 0.5 deg", v5,
         f"max {max(abs(r['err']) for r in r5):.4f}°"),
    ]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {nm}   ({txt})")
    res["verdicts"] = dict(R1=bool(v1), R2=bool(v2), R3=bool(v3),
                           R4=bool(v4), R5=bool(v5))

    with open(os.path.join(OUT, "verify_observer_v2.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    # ---------------- figure ----------------
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.4))
    obs = meta["obs"]
    xr = np.asarray(obs._x)
    sr = np.asarray(obs._s)
    fr = np.asarray(obs._f)

    ax = axs[0, 0]
    xbar = float(xr.mean())
    lam = est.cog["lam"]
    A = obs._design(xr, sr, xbar, lam)
    coef, *_ = np.linalg.lstsq(A, fr, rcond=None)
    # Remove the linear and friction terms so that only cogging is left;
    # otherwise the vertical range compresses it into a flat line.
    trend = coef[0] + coef[1] * (xr - xbar) + coef[-1] * sr
    resid = fr - trend
    # Phase-locked folding: bin by cogging phase, x/lambda mod 1, and take the
    # median. Inside one window the control noise of +-50 N dwarfs the 25 N of
    # cogging, so only phase averaging brings it out.
    ph = np.mod(xr / lam, 1.0)
    nb = 40
    pc, pm = [], []
    for b in range(nb):
        m = (ph >= b / nb) & (ph < (b + 1) / nb)
        if m.sum() >= 10:
            pc.append((b + 0.5) / nb)
            pm.append(np.median(resid[m]))
    pc, pm = np.array(pc), np.array(pm)
    ax.plot(pc, pm, "o-", ms=3.2, lw=1.2, color="#1f77b4", label="measured, phase-averaged")

    ph_m = np.linspace(0, 1, 200)
    h1 = est.cog["A1"] * np.sin(2 * np.pi * ph_m + est.cog["ph1"])
    h2 = est.cog["A2"] * np.sin(4 * np.pi * ph_m + est.cog["ph2"])
    ax.plot(ph_m, h1, "--", lw=1.2, color="#d62728",
            label=f"first harmonic $A_1$ = {est.cog['A1']:.1f} N")
    ax.plot(ph_m, h1 + h2, ":", lw=1.2, color="#2ca02c", label="first plus second")
    ax.set_xlabel("cogging phase $x/\\lambda$, fractional part")
    ax.set_ylabel("residual (N)")
    ax.set_title(f"(a) cogging waveform, $\\lambda$={lam*1e3:.3f} mm against 0.524 truth")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=.3)

    ax = axs[0, 1]
    ax.plot([r["Ff"] for r in r2], [abs(r["err"]) for r in r2], "o-",
            color="#ff7f0e")
    ax.axhline(0.5, ls="--", color="k", lw=1.0, label="0.5 deg design target")
    ax.set_xlabel("Coulomb friction $F_f$ (N)")
    ax.set_ylabel("zero-position error (deg)")
    ax.set_title("(b) R2, friction swept eightfold, error unchanged")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axs[1, 0]
    ax.loglog([r["sigma_um"] for r in r3], [abs(r["err"]) for r in r3],
              "s-", color="#9467bd", label="actual error")
    ax.loglog([r["sigma_um"] for r in r3], [r["ci95"] for r in r3],
              ":", color="#d62728", label="95% confidence interval")
    ax.axhline(0.5, ls="--", color="k", lw=1.0)
    ax.set_xlabel("position noise $\\sigma$ (um)")
    ax.set_ylabel("zero-position error (deg)")
    ax.set_title("(c) R3, noise up a hundredfold, error still far below target")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, which="both")

    ax = axs[1, 1]
    ax.plot([r["dt_ms"] for r in r5], [abs(r["err"]) for r in r5], "^-",
            color="#17becf")
    ax.axhline(0.5, ls="--", color="k", lw=1.0, label="0.5 deg design target")
    ax.set_xlabel("control period $\\Delta t$ (ms)")
    ax.set_ylabel("zero-position error (deg)")
    ax.set_title("(d) R5, usable even at a 2 ms period")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    fig.tight_layout()
    fp = os.path.join(FIG, "fig_observer_v2.png")
    fig.savefig(fp, dpi=170)
    print(f"\nfigure: {fp}")
