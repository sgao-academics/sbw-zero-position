# -*- coding: utf-8 -*-
"""Does the detent feedforward help, and at what fraction?

The law applies the identified detent at 62 % of its amplitude, and the reason
given in the code is that the observer recovers only about 62 % of the true
amplitude.  Neither number was ever tested in closed loop: the episodes that
support the law were all run with the feedforward switched off.  This driver
closes that gap.

Four strategies are compared while the driver ramps the reference at a set
speed, so that the rack traverses the detent rather than sitting on it:

    off    no detent term at all
    est    the identified amplitude applied at unity
    half   the identified amplitude applied at 0.62, i.e. what the code does
    true   the true amplitude at unity -- an oracle, the best any scaling of a
           correct amplitude could achieve

The metric is the amplitude of the steady-state error at the detent's spatial
frequency.  A residual detent force of R newtons pushes a position loop of
stiffness K by R/K, so the error at that one frequency measures the residual
directly and is not contaminated by the ramp's tracking lag, which sits at a
much lower frequency.

CAVEAT, and exp_ff_band.py is the experiment that found it: the band is taken
around the *nominal* detent frequency, which assumes the rack travels at the
commanded speed.  It does not -- at 55 mm/s it is still 1.8 deg/s behind -- and
the loop has a line of its own at 98 Hz that lands inside that band.  So the
numbers here are valid up to about 40 mm/s and meaningless above it; the
apparent convergence of every strategy on the no-feedforward value at 55 mm/s
is the estimator, not the feedforward.  Use exp_ff_band.py for anything above
40 mm/s.

Output: results/ff_gain.json
"""
import sys
import parallel  # noqa: F401,E402
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from paths import RESULTS
from vehicle7dof import Vehicle7DOF, VPar, VPar_

OUT = str(RESULTS)
DEG = 180.0 / np.pi
L = VPar_.L_arm
DELTA0_DEG = -4.5
X_TRUE = float(np.deg2rad(DELTA0_DEG) * L)
A6_TRUE = 25.0
LAM = VPar_.lam_cog
DT = 2e-4
FF_FRICTION = 0.85 * 177.0

D_DRV = (-4.5, 20.0)          # deg, driver intent ramp end points
SPEEDS = (4.0, 10.0, 20.0, 28.0, 40.0, 55.0)     # mm/s of rack travel
STRATEGIES = ("off", "est", "half", "true")


def recovery_table():
    """Amplitude the observer reports at each speed, as a fraction of truth."""
    with open(os.path.join(OUT, "detent_recovery.json"), encoding="utf-8") as f:
        d = json.load(f)
    tab = {round(r["key"] * 1e3, 1): r["recovery_pct"] / 100.0
           for r in d["by_speed"]}
    return tab


def amplitude(v_mm_s, strat, tab):
    """Detent amplitude and gain for a strategy at a given speed."""
    near = min(tab, key=lambda k: abs(k - v_mm_s))
    frac = tab[near]
    if strat == "off":
        return None, 0.0
    if strat == "true":
        return dict(lam=LAM, A1=A6_TRUE, ph1=0.0, A2=8.0, ph2=0.0), 1.0
    if strat == "est":
        return dict(lam=LAM, A1=frac * A6_TRUE, ph1=0.0, A2=0.0, ph2=0.0), 1.0
    if strat == "half":
        return dict(lam=LAM, A1=frac * A6_TRUE, ph1=0.0, A2=0.0, ph2=0.0), 0.62
    raise ValueError(strat)


def episode(job):
    v_mm_s, strat, tab = job
    p = copy.copy(VPar_)
    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(DELTA0_DEG), p=p, dt=DT)
    veh.reset(vx0=0.0)
    x0 = X_TRUE + np.deg2rad(D_DRV[0])
    veh.x = float(x0)
    veh.vr = 0.0
    veh.delta = float(x0 / L)

    cog, gain = amplitude(v_mm_s, strat, tab)
    from rtc_control import ReturnToCentre
    rtc = ReturnToCentre(zero=X_TRUE, sigma=3e-6, cog=cog, Ff_hat=FF_FRICTION,
                         L_arm=L, ff_gain=gain)

    span_deg = D_DRV[1] - D_DRV[0]
    span_m = np.deg2rad(span_deg) * L
    T = span_m / (v_mm_s * 1e-3)
    rate = span_deg / T                     # deg per second
    n = int(T / DT)
    t = np.arange(n) * DT
    d_drv = np.deg2rad(D_DRV[0] + rate * t)
    x_ref = X_TRUE + L * d_drv

    xs = np.empty(n)
    Fs = np.empty(n)
    for i in range(n):
        F = rtc(veh.x, veh.vr, float(d_drv[i]))
        veh.step(vx_target=0.0, F_extra=F, pos_ctrl=False)
        xs[i] = veh.x
        Fs[i] = veh.F_motor

    e = xs - x_ref
    # steady state: the second half of the ramp
    e_s = e[n // 2:]
    f_cog_hz = (v_mm_s * 1e-3) / LAM
    dt_s = DT
    spec = np.fft.rfft(e_s * np.hanning(len(e_s)))
    freqs = np.fft.rfftfreq(len(e_s), dt_s)
    band = (freqs > 0.8 * f_cog_hz) & (freqs < 1.2 * f_cog_hz)
    # single-sided amplitude against a Hann window: 2|X|/sum(w), sum(w)=0.5N
    amp = float(4.0 * np.max(np.abs(spec[band])) / len(e_s)) if band.any() else 0.0
    return dict(v_mm_s=float(v_mm_s), strategy=strat, T_s=float(T),
                n=int(n), f_cog_hz=float(f_cog_hz),
                amp_deg=float(amp / L * DEG),
                err_rms_deg=float(np.sqrt(np.mean(e_s ** 2)) / L * DEG),
                err_mean_deg=float(np.mean(e_s) / L * DEG),
                I_rms=float(np.sqrt(np.mean(Fs[n // 2:] ** 2))
                            / Vehicle7DOF.F_PER_A),
                I_pp=float((Fs[n // 2:].max() - Fs[n // 2:].min())
                           / Vehicle7DOF.F_PER_A))


def main():
    tab = recovery_table()
    print("recovery table, speed mm/s -> fraction of true amplitude:")
    for k in sorted(tab):
        print("   %5.1f  %.3f" % (k, tab[k]))

    jobs = [(v, s, tab) for v in SPEEDS for s in STRATEGIES]
    t0 = time.perf_counter()
    with Pool(parallel.NW) as pool:
        rows = pool.map(episode, jobs)
    rows.sort(key=lambda r: (r["v_mm_s"], STRATEGIES.index(r["strategy"])))
    wall = time.perf_counter() - t0

    print("\n--- detent feedforward in closed loop, %d runs, %.0f s ---"
          % (len(rows), wall))
    print("%6s %6s %10s %10s %9s %8s"
          % ("v mm/s", "strat", "amp deg", "err rms", "I rms A", "I pp A"))
    for r in rows:
        print("%6.0f %6s %10.5f %10.5f %9.3f %8.3f"
              % (r["v_mm_s"], r["strategy"], r["amp_deg"], r["err_rms_deg"],
                 r["I_rms"], r["I_pp"]))

    # which strategy wins at each speed, on the detent-frequency amplitude
    best = {}
    for v in SPEEDS:
        sel = [r for r in rows if r["v_mm_s"] == v]
        w = min(sel, key=lambda r: r["amp_deg"])
        ref = [r for r in sel if r["strategy"] == "off"][0]
        best["%.0f" % v] = dict(
            winner=w["strategy"], amp_deg=w["amp_deg"],
            off_amp_deg=ref["amp_deg"],
            reduction_vs_off=float(1 - w["amp_deg"] / max(ref["amp_deg"], 1e-12)))
    print("\nbest strategy per speed, by amplitude at the detent frequency:")
    for k, v in best.items():
        print("   %3s mm/s  %-5s  %.5f deg  (off %.5f, %.0f%% lower)"
              % (k, v["winner"], v["amp_deg"], v["off_amp_deg"],
                 100 * v["reduction_vs_off"]))

    out = dict(recovery_table=tab, rows=rows, best=best,
               wall_clock_s=float(wall),
               note="phases are taken as zero: the observer aligns the detent "
                    "to the estimated zero, so the residual is an amplitude "
                    "error rather than a phase error")
    p = os.path.join(OUT, "ff_gain.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
