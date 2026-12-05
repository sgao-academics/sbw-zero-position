# -*- coding: utf-8 -*-
"""How far up in speed does the detent feedforward actually work?

exp_ff_gain.py measures the residual at the detent frequency by taking the peak
of the error spectrum inside a band around the nominal detent frequency.  That
is only valid while the rack travels at the commanded speed and while nothing
else oscillates nearby.  Above 40 mm/s neither holds, and the band test reports
a benefit of 1.00 -- no feedforward at all -- which is not what is happening.

Three questions, in order:

A. Does the true amplitude still remove the detent at 55 mm/s?
   Demodulate with the detent phase itself, phi = 2*pi*x/lam, where x is the
   rack position the plant actually integrated.  That phase is exact whatever
   the speed does, so it separates the detent from everything else.

B. Is the residual at 55 mm/s the detent at all?
   Switch the plant's detent off (A6 = A12 = 0) and repeat.  A residual that
   survives is not a detent and no feedforward could have removed it.

C. What is the oscillation that hides it?
   The detent is off here.  Scale the spring plateau F_max: a closed-loop mode
   moves, a fixed artefact does not.

Output: results/ff_band.json
"""
import sys
import parallel  # noqa: F401,E402
import copy
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import uniform_filter1d

from paths import RESULTS
from vehicle7dof import Vehicle7DOF, VPar, VPar_

OUT = str(RESULTS)
DEG = 180.0 / np.pi
L = VPar_.L_arm
LAM = VPar_.lam_cog
DT = 2e-4
DELTA0_DEG = -4.5
X_TRUE = float(np.deg2rad(DELTA0_DEG) * L)
A6, A12 = VPar_.A6, VPar_.A12
FF_FRICTION = 0.85 * 177.0
D_DRV = (-4.5, 20.0)

SPEEDS = (4.0, 10.0, 20.0, 28.0, 40.0, 55.0)
FMAX_SWEEP = (600.0, 1200.0, 2400.0, 4800.0)


def run(v_mm_s, feedforward=True, detent=True, f_max=1200.0, ff_hat=None):
    """One sweep of the rack across the detent, closed loop at f_max."""
    p = copy.copy(VPar_)
    if not detent:
        p.A6 = 0.0
        p.A12 = 0.0
    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(DELTA0_DEG), p=p, dt=DT)
    veh.reset(vx0=0.0)
    x0 = X_TRUE + np.deg2rad(D_DRV[0])
    veh.x, veh.vr, veh.delta = float(x0), 0.0, float(x0 / L)

    from rtc_control import ReturnToCentre
    cog = (dict(lam=LAM, A1=A6, ph1=0.0, A2=A12, ph2=0.0) if feedforward
           else None)
    rtc = ReturnToCentre(zero=X_TRUE, sigma=3e-6, cog=cog,
                         Ff_hat=FF_FRICTION if ff_hat is None else ff_hat,
                         F_max=f_max, L_arm=L, ff_gain=1.0)

    span_m = np.deg2rad(D_DRV[1] - D_DRV[0]) * L
    T = span_m / (v_mm_s * 1e-3)
    rate = (D_DRV[1] - D_DRV[0]) / T
    n = int(T / DT)
    t = np.arange(n) * DT
    d_drv = np.deg2rad(D_DRV[0] + rate * t)
    x_ref = X_TRUE + L * d_drv

    xs = np.empty(n)
    vs = np.empty(n)
    for i in range(n):
        F = rtc(veh.x, veh.vr, float(d_drv[i]))
        veh.step(vx_target=0.0, F_extra=F, pos_ctrl=False)
        xs[i] = veh.x
        vs[i] = veh.vr

    # the second half: the ramp has settled into whatever it is going to do
    s = n // 2
    xw, vw = xs[s:], vs[s:]
    e = (xw - x_ref[s:]) / L * DEG
    v_act = float(np.mean(vw)) * 1e3
    period = LAM / max(abs(v_act) * 1e-3, 1e-6) / DT

    # --- phase-locked demodulation at the detent phase ---
    phi = 2 * np.pi * (xw - xw[0]) / LAM
    # the error drifts while the loop catches up, and a monotone drift
    # correlates with the monotone detent phase; three periods of a centred
    # moving average remove the drift without touching the first harmonic
    win = int(round(3 * period))
    win = max(9, min(win, len(e) // 3))
    e_ac = e - uniform_filter1d(e, size=win, mode="nearest")
    h = win // 2
    ec, pc = e_ac[h:len(e) - h], phi[h:len(e) - h]
    pll = float(2 * np.abs(np.mean(ec * np.exp(-1j * pc))))

    # --- band test, the estimator used in exp_ff_gain.py ---
    ww = np.hanning(len(e))
    S = 4.0 * np.abs(np.fft.rfft(e * ww)) / len(e)
    fr = np.fft.rfftfreq(len(e), DT)
    f_nom = v_mm_s * 1e-3 / LAM
    band = (fr > f_nom * 0.8) & (fr < f_nom * 1.2)
    band_amp = float(S[band].max()) if band.any() else 0.0

    # --- the largest line between 40 Hz and 400 Hz ---
    hi = (fr > 40) & (fr < 400)
    peak_hz = float(fr[hi][np.argmax(S[hi])])
    peak_deg = float(S[hi].max()) if hi.any() else 0.0

    return dict(v_mm_s=float(v_mm_s), feedforward=bool(feedforward),
                detent=bool(detent), f_max=float(f_max),
                v_act_mm_s=v_act, f_act_hz=float(abs(v_act) * 1e-3 / LAM),
                f_nom_hz=float(f_nom),
                pll_deg=pll, band_deg=band_amp,
                peak_hz=peak_hz, peak_deg=peak_deg,
                err_rms_deg=float(np.sqrt(np.mean(e ** 2))),
                drift_deg_per_s=float(np.polyfit(np.arange(len(e)) * DT, e, 1)[0]),
                periods_in_window=float(abs(xw[-1] - xw[0]) / LAM))


def _a(job):
    return run(job[0], feedforward=job[1])


def _b(job):
    return run(job[0], feedforward=False, detent=job[1])


def _c(job):
    return run(55.0, feedforward=False, detent=False, f_max=job)


def main():
    t0 = time.perf_counter()
    with Pool(parallel.NW) as pool:
        rows_a = pool.map(_a, [(v, f) for v in SPEEDS for f in (False, True)])
        rows_b = pool.map(_b, [(v, d) for v in (20.0, 28.0, 40.0, 55.0)
                               for d in (True, False)])
        rows_c = pool.map(_c, FMAX_SWEEP)
    wall = time.perf_counter() - t0

    rows_a.sort(key=lambda r: (r["v_mm_s"], r["feedforward"]))
    rows_b.sort(key=lambda r: (r["v_mm_s"], not r["detent"]))
    rows_c.sort(key=lambda r: r["f_max"])

    print("\n--- A. the same residual, two estimators, %.0f s ---" % wall)
    print("%7s %9s %11s %11s %11s %9s"
          % ("v mm/s", "v actual", "band off", "band true", "pll off",
             "pll true"))
    gain = {}
    for v in SPEEDS:
        o = [r for r in rows_a if r["v_mm_s"] == v and not r["feedforward"]][0]
        t = [r for r in rows_a if r["v_mm_s"] == v and r["feedforward"]][0]
        g = dict(band=o["band_deg"] / max(t["band_deg"], 1e-12),
                 pll=o["pll_deg"] / max(t["pll_deg"], 1e-12),
                 band_off=o["band_deg"], band_true=t["band_deg"],
                 pll_off=o["pll_deg"], pll_true=t["pll_deg"])
        gain["%.0f" % v] = g
        print("%7.0f %9.1f %11.5f %11.5f %11.5f %11.5f"
              % (v, o["v_act_mm_s"], o["band_deg"], t["band_deg"],
                 o["pll_deg"], t["pll_deg"]))
    print("\n        %7s %10s %10s" % ("v", "band x", "phase x"))
    for k in sorted(gain, key=float):
        print("        %7s %10.1f %10.1f"
              % (k, gain[k]["band"], gain[k]["pll"]))

    print("\n--- B. is the residual a detent? ---")
    print("%7s %6s %11s %11s %10s"
          % ("v mm/s", "detent", "band deg", "peak Hz", "rms deg"))
    for r in rows_b:
        print("%7.0f %6s %11.5f %11.1f %10.4f"
              % (r["v_mm_s"], "on" if r["detent"] else "off",
                 r["band_deg"], r["peak_hz"], r["err_rms_deg"]))

    print("\n--- C. what sets the peak? spring plateau at 55 mm/s, detent off ---")
    print("%8s %11s %10s %11s"
          % ("F_max", "k = F/dsat", "peak Hz", "sqrt(k/m) Hz"))
    for r in rows_c:
        k = r["f_max"] / 3e-3
        print("%8.0f %11.2e %10.1f %11.1f"
              % (r["f_max"], k, r["peak_hz"],
                 np.sqrt(k / VPar_.M_rack) / (2 * np.pi)))

    out = dict(gain=gain, a=rows_a, b=rows_b, c=rows_c,
               wall_clock_s=float(wall),
               note="A: identical plant, the true detent amplitude applied at "
                    "unity; the band estimator is the one used in ff_gain.json "
                    "and fails above 40 mm/s because the closed loop has its "
                    "own line inside that band. B: the plant's detent switched "
                    "off, so nothing survives except what the loop generates. "
                    "C: the spring plateau scaled with the detent off; the "
                    "line moves with sqrt(k), so it is a closed-loop mode.")
    p = os.path.join(OUT, "ff_band.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print("\nsaved", p)


if __name__ == "__main__":
    main()
