# -*- coding: utf-8 -*-
"""Compare the batch and recursive observers on one identical data stream.

Two questions:
  1. does RLS reproduce the batch answer?  (accuracy)
  2. what does it cost per sample?          (feasibility)

Timing is measured on the same machine in the same process, so the ratio is
meaningful even though the absolute numbers are not portable.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from vehicle7dof import Vehicle7DOF, VPar
from zero_observer import ZeroObserver, trapezoid_profile
from zero_observer_rls import RLSZeroObserver

from paths import CODE, DATA, FIGURES, RESULTS

DEG = 180.0 / np.pi
L = VPar.L_arm


def collect(delta0_deg=-4.5, dt=2e-4, seed=0, noise=5e-6):
    """Run the platform once and record (x_meas, F_motor) at every step."""
    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(delta0_deg),
                      kinematic_lock=True, dt=dt)
    veh.reset(vx0=0.0)
    segs = trapezoid_profile(xa=0.040, v=0.020, a=0.15, n_cycle=2)
    rng = np.random.default_rng(seed)

    si, x_ref = 0, 0.0
    rec = []
    n = int((segs[-1][0] + 0.6) / dt)
    for _ in range(n):
        t = veh.t
        while si < len(segs) - 1 and t > segs[si][0]:
            si += 1
        v_ref = np.clip((segs[si][1] - x_ref) * 8.0, -0.020, 0.020)
        x_ref += v_ref * dt
        veh.step(delta_cmd=x_ref / L, vx_target=0.0)
        err = np.clip(x_ref, -VPar.x_lim, VPar.x_lim) - veh.x
        veh._integ = getattr(veh, "_integ", 0.0) + err * dt
        veh._integ = float(np.clip(veh._integ, -0.02, 0.02))
        F_cmd = 4.0e5 * err + 6.0e6 * veh._integ - 4000.0 * veh.vr
        i_cmd = float(np.clip(F_cmd / veh.F_PER_A, -VPar.i_max, VPar.i_max))
        Fm = i_cmd * veh.F_PER_A
        xm = veh.x + rng.normal(0.0, noise)
        rec.append((xm, Fm))
    return np.array(rec), n


def main():
    rec, n = collect()
    print(f"recorded {n} control steps ({n * 2e-4:.1f} s of data)")

    # ---- batch ---------------------------------------------------------
    obs_b = ZeroObserver(dt=2e-4, n_harm=3)
    t0 = time.perf_counter()
    for xm, Fm in rec:
        obs_b.feed(xm, Fm)
    t_feed_b = time.perf_counter() - t0
    t0 = time.perf_counter()
    eb = obs_b.estimate()
    t_est_b = time.perf_counter() - t0
    print(f"\nbatch : {obs_b.n_kept} samples kept")
    print(f"        feed total {t_feed_b*1e3:7.1f} ms "
          f"({t_feed_b/n*1e6:5.2f} us/step)")
    print(f"        estimate   {t_est_b*1e3:7.1f} ms  <-- the latency that")
    print(f"        has to disappear for a 5 kHz loop")

    # ---- recursive -----------------------------------------------------
    obs_r = RLSZeroObserver(dt=2e-4)
    t0 = time.perf_counter()
    for xm, Fm in rec:
        obs_r.feed(xm, Fm)
    t_feed_r = time.perf_counter() - t0
    t0 = time.perf_counter()
    er = obs_r.estimate()
    t_est_r = time.perf_counter() - t0
    print(f"\nRLS   : {obs_r.n_kept} samples kept")
    print(f"        feed total {t_feed_r*1e3:7.1f} ms "
          f"({t_feed_r/n*1e6:5.2f} us/step)")
    print(f"        estimate   {t_est_r*1e3:7.3f} ms  (just reads the state)")

    # ---- agreement -----------------------------------------------------
    print("\n" + "=" * 70)
    print(f"{'quantity':<16} {'batch':>14} {'RLS':>14} {'diff':>12}")
    print("-" * 70)
    rows = [
        ("zero (deg)", eb.zero / L * DEG, er.zero / L * DEG, 4),
        ("sigma (deg)", eb.sigma / L * DEG, er.sigma / L * DEG, 4),
        ("K (N/m)", eb.K, er.K, 0),
        ("lambda (mm)", eb.cog["lam"] * 1e3, er.cog["lam"] * 1e3, 5),
        ("A1 (N)", eb.cog["A1"], er.cog["A1"], 2),
        ("friction (N)", eb.friction, er.friction, 2),
    ]
    for name, a, b, nd in rows:
        print(f"{name:<16} {a:>14.{nd}f} {b:>14.{nd}f} {b-a:>+12.{nd}f}")

    # ---- verdict -------------------------------------------------------
    d_zero = abs(er.zero - eb.zero) / L * DEG
    d_K = abs(er.K - eb.K) / eb.K * 100
    budget = 5e-6 * 1 / 200.0        # 1 us of a 200 us control step, in fraction
    v1 = d_zero < 0.01
    v2 = d_K < 0.5
    v3 = t_est_r < 0.2e-3
    print("\ncriterion:")
    print(f"  [{'PASS' if v1 else 'FAIL'}] RLS against the batch zero position within 0.01 deg "
          f"(measured {d_zero:.5f})")
    print(f"  [{'PASS' if v2 else 'FAIL'}] RLS against the batch K within 0.5% "
          f"(measured {d_K:.4f}%)")
    print(f"  [{'PASS' if v3 else 'FAIL'}] RLS estimate() <0.2 ms "
          f"(measured {t_est_r*1e3:.4f} ms, batch {t_est_b*1e3:.1f} ms)")
    if t_est_b > 0:
        print(f"\n  latency reduction: {t_est_b/t_est_r:,.0f}x")
    print(f"  per-step feed cost: {t_feed_r/n*1e6:.2f} us "
          f"(batch {t_feed_b/n*1e6:.2f} us)")

    out = str(RESULTS / "observer_rls_results.json")
    import json
    json.dump(dict(
        n_steps=int(n),
        batch=dict(zero_deg=eb.zero / L * DEG, sigma_deg=eb.sigma / L * DEG,
                   K=eb.K, lam_mm=eb.cog["lam"] * 1e3, A1=eb.cog["A1"],
                   friction=eb.friction, t_estimate_ms=t_est_b * 1e3,
                   t_feed_ms=t_feed_b * 1e3),
        rls=dict(zero_deg=er.zero / L * DEG, sigma_deg=er.sigma / L * DEG,
                 K=er.K, lam_mm=er.cog["lam"] * 1e3, A1=er.cog["A1"],
                 friction=er.friction, t_estimate_ms=t_est_r * 1e3,
                 t_feed_ms=t_feed_r * 1e3),
        verdicts=dict(zero=bool(v1), K=bool(v2), latency=bool(v3)),
    ), open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nsaved", out)


if __name__ == "__main__":
    main()
