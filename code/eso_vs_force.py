# -*- coding: utf-8 -*-
"""Regress on the measured motor effort and on the ESO disturbance estimate on
the same simulated stream, and report the resulting zero-position error for each.

The manuscript compares these two constructions but the numbers it quotes are not
in any stored output, so the comparison is re-run here from the same code path
that produced the robustness matrix.
"""
import sys

import numpy as np

import vehicle7dof as V
from vehicle7dof import Vehicle7DOF, VPar
from zero_observer import ZeroObserver, trapezoid_profile

from paths import CODE, DATA, FIGURES, RESULTS

DEG = 180.0 / np.pi
L = VPar.L_arm
DT = 2e-4
DELTA0 = -4.5


def run(signal, omega=250.0, seed=0, ff=None, noise=5e-6):
    p = V.VPar
    old = (p.Ff_rack, p.k_t)
    if ff is not None:
        p.Ff_rack = ff
    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(DELTA0),
                      kinematic_lock=True, dt=DT)
    veh.reset(vx0=0.0)
    obs = ZeroObserver(dt=DT, n_harm=3, omega=omega, signal=signal)
    segs = trapezoid_profile(xa=0.040, v=0.020, a=0.15, n_cycle=2)
    rng = np.random.default_rng(seed)
    si, x_ref = 0, 0.0
    for _ in range(int((segs[-1][0] + 0.6) / DT)):
        t = veh.t
        while si < len(segs) - 1 and t > segs[si][0]:
            si += 1
        x_tgt = segs[si][1]
        v_ref = np.clip((x_tgt - x_ref) * 8.0, -0.020, 0.020)
        x_ref += v_ref * DT
        veh.step(delta_cmd=x_ref / L, vx_target=0.0)
        err = np.clip(x_ref, -VPar.x_lim, VPar.x_lim) - veh.x
        veh._integ = getattr(veh, "_integ", 0.0) + err * DT
        veh._integ = float(np.clip(veh._integ, -0.02, 0.02))
        F_cmd = 4.0e5 * err + 6.0e6 * veh._integ - 4000.0 * veh.vr
        i_cmd = float(np.clip(F_cmd / veh.F_PER_A, -VPar.i_max, VPar.i_max))
        Fm = i_cmd * veh.F_PER_A
        obs.feed(veh.x + rng.normal(0.0, noise), Fm)
    p.Ff_rack, p.k_t = old
    est = obs.estimate()
    if not np.isfinite(est.zero):
        return None
    return (est.zero - np.deg2rad(DELTA0) * L) / L * DEG, est.K, est.resid_rms


if __name__ == "__main__":
    import json
    sys.stdout.reconfigure(encoding="utf-8")
    out = []
    for sig in ("force", "eso"):
        for om in ((250.0,) if sig == "force" else (80.0, 250.0)):
            r = run(sig, omega=om)
            if r is None:
                print("%-6s omega=%5.0f -> estimate failed" % (sig, om))
                continue
            print("%-6s omega=%5.0f -> zero error %+.5f deg | K=%8.0f | resid %.1f N"
                  % (sig, om, r[0], r[1], r[2]))
            out.append({"signal": sig, "omega": om, "zero_err_deg": r[0],
                        "K": r[1], "resid_N": r[2], "delta0_deg": DELTA0,
                        "seed": 0, "dt_ms": DT * 1e3})
    json.dump(out, open(str(RESULTS / "eso_vs_force.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("written:", str(RESULTS / "eso_vs_force.json"))
