# -*- coding: utf-8 -*-
"""
The calibratable window for zero-position calibration: why it can only be
done at standstill or at very low speed

THE PHYSICS
While the vehicle rolls, the aligning torque is dominated by the tyre lateral force:
    F_rack = 2 * C_alpha * (t_p + t_m) * delta / L_arm
At standstill it is dominated by contact-patch torsion:
    F_rack = 2 * k_t * (delta - delta0) / L_arm

Two orders of magnitude apart. The largest motor force is
F_max = i_max * Kt * Gr / rp = 25 * 90 = 2250 N, so the angle it can drive to is:
        standstill: bounded by rack travel, and the whole 40 mm stroke is reachable
        rolling:    delta_max = F_max * L_arm / (2*C_alpha*(t_p+t_m))
             = 2250*0.089/(2*68324*0.08) = 0.0183 rad = 1.05 deg

That is 1.05 deg, or 1.6 mm of rack travel: too little to separate bins, so a
bidirectional sweep cannot be run at all.

THE PROBLEM SETTING IS FORCED BY PHYSICS
Calibration has to happen at standstill or at very low speed, below 0.2 m/s,
because that is where the motor can actually move the rack; and that is
precisely where K is smallest and the static zero-crossing method fails. It is
not one option among several, it is the only feasible operating point.

Usage: python verify_calib_window.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from vehicle7dof import Vehicle7DOF, VPar
from verify_zero_on_vehicle import (ESO3, scan_profile, estimate_static,
                                    estimate_bidir)

from paths import CODE, DATA, FIGURES, RESULTS

OUT = str(RESULTS)
FIG = str(FIGURES)
DEG = 180.0 / np.pi
L_WB = VPar.a + VPar.b
F_MAX = VPar.i_max * VPar.Kt * VPar.Gr / VPar.rp      # 2250 N
C_ALPHA = VPar.By * VPar.Cy * VPar.mu * (VPar.m * VPar.g * VPar.b / L_WB)


# ---------------- experiment A: the angle the motor can reach ----------------
def max_pushable_angle(vx, T=6.0):
    """Command far beyond the motor's capability and measure where the steady
    state settles."""
    veh = Vehicle7DOF(mode="sbw", kinematic_lock=True)
    veh.reset(vx0=vx)
    for _ in range(int(T / veh.dt)):
        veh.step(delta_cmd=0.45, vx_target=vx)   # 25.8 deg, deliberately excessive
    return abs(veh.delta)


def theory_max_angle(vx):
    if vx < VPar.v_roll:
        return VPar.x_lim / VPar.L_arm
    return F_MAX * VPar.L_arm / (2 * C_ALPHA * (VPar.t_p + VPar.t_m))


# ---------------- experiment B: full calibration inside the static window ----------------
def full_calibration(vx, delta0, seed=0):
    veh = Vehicle7DOF(mode="sbw", delta0=delta0, kinematic_lock=True)
    veh.reset(vx0=vx)
    dt = veh.dt
    segs = scan_profile(v_nom=0.020, xa=0.040)
    rng = np.random.default_rng(seed)
    eso = ESO3(M=VPar.M_rack, dt=dt, omega=80.0)
    log = {k: [] for k in ("t", "x", "v", "fh")}
    si, x_ref = 0, 0.0
    for _ in range(int((segs[-1][0] + 1.0) / dt)):
        t = veh.t
        while si < len(segs) - 1 and t > segs[si][0]:
            si += 1
        _, x_tgt, v_max = segs[si]
        x_ref += float(np.clip(x_tgt - x_ref, -v_max * dt, v_max * dt))
        veh.step(delta_cmd=x_ref / VPar.L_arm, vx_target=vx)
        err = np.clip(x_ref, -VPar.x_lim, VPar.x_lim) - veh.x
        veh._integ = getattr(veh, "_integ", 0.0) + err * dt
        veh._integ = float(np.clip(veh._integ, -0.02, 0.02))
        F_cmd = 4.0e5 * err + 6.0e6 * veh._integ - 4000.0 * veh.vr
        i_cmd = float(np.clip(F_cmd / veh.F_PER_A, -VPar.i_max, VPar.i_max))
        xm = veh.x + rng.normal(0.0, 5e-6)
        log["t"].append(veh.t)
        log["x"].append(veh.x)
        log["v"].append(veh.vr)
        log["fh"].append(eso.step(xm, i_cmd * veh.F_PER_A))
    log = {k: np.asarray(v) for k, v in log.items()}
    xs, _ = estimate_static(log)
    xb, ff, info = estimate_bidir(log)
    xt = delta0 * VPar.L_arm
    return dict(
        e_static=float((xs - xt) / VPar.L_arm * DEG) if np.isfinite(xs) else None,
        e_bidir=float((xb - xt) / VPar.L_arm * DEG) if np.isfinite(xb) else None,
        K_fit=float(info.get("K_fit", np.nan)) if info.get("ok") else None,
        n_bins=int(info.get("n_bins", 0)),
    )


if __name__ == "__main__":
    res = {}

    # ---- A ----
    speeds = [0.0, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    rowsA = []
    print("=" * 78)
    print("A  reachable road-wheel angle against speed")
    print("=" * 78)
    print(f"{'vx (m/s)':>10s} {'simulated':>12s} {'analytical':>12s}")
    print("-" * 78)
    for vx in speeds:
        a_sim = max_pushable_angle(vx) * DEG
        a_th = theory_max_angle(vx) * DEG
        rowsA.append(dict(vx=vx, a_sim=float(a_sim), a_theory=float(a_th)))
        print(f"{vx:10.2f} {a_sim:16.2f} {a_th:16.2f}")
    res["A"] = rowsA
    print(f"\nlargest motor force F_max = i_max*Kt*Gr/rp = {F_MAX:.0f} N")
    print(f"front-axle cornering stiffness C_alpha = {C_ALPHA:.0f} N/rad")
    print(f"rolling, reachable angle = {theory_max_angle(1.0)*DEG:.2f} deg "
          f"(= {theory_max_angle(1.0)*VPar.L_arm*1e3:.2f} mm of rack travel)")

    # ---- B ----
    print("\n" + "=" * 78)
    print("B  full calibration inside the static window, vx < 0.2")
    print("=" * 78)
    print(f"{'vx':>6s} {'true deg':>10s} {'static':>10s} {'bidir':>10s} "
          f"{'K_fit':>9s} {'bins':>6s}")
    print("-" * 78)
    rowsB = []
    for vx in (0.0, 0.1, 0.2):
        for d0_deg in (-4.5, 0.0, 3.7, 6.2):
            r = full_calibration(vx, np.deg2rad(d0_deg))
            rowd = dict(vx=vx, delta0_deg=d0_deg, **r)
            rowsB.append(rowd)
            s = f"{r['e_static']:+10.2f}" if r["e_static"] is not None else "       -"
            b = f"{r['e_bidir']:+10.2f}" if r["e_bidir"] is not None else "       -"
            k = f"{r['K_fit']:9.0f}" if r["K_fit"] else "        -"
            print(f"{vx:6.2f} {d0_deg:10.2f} {s} {b} {k} {r['n_bins']:6d}")
    res["B"] = rowsB

    ok = [r for r in rowsB if r["e_bidir"] is not None]
    bad = [r for r in rowsB if r["e_bidir"] is None]
    print(f"\noperating points where calibration completes: {len(ok)}/{len(rowsB)}")
    if ok:
        print(f"  worst bidirectional error {max(abs(r['e_bidir']) for r in ok):.3f} deg")
        print(f"  worst static error        {max(abs(r['e_static']) for r in ok):.2f} deg")
    if bad:
        print(f"  vx of the failing points: {sorted(set(r['vx'] for r in bad))}")

    with open(os.path.join(OUT, "verify_calib_window.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    # ---------------- figure ----------------
    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.4))

    ax = axs[0]
    v = [r["vx"] for r in rowsA]
    ax.semilogy(v, [r["a_sim"] for r in rowsA], "o-", color="#1f77b4",
                label="simulated reachable angle")
    ax.semilogy(v, [r["a_theory"] for r in rowsA], ":", color="#d62728",
                label="analytical bound")
    ax.axhline(0.5, ls="--", color="#7f7f7f", lw=1.0, label="stroke needed for 0.5 deg")
    ax.set_xlabel("vehicle speed $v_x$ (m/s)")
    ax.set_ylabel("reachable road-wheel angle (deg)")
    ax.set_title("(a) motor capability: about 1 deg while rolling")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, which="both")

    ax = axs[1]
    for vx, mk in ((0.0, "o"), (0.1, "s"), (0.2, "^")):
        sub = [r for r in rowsB if r["vx"] == vx and r["e_bidir"] is not None]
        if not sub:
            continue
        ax.plot([r["delta0_deg"] for r in sub],
                [abs(r["e_bidir"]) for r in sub], mk + "-",
                label=f"bidirectional, vx={vx}")
    sub0 = [r for r in rowsB if r["vx"] == 0.0]
    ax.plot([r["delta0_deg"] for r in sub0],
            [abs(r["e_static"]) for r in sub0], "x--", color="#d62728",
            label="static zero crossing, vx=0")
    ax.axhline(0.5, ls="--", color="k", lw=1.0, label="0.5 deg design target")
    ax.set_yscale("log")
    ax.set_xlabel("true zero position (deg)")
    ax.set_ylabel("absolute error (deg)")
    ax.set_title("(b) in the static window: static 3-7 deg, bidirectional below 0.1 deg")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=.3, which="both")

    fig.tight_layout()
    fpath = os.path.join(FIG, "fig_calib_window.png")
    fig.savefig(fpath, dpi=170)
    print(f"\nfigure: {fpath}")
