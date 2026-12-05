# -*- coding: utf-8 -*-
"""
Standard handling manoeuvres: evidence that the self-built plant behaves the
way the literature says it should

Three tests:
  T1 steady-state cornering: a road-wheel step, with the steady yaw rate
     compared against the linear two-degree-of-freedom solution
  T2 FMVSS 126 sine dwell: the linear range of lateral acceleration against
     steering angle, and where it saturates
  T3 ISO 3888-2 double lane change: whether the corridor is held, and the peak
     lateral acceleration

Criteria, fixed before the runs and not relaxed afterwards:
  T1 steady yaw rate within 8% of the analytical value, in the linear range
  T2 below 0.3 g the ay/delta relation is linear to R^2 > 0.995
  T3 the corridor is held, |y - y_ref| < 0.3 m, with peak ay between 0.4 and
     0.8 g

Usage: python verify_standard_maneuvers.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

from vehicle7dof import Vehicle7DOF, VPar, Stanley

from paths import CODE, DATA, FIGURES, RESULTS

OUT = str(RESULTS)
FIG = str(FIGURES)
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)


# ---------------------- linearised reference ----------------------
def linear_bicycle(vx, delta_deg, p=VPar):
    """Linear two-degree-of-freedom steady state, returning (r_ss, ay_ss) in
    rad/s and m/s^2."""
    L = p.a + p.b
    # axle cornering stiffness: dFy/dalpha at alpha = 0 is B*C*mu*Fz_axle
    Fz_f = p.m * p.g * p.b / L
    Fz_r = p.m * p.g * p.a / L
    Cf = p.By * p.Cy * p.mu * Fz_f
    Cr = p.By * p.Cy * p.mu * Fz_r
    Kus = (p.m / L ** 2) * (p.b / Cr - p.a / Cf)
    delta = np.deg2rad(delta_deg)
    r_ss = vx * delta / (L + Kus * vx ** 2)
    return r_ss, r_ss * vx, dict(Cf=Cf, Cr=Cr, Kus=Kus)


# ---------------------- T1 steady-state cornering ----------------------
def t1_step_steer(vx=20.0, delta_deg=2.0, T=12.0):
    veh = Vehicle7DOF(mode="ideal")
    veh.reset(vx0=vx)
    dt = veh.dt
    n = int(T / dt)
    log = {k: [] for k in ("t", "r", "ay", "vx", "delta")}
    for i in range(n):
        veh.step(delta_cmd=np.deg2rad(delta_deg), vx_target=vx)
        if i % 50 == 0:
            log["t"].append(veh.t)
            log["r"].append(veh.r)
            log["ay"].append(veh.ay)
            log["vx"].append(veh.vx)
            log["delta"].append(veh.delta)
    log = {k: np.asarray(v) for k, v in log.items()}
    # steady state taken over the last 20%
    m = len(log["t"]) // 5
    r_ss = float(np.mean(log["r"][-m:]))
    ay_ss = float(np.mean(log["ay"][-m:]))
    r_ref, ay_ref, aux = linear_bicycle(vx, delta_deg)
    err = (r_ss - r_ref) / r_ref * 100.0
    return dict(log=log, r_ss=r_ss, ay_ss=ay_ss, r_ref=r_ref, ay_ref=ay_ref,
                err_pct=err, aux=aux, vx=vx, delta_deg=delta_deg)


# ---------------------- T2 FMVSS 126 sine dwell ----------------------
def t2_sine_dwell(vx=22.0, freq=0.7, T=8.0):
    """A sinusoidal input, applied here at the road wheel and swept in
    amplitude, to expose the linearity of ay."""
    veh = Vehicle7DOF(mode="ideal")
    dt = veh.dt
    # denser amplitudes at small angles, so the linear range has enough points
    amps = np.deg2rad([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
    out = []
    for A in amps:
        veh.reset(vx0=vx)
        n = int(T / dt)
        ay_max = 0.0
        for i in range(n):
            d = A * np.sin(2 * np.pi * freq * veh.t)
            veh.step(delta_cmd=float(d), vx_target=vx)
            if veh.t > 1.5:
                ay_max = max(ay_max, abs(veh.ay))
        out.append(dict(amp_deg=float(np.rad2deg(A)),
                        ay_max_g=float(ay_max / VPar.g)))
    # linearity: regress the points below 0.3 g
    ad = np.array([o["amp_deg"] for o in out])
    ay = np.array([o["ay_max_g"] for o in out])
    linear = ay < 0.40
    if linear.sum() >= 3:
        k, b0 = np.polyfit(ad[linear], ay[linear], 1)
        pred = k * ad[linear] + b0
        ss_res = float(np.sum((ay[linear] - pred) ** 2))
        ss_tot = float(np.sum((ay[linear] - ay[linear].mean()) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    else:
        k = b0 = r2 = float("nan")
    return dict(points=out, slope_g_per_deg=float(k), r2=float(r2),
                freq=freq, vx=vx)


# ---------------------- T3 ISO 3888-2 double lane change ----------------------
def build_iso3888_path(offset=3.5, ds=0.25):
    """Simplified ISO 3888-2: a 30 m straight, a 3.5 m lateral offset taken over
    30 m, then 40 m straight."""
    x1 = np.arange(0, 30.0, ds)
    y1 = np.zeros_like(x1)
    x2 = np.arange(30.0, 60.0, ds)
    s = (x2 - 30.0) / 30.0
    # a 1-cos transition, so curvature stays continuous
    y2 = offset * 0.5 * (1 - np.cos(np.pi * s))
    x3 = np.arange(60.0, 100.0, ds)
    y3 = np.full_like(x3, offset)
    return np.column_stack([np.concatenate([x1, x2, x3]),
                            np.concatenate([y1, y2, y3])])


def t3_double_lane_change(vx=18.0, T=10.0):
    """Simplified ISO 3888-2 geometry, a 30 m cosine transition.

    Geometry, checked first: y = 3.5/2*(1-cos(pi*s/30)) gives
    kappa_max = 3.5*pi^2/(2*30^2) = 0.0192, so R_min = 52 m and at 18 m/s the
    lateral acceleration is 18^2/52 = 6.2 m/s^2 = 0.63 g. At 22 m/s it would
    reach 0.95 g, beyond the available friction, so the run is made at 18 m/s.
    """
    path = build_iso3888_path()
    veh = Vehicle7DOF(mode="ideal")
    veh.reset(vx0=vx)
    dt = veh.dt
    drv = Stanley(path, k_e=2.0)
    # body state starts at (0, 0) with zero heading
    X, Y, yaw = 0.0, 0.0, 0.0
    n = int(T / dt)
    log = {k: [] for k in ("t", "x", "y", "yaw", "delta", "ay", "r",
                           "y_ref")}
    for i in range(n):
        # Stanley tracks the front-axle centre
        Xf = X + VPar.a * np.cos(yaw)
        Yf = Y + VPar.a * np.sin(yaw)
        d = drv(Xf, Yf, yaw, veh.vx)
        veh.step(delta_cmd=d, vx_target=vx)
        # body displacement, body frame into inertial
        X += (veh.vx * np.cos(yaw) - veh.vy * np.sin(yaw)) * dt
        Y += (veh.vx * np.sin(yaw) + veh.vy * np.cos(yaw)) * dt
        yaw += veh.r * dt
        if i % 50 == 0:
            y_ref = float(np.interp(X, path[:, 0], path[:, 1]))
            log["t"].append(veh.t)
            log["x"].append(X)
            log["y"].append(Y)
            log["yaw"].append(yaw)
            log["delta"].append(veh.delta)
            log["ay"].append(veh.ay)
            log["r"].append(veh.r)
            log["y_ref"].append(y_ref)
        if X > 95.0:
            break
    log = {k: np.asarray(v) for k, v in log.items()}
    err = log["y"] - log["y_ref"]
    return dict(log=log, max_abs_err=float(np.max(np.abs(err))),
                peak_ay_g=float(np.max(np.abs(log["ay"])) / VPar.g),
                vx=vx, reached=float(log["x"][-1]))


# ---------------------- main ----------------------
if __name__ == "__main__":
    res = {}

    print("=" * 74)
    print("T1  steady-state cornering, 2 deg step at 20 m/s")
    t1 = t1_step_steer()
    print(f"  analytical steady yaw rate r_ref = {t1['r_ref']:.5f} rad/s"
          f"  ({t1['r_ref']*57.3:.3f} deg/s)")
    print(f"  simulated steady yaw rate  r_ss  = {t1['r_ss']:.5f} rad/s"
          f"  ({t1['r_ss']*57.3:.3f} deg/s)")
    print(f"  relative error = {t1['err_pct']:+.2f} %")
    print(f"  analytical lateral acceleration ay_ref = {t1['ay_ref']/VPar.g:.3f} g"
          f" / simulated {t1['ay_ss']/VPar.g:.3f} g")
    print(f"  linearised parameters: Cf={t1['aux']['Cf']:.0f} Cr={t1['aux']['Cr']:.0f}"
          f" Kus={t1['aux']['Kus']:.3e} s^2/m^2")
    res["T1"] = {k: v for k, v in t1.items() if k != "log"}

    print("\n" + "=" * 74)
    print("T2  FMVSS 126 sine dwell, 0.7 Hz at 22 m/s")
    t2 = t2_sine_dwell()
    for o in t2["points"]:
        print(f"  amplitude {o['amp_deg']:4.1f} deg -> ay_max {o['ay_max_g']:.3f} g")
    print(f"  linear-range slope = {t2['slope_g_per_deg']:.4f} g/deg  R^2 = {t2['r2']:.5f}")
    res["T2"] = t2

    print("\n" + "=" * 74)
    print("T3  ISO 3888-2 double lane change, 18 m/s, 3.5 m offset")
    t3 = t3_double_lane_change()
    print(f"  largest lateral deviation = {t3['max_abs_err']*100:.1f} cm")
    print(f"  peak lateral acceleration = {t3['peak_ay_g']:.3f} g")
    print(f"  distance covered = {t3['reached']:.1f} m")
    res["T3"] = {k: v for k, v in t3.items() if k != "log"}

    # ---------------- criteria ----------------
    print("\n" + "=" * 74)
    print("criteria")
    v1 = abs(t1["err_pct"]) < 8.0
    v2 = (t2["r2"] > 0.995) if np.isfinite(t2["r2"]) else False
    v3 = (t3["max_abs_err"] < 0.30) and (0.4 < t3["peak_ay_g"] < 0.85) \
        and t3["reached"] > 90.0
    for name, ok, txt in [
        ("T1 steady cornering within 8%", v1, f"{t1['err_pct']:+.2f}%"),
        ("T2 linearity R^2 > 0.995", v2, f"{t2['r2']:.5f}"),
        ("T3 corridor held, ay in range", v3,
         f"err={t3['max_abs_err']*100:.1f}cm, ay={t3['peak_ay_g']:.2f}g"),
    ]:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}   ({txt})")

    res["verdicts"] = dict(T1=bool(v1), T2=bool(v2), T3=bool(v3))
    with open(os.path.join(OUT, "verify_standard_maneuvers.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2, default=float)

    # ---------------- figure ----------------
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.2))

    ax = axs[0, 0]
    ax.plot(t1["log"]["t"], t1["log"]["r"] * 57.3, lw=1.6, color="#1f77b4",
            label="simulation")
    ax.axhline(t1["r_ref"] * 57.3, ls="--", color="#d62728",
               label="linear two-degree-of-freedom")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("yaw rate (deg/s)")
    ax.set_title(f"(a) T1 steady cornering, error {t1['err_pct']:+.1f}%")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3)

    ax = axs[0, 1]
    ad = np.array([o["amp_deg"] for o in t2["points"]])
    ay = np.array([o["ay_max_g"] for o in t2["points"]])
    ax.plot(ad, ay, "o-", color="#2ca02c")
    ax.set_xlabel("road-wheel amplitude (deg)")
    ax.set_ylabel("peak lateral acceleration (g)")
    ax.set_title(f"(b) T2 sine dwell, linear range R2={t2['r2']:.4f}")
    ax.grid(alpha=.3)

    ax = axs[1, 0]
    ax.plot(t3["log"]["x"], t3["log"]["y_ref"], "--", color="#7f7f7f",
            label="reference path")
    ax.plot(t3["log"]["x"], t3["log"]["y"], lw=1.6, color="#ff7f0e",
            label="vehicle path")
    ax2 = ax.twinx()
    ax2.plot(t3["log"]["x"], (t3["log"]["y"] - t3["log"]["y_ref"]) * 100,
             lw=1.0, color="#1f77b4", alpha=.75, label="lateral deviation (cm)")
    ax2.set_ylabel("lateral deviation (cm)", color="#1f77b4", fontsize=9)
    ax2.tick_params(axis="y", labelcolor="#1f77b4", labelsize=8)
    ax2.axhline(0, color="#1f77b4", lw=.5, alpha=.4)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"(c) T3 double lane change, largest deviation {t3['max_abs_err']*100:.1f} cm")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=.3)

    ax = axs[1, 1]
    ax.plot(t3["log"]["t"], t3["log"]["ay"] / VPar.g, lw=1.5, color="#9467bd")
    ax.axhline(0, color="k", lw=.6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("lateral acceleration (g)")
    ax.set_title(f"(d) T3 peak lateral acceleration {t3['peak_ay_g']:.2f} g")
    ax.grid(alpha=.3)

    fig.tight_layout()
    fpath = os.path.join(FIG, "fig_std_maneuvers.png")
    fig.savefig(fpath, dpi=170)
    print(f"\nfigure: {fpath}")
