# -*- coding: utf-8 -*-
"""
Re-testing the zero-position observer on the full vehicle: does the single-axis
probe survive at vehicle level?

The quality gate between a probe and a paper:
  probe, mvp_zero_observer.py: the rack stiffness K is a hard-coded constant
  vehicle, vehicle7dof.py:     K_eff follows from the contact-patch torsional
                               stiffness times 2/L_arm^2, and the rack feels
                               the motor, cogging, friction and the aligning
                               torque at the same time

If the bidirectional decomposition still holds the error below 0.5 deg at
vehicle level while the static zero crossing stays above 3 deg, the argument
stands. If it does not, the probe was tuned rather than found, and the whole
thing has to be revisited.

Setting: stationary vehicle, vx = 0, SBW mode, rack swept both ways at
constant speed over +-40 mm.
Usage: python verify_zero_on_vehicle.py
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

from paths import CODE, DATA, FIGURES, RESULTS

OUT = str(RESULTS)
FIG = str(FIGURES)
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
DEG = 180.0 / np.pi


class ESO3:
    """Third-order linear ESO, parameterised for the full vehicle model.

    Rack equation: M*x'' = Fm + f_total, with
      f_total = -f_cog(x) - B*v + K_eff*(x - x0), all of it into total disturbance.
    Only the exactly known Fm and M are used; K_eff is never written into the
    model.
    """

    def __init__(self, M, dt, omega=80.0, f_max=1500.0):
        self.M = M
        self.dt = dt
        self.b1 = 3 * omega
        self.b2 = 3 * omega ** 2
        self.b3 = omega ** 3
        self.f_max = f_max
        self.z_max = 300.0
        self.reset()

    def reset(self, x0=0.0):
        self.xh = x0
        self.vh = 0.0
        self.zh = 0.0

    def step(self, xm, Fm):
        e = xm - self.xh
        self.xh += self.dt * (self.vh + self.b1 * e)
        self.vh += self.dt * (self.zh + Fm / self.M + self.b2 * e)
        self.zh = float(np.clip(self.zh + self.dt * (self.b3 * e),
                                -self.z_max, self.z_max))
        return self.f_hat()

    def f_hat(self):
        return float(np.clip(-self.M * self.zh, -self.f_max, self.f_max))


# ---------------------- bidirectional sweep ----------------------
def scan_profile(v_nom=0.020, xa=0.040, n_cycle=2, t_hold=0.6):
    """Build the rack command sequence as (t_end, x_target, v_max)."""
    segs = [(t_hold, 0.0, v_nom)]
    t = t_hold
    for _ in range(n_cycle):
        for tgt in (xa, -xa):
            dur = abs(tgt - segs[-1][1]) / v_nom + 0.35
            t += dur
            segs.append((t, tgt, v_nom))
    segs.append((t + 0.6, 0.0, v_nom))
    return segs


def run_scan(delta0=0.0, v_nom=0.020, xa=0.040, T_extra=1.0, seed=0):
    """Run the stationary sweep on the vehicle, returning a log."""
    veh = Vehicle7DOF(mode="sbw", delta0=delta0)
    veh.reset(vx0=0.0)
    dt = veh.dt
    segs = scan_profile(v_nom=v_nom, xa=xa)
    T_end = segs[-1][0] + T_extra
    rng = np.random.default_rng(seed)

    eso = ESO3(M=VPar.M_rack, dt=dt, omega=80.0)

    log = {k: [] for k in ("t", "x", "v", "Fm", "fh", "x_cmd")}
    si = 0
    x_ref = 0.0
    n = int(T_end / dt)
    for i in range(n):
        t = veh.t
        while si < len(segs) - 1 and t > segs[si][0]:
            si += 1
        t_end, x_tgt, v_max = segs[si]
        dx = x_tgt - x_ref
        step = v_max * dt
        x_ref += float(np.clip(dx, -step, step))

        # command the rack position directly, bypassing the delta conversion
        delta_cmd = x_ref / VPar.L_arm
        veh.step(delta_cmd=delta_cmd, vx_target=0.0)

        # Motor force is current times F_PER_A. The model already computes it,
        # so the same control law is repeated here in PD form to recover Fm.
        err = np.clip(x_ref, -VPar.x_lim, VPar.x_lim) - veh.x
        veh._integ = getattr(veh, "_integ", 0.0) + err * dt
        veh._integ = float(np.clip(veh._integ, -0.02, 0.02))
        F_cmd = 4.0e5 * err + 6.0e6 * veh._integ - 4000.0 * veh.vr
        i_cmd = float(np.clip(F_cmd / veh.F_PER_A, -VPar.i_max, VPar.i_max))
        Fm = i_cmd * veh.F_PER_A

        xm = veh.x + rng.normal(0.0, 5e-6)     # position measurement noise
        fh = eso.step(xm, Fm)

        log["t"].append(veh.t)
        log["x"].append(veh.x)
        log["v"].append(veh.vr)
        log["Fm"].append(Fm)
        log["fh"].append(fh)
        log["x_cmd"].append(x_ref)

    return {k: np.asarray(v) for k, v in log.items()}, veh


# ---------------------- two estimators ----------------------
def estimate_static(log, direction=+1, v_min=0.008, smooth_n=41):
    """Static zero crossing, the way it is actually used: sweep once and find
    where f_hat crosses zero.

    Important: the crossings must not be averaged. The cogging period is only
    0.52 mm, so an 80 mm sweep contains some 150 crossings, and their mean is
    forced back to the centre of the range; that is an implementation error, not
    a property of the method. The method as used is: sweep once, take the one
    crossing.
    """
    x, v, fh = log["x"], log["v"], log["fh"]
    keep = (v * direction) > v_min
    if keep.sum() < 200:
        return np.nan, dict(ok=False, n=int(keep.sum()))
    xs, fs = x[keep], fh[keep]

    # The high-frequency part of cogging creates spurious crossings, so a moving
    # average is applied first, equivalent to a low-pass with a window shorter
    # than three cogging periods.
    if len(fs) > smooth_n:
        k = np.ones(smooth_n) / smooth_n
        fs = np.convolve(fs, k, mode="same")

    neg = fs < 0
    cross = np.where(np.diff(neg.astype(int)) != 0)[0]
    if len(cross) == 0:
        return np.nan, dict(ok=False, n_cross=0)
    # take the crossing nearest mid-stroke, away from the end transients
    xc = xs.mean()
    best = min(cross, key=lambda c: abs(xs[c] - xc))
    f1, f2 = fs[best], fs[best + 1]
    if f2 == f1:
        return np.nan, dict(ok=False, n_cross=len(cross))
    frac = -f1 / (f2 - f1)
    xz = xs[best] + frac * (xs[best + 1] - xs[best])
    return float(xz), dict(ok=True, n_cross=len(cross))


def estimate_bidir(log, bin_w=0.001, v_min=0.008, acc_max=40.0):
    """Bidirectional decomposition: average the forward and reverse f_hat at
    each position, fit a line, and read the zero."""
    x, v, fh, t = log["x"], log["v"], log["fh"], log["t"]
    acc = np.gradient(v, t[1] - t[0]) if len(t) > 2 else np.zeros_like(v)
    keep = (np.abs(v) > v_min) & (np.abs(fh) < 0.90 * 1500.0) \
        & (np.abs(acc) < acc_max)
    xs, vs, fs = x[keep], v[keep], fh[keep]
    if len(xs) < 300:
        return np.nan, np.nan, dict(ok=False, n=len(xs))

    edges = np.arange(-0.045, 0.0451, bin_w)
    centers, dmid, fric = [], [], []
    for b in range(len(edges) - 1):
        m = (xs >= edges[b]) & (xs < edges[b + 1])
        if m.sum() < 5:
            continue
        mr = m & (vs > 0)
        ml = m & (vs < 0)
        if mr.sum() < 3 or ml.sum() < 3:
            continue
        fr, fl = np.median(fs[mr]), np.median(fs[ml])
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        dmid.append(0.5 * (fr + fl))
        fric.append(0.5 * (fr - fl))

    if len(centers) < 10:
        return np.nan, np.nan, dict(ok=False, n_bins=len(centers))

    centers = np.asarray(centers)
    dmid = np.asarray(dmid)
    xbar = float(centers.mean())
    cc = centers - xbar
    slope, intercept = np.polyfit(cc, dmid, 1)
    # The intercept belongs to x = xbar, so xbar has to be added back.
    x0 = xbar - intercept / slope if abs(slope) > 1e-3 else np.nan
    resid = dmid - np.polyval([slope, intercept], cc)
    return (float(x0), float(np.mean(fric)),
            dict(ok=True, n_bins=len(centers), K_fit=float(slope),
                 resid_rms=float(np.sqrt(np.mean(resid ** 2))),
                 centers=centers, dmid=dmid))


# ---------------------- main ----------------------
if __name__ == "__main__":
    res = {}
    cases = [
        ("zero 0", 0.0),
        ("zero -4.5 deg", np.deg2rad(-4.5)),
        ("zero +3.7 deg", np.deg2rad(3.7)),
        ("zero +6.2 deg", np.deg2rad(6.2)),
    ]
    print("=" * 78)
    print("zero observation on the vehicle: stationary, SBW mode, both directions over 40 mm at 20 mm/s")
    print("=" * 78)
    print(f"{'case':16s} {'truth':>8s} {'static':>10s} {'bidir':>10s} "
          f"{'K_fit':>10s} {'K_eff ana':>10s}")
    print("-" * 78)

    K_eff = 2 * VPar.k_t / VPar.L_arm ** 2
    rows = []
    for name, d0 in cases:
        log, veh = run_scan(delta0=d0)
        x_true = d0 * VPar.L_arm
        xs, info_s = estimate_static(log)
        xb, ff, info_b = estimate_bidir(log)
        e_s = (xs - x_true) / VPar.L_arm * DEG if np.isfinite(xs) else np.nan
        e_b = (xb - x_true) / VPar.L_arm * DEG if np.isfinite(xb) else np.nan
        kfit = info_b.get("K_fit", np.nan) if info_b.get("ok") else np.nan
        print(f"{name:12s} {d0*DEG:8.2f} {e_s:10.3f} {e_b:10.3f} "
              f"{kfit:10.0f} {K_eff:10.0f}")
        rows.append(dict(case=name, delta0_deg=float(d0 * DEG),
                         e_static_deg=float(e_s), e_bidir_deg=float(e_b),
                         K_fit=float(kfit), K_eff=float(K_eff),
                         resid_rms=float(info_b.get("resid_rms", np.nan)),
                         n_bins=int(info_b.get("n_bins", 0))))
        if name == "zero -4.5 deg":
            res["plot"] = dict(log=log, centers=info_b.get("centers"),
                               dmid=info_b.get("dmid"), x_true=x_true,
                               x_static=xs, x_bidir=xb)

    print("-" * 78)
    # At a true zero of 0 the static method is accurate by construction, so that
    # case is left out of the failure test.
    e_s_nz = [abs(r["e_static_deg"]) for r in rows
              if abs(r["delta0_deg"]) > 1.0]
    e_b_all = [abs(r["e_bidir_deg"]) for r in rows]
    kf_all = [r["K_fit"] for r in rows]
    print(f"static zero crossing, worst error {max(e_s_nz):.2f} deg, non-zero cases only")
    print(f"bidirectional,       worst error {max(e_b_all):.3f} deg")
    print(f"analytical K_eff = 2*k_t/L_arm^2 = {K_eff:.0f} N/m")

    # criterion 0, physical sanity: the fitted stiffness must be positive and of
    # the right order
    v0 = all(k > 0 for k in kf_all) and \
        abs(np.mean(kf_all) - K_eff) / K_eff < 0.10
    v1 = min(e_s_nz) > 3.0
    v2 = max(e_b_all) < 0.5
    print(f"\ncriteria:")
    print(f"  [{'PASS' if v0 else 'FAIL'}] fitted stiffness positive and within 10%"
          f"  (mean {np.mean(kf_all):.0f} against {K_eff:.0f})")
    print(f"  [{'PASS' if v1 else 'FAIL'}] static method above 3 deg on every non-zero case")
    print(f"  [{'PASS' if v2 else 'FAIL'}] bidirectional below 0.5 deg everywhere")
    res["rows"] = rows
    res["verdicts"] = dict(K_sign=bool(v0), static_fails=bool(v1),
                           bidir_ok=bool(v2), K_eff=float(K_eff))

    with open(os.path.join(OUT, "verify_zero_on_vehicle.json"), "w",
              encoding="utf-8") as f:
        json.dump({k: v for k, v in res.items() if k != "plot"},
                  f, ensure_ascii=False, indent=2)

    # ---------------- figure ----------------
    p = res.get("plot")
    if p:
        lg = p["log"]
        fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.4))

        ax = axs[0]
        ax.plot(lg["t"], lg["x_cmd"] * 1e3, "--", lw=1.0, color="#7f7f7f",
                label="command")
        ax.plot(lg["t"], lg["x"] * 1e3, lw=1.2, color="#1f77b4", label="actual")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("rack travel (mm)")
        ax.set_title("(a) bidirectional sweep tracking")
        ax.legend(fontsize=8)
        ax.grid(alpha=.3)

        ax = axs[1]
        ax.plot(lg["x"] * 1e3, lg["fh"], lw=0.6, color="#cccccc", alpha=.8)
        sc = ax.scatter(lg["x"][::20] * 1e3, lg["fh"][::20], c=lg["v"][::20],
                        s=1.5, cmap="coolwarm")
        ax.set_xlabel("rack travel (mm)")
        ax.set_ylabel("$\\hat f$ (N)")
        ax.set_title("(b) raw disturbance estimate, colour by sign of speed")
        ax.grid(alpha=.3)

        ax = axs[2]
        c = p["centers"] * 1e3
        ax.plot(c, p["dmid"], "o", ms=3, color="#2ca02c", label="bidirectional mean")
        kf = np.polyfit(c * 1e-3 - c.mean() * 1e-3, p["dmid"], 1)
        xx = np.linspace(c.min(), c.max(), 10)
        ax.plot(xx, np.polyval(kf, xx * 1e-3 - c.mean() * 1e-3), "--",
                color="#d62728", label=f"fit (K={kf[0]:.0f} N/m)")
        ax.axvline(p["x_true"] * 1e3, color="k", ls=":", lw=1.4,
                   label=f"true zero {p['x_true']*1e3:.2f} mm")
        if np.isfinite(p.get("x_static", np.nan)):
            ax.axvline(p["x_static"] * 1e3, color="#d62728", ls="--", lw=1.2,
                       label=f"static crossing {p['x_static']*1e3:.2f} mm")
        if np.isfinite(p["x_bidir"]):
            ax.axvline(p["x_bidir"] * 1e3, color="#ff7f0e", ls="-", lw=1.4,
                       label=f"bidirectional {p['x_bidir']*1e3:.2f} mm")
        ax.set_xlabel("rack travel (mm)")
        ax.set_ylabel("$\\frac{1}{2}(\\hat f_R+\\hat f_L)$ (N)")
        ax.set_title("(c) bidirectional mean and zero-position fit")
        ax.legend(fontsize=7.5)
        ax.grid(alpha=.3)

        fig.tight_layout()
        fpath = os.path.join(FIG, "fig_zero_on_vehicle.png")
        fig.savefig(fpath, dpi=170)
        print(f"figure: {fpath}")
