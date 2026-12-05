# -*- coding: utf-8 -*-
"""
Feasibility probe: can a steering zero position be observed at all in a
steer-by-wire system that has no steering wheel?

WHAT THIS SCRIPT IS
Not a paper result but a feasibility probe. On the smallest rack and tyre model
that can be trusted, it tests two things:
  1) why the static zero-crossing method fails -- Karnopp friction produces a
     dead band, and the dead band produces an error bound near Ff/(K*L);
  2) whether bidirectional excitation with disturbance decomposition can hold
     the zero-position error below 0.5 deg.

THE ALGORITHM: BIDIRECTIONAL AVERAGING BY RACK POSITION
The ESO estimates a total disturbance
    d_hat = Ff*sgn(v) + Fcog(x) - K*x0, with x0 the zero offset to be found.
At the same position x the rack is driven once each way:
    d_R(x) = +Ff + Fcog(x) - K*x0
    d_L(x) = -Ff + Fcog(x) - K*x0
  -> (d_R - d_L)/2 = Ff, the friction, which is identifiable online
  -> (d_R + d_L)/2 = Fcog(x) - K*x0
The mean is then fitted at low frequency in position, since cogging is
high-frequency at 0.52 mm while the zero term is constant:
    constant term = -K*x0, hence x0 = -constant / K

ERROR BOUND
    |e_delta0| <= ( dFcog_lowfreq + eps_ESO ) / (K*L)

Usage: python mvp_zero_observer.py
"""
import json
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from paths import CODE, DATA, FIGURES, RESULTS

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = str(RESULTS)
FIG_DIR = str(FIGURES)
DEG = 180.0 / np.pi


# ---------------------------- parameters ----------------------------
class P:
    L = 0.089          # m/rad, rack travel to road-wheel angle
    rp = 0.0075        # m, pinion radius
    Gr = 15.0          # motor-to-pinion reduction
    Kt = 0.045         # N m/A, motor torque constant
    M = 12.0           # kg, rack and knuckle equivalent mass
    B = 320.0          # N s/m, viscous damping
    k_delta = 130.0    # N m/rad, aligning stiffness about the kingpin
    Ff = 150.0         # N, Coulomb friction
    v_stick = 1.5e-3   # m/s, Karnopp stick velocity band
    A6 = 25.0          # N, sixth-order cogging harmonic
    A12 = 8.0          # N, twelfth-order cogging harmonic
    lam_cog = 0.000524 # m, spatial period of the sixth harmonic
    x_noise = 5e-6     # m, position measurement noise, sigma
    i_max = 25.0       # A
    dt = 2e-4
    T = 10.0
    v_max = 0.10       # m/s, excitation speed limit
    x_lim = 0.070      # m, rack mechanical limit, +-70 mm
    d_max = 1500.0     # N, hard clip on the disturbance estimate


K = P.k_delta / P.L**2      # 16412 N/m
F_PER_A = P.Kt * P.Gr / P.rp  # 90 N/A


def f_cog(x):
    return P.A6 * np.sin(2 * np.pi * x / P.lam_cog) + P.A12 * np.sin(
        4 * np.pi * x / P.lam_cog
    )


# ----------------------- plant, Karnopp friction -----------------------
def plant_step(x, v, Fm, x0):
    """One forward Euler step, with stick-slip switching and the mechanical limit."""
    F_ext = Fm - K * (x - x0) - f_cog(x) - P.B * v

    if abs(v) < P.v_stick:
        if abs(F_ext) <= P.Ff:
            return x, 0.0                      # stuck: at rest in the dead band
        a = (F_ext - np.sign(F_ext) * P.Ff) / P.M
    else:
        a = (F_ext - np.sign(v) * P.Ff) / P.M

    v_new = v + a * P.dt
    # stick guard: a sign change within one step is clamped to zero
    if v * v_new < 0 and abs(F_ext) <= P.Ff * 1.5:
        v_new = 0.0

    x_new = x + v_new * P.dt
    # mechanical limit, an elastic stop with restitution 0.15
    if abs(x_new) > P.x_lim:
        x_new = np.clip(x_new, -P.x_lim, P.x_lim)
        v_new = -0.15 * v_new
    return x_new, v_new


# ----------------------- extended state observer -----------------------
class ESO:
    """Third-order linear ESO, the standard ADRC form.

    K*x is not written into the model: the aligning force, friction and cogging
    all go into the total disturbance f, and the only input is the exactly known
    Fm/M. Uncertainty in K therefore cannot contaminate the observer.
        f_hat = K*(x - x0) - Ff*sgn(v) - cog(x)      [N]
    """

    Z3_MAX = 300.0  # m/s^2, clip on the equivalent acceleration, about 3600 N

    def __init__(self, omega=80.0):
        self.w = omega
        self.b1 = 3 * omega
        self.b2 = 3 * omega**2
        self.b3 = omega**3
        self.xh = self.vh = self.zh = 0.0

    def reset(self, x_init=0.0):
        self.xh, self.vh, self.zh = x_init, 0.0, 0.0

    def step(self, xm, Fm):
        e = xm - self.xh
        self.xh += P.dt * (self.vh + self.b1 * e)
        self.vh += P.dt * (self.zh + Fm / P.M + self.b2 * e)
        self.zh = float(np.clip(self.zh + P.dt * (self.b3 * e),
                                -self.Z3_MAX, self.Z3_MAX))
        return self.f_hat()

    def f_hat(self):
        """The equivalent disturbance force, in N."""
        return float(np.clip(-P.M * self.zh, -P.d_max, P.d_max))


# ----------------------- scenario simulation -----------------------
def run_scenario(x0_true, profile, omega=250.0, seed=42, noise_scale=1.0):
    """profile: [(t_end, kind, value)], kind in {track, free}; track runs a
    rate-limited ramp."""
    rng = np.random.default_rng(seed)
    n = int(P.T / P.dt)
    t = np.arange(n) * P.dt

    x = 0.0
    v = 0.0
    eso = ESO(omega)
    x_ref = 0.0
    integ = 0.0

    log = {k: np.zeros(n) for k in ("t", "x", "v", "Fm", "i_q", "dh", "xm")}

    # An entry is (t_end, kind, value) or (t_end, kind, value, v_max), the
    # longer form setting the sweep speed segment by segment.
    seg_t, seg_kind, seg_val, seg_v = [], [], [], []
    t_prev = 0.0
    for item in profile:
        te, kind, val = item[0], item[1], item[2]
        vv = item[3] if len(item) > 3 else P.v_max
        seg_t.append((t_prev, te))
        seg_kind.append(kind)
        seg_val.append(val)
        seg_v.append(vv)
        t_prev = te

    for k in range(n):
        tk = t[k]
        si = 0
        for j, (a, b) in enumerate(seg_t):
            if a <= tk < b:
                si = j
                break
        kind, val = seg_kind[si], seg_val[si]

        xm = x + rng.normal(0.0, P.x_noise * noise_scale)

        if kind == "track":
            dx = val - x_ref               # rate limit
            step = seg_v[si] * P.dt
            x_ref = float(np.clip(x_ref + np.clip(dx, -step, step),
                                  -P.x_lim, P.x_lim))
            err = x_ref - eso.xh
            integ = float(np.clip(integ + err * P.dt, -0.02, 0.02))
            # Control path: nominal aligning-force feedforward, nominal friction
            # feedforward, PD and integral. d_hat stays out of the loop, against
            # positive feedback, and feeds the estimation only.
            F_nom = K * x_ref
            F_fric_ff = P.Ff * np.tanh(eso.vh / P.v_stick)
            F_c = F_nom + F_fric_ff + K * err + 5.0 * K * integ - 70.0 * eso.vh
            i_cmd = F_c / F_PER_A
        else:
            i_cmd = 0.0

        i_cmd = float(np.clip(i_cmd, -P.i_max, P.i_max))
        Fm = i_cmd * F_PER_A

        dh = eso.step(xm, Fm)
        x, v = plant_step(x, v, Fm, x0_true)

        log["t"][k] = tk
        log["x"][k] = x
        log["v"][k] = v
        log["Fm"][k] = Fm
        log["i_q"][k] = i_cmd
        log["dh"][k] = dh
        log["xm"][k] = xm

    return log


# ----------------------- zero-position estimation -----------------------
def estimate_zero_bidirectional(log, bin_w=1.0e-3, v_min=0.02,
                                n_min=5, fit_deg=1, t_skip=0.4):
    """Bidirectional averaging by position bin. Returns (x0_hat, Ff_hat, diag)."""
    # Drop samples where the estimator saturated, and where acceleration
    # transients distort it.
    acc = np.gradient(log["v"], P.dt)
    keep = (np.abs(log["v"]) > v_min) & (log["t"] > t_skip) \
        & (np.abs(log["dh"]) < 0.90 * P.d_max) & (np.abs(acc) < 40.0)
    if keep.sum() < 200:
        return np.nan, np.nan, {"ok": False, "n_samples": int(keep.sum())}

    xs, vs, ds = log["x"][keep], log["v"][keep], log["dh"][keep]
    lo, hi = xs.min(), xs.max()
    nb = max(8, int((hi - lo) / bin_w))
    edges = np.linspace(lo, hi, nb + 1)
    idx = np.clip(np.digitize(xs, edges) - 1, 0, nb - 1)

    centers, d_mean, fric = [], [], []
    for b in range(nb):
        m = idx == b
        mr = m & (vs > 0)
        ml = m & (vs < 0)
        if mr.sum() < n_min or ml.sum() < n_min:
            continue
        centers.append(0.5 * (edges[b] + edges[b + 1]))
        # f_hat = K*(x-x0) - Ff*sgn(v) - cog(x)
        # the median resists the acceleration spikes at stick-slip transitions
        mr_med, ml_med = np.median(ds[mr]), np.median(ds[ml])
        d_mean.append(0.5 * (mr_med + ml_med))   # -> K(x-x0) + cog
        fric.append(0.5 * (mr_med - ml_med))     # -> Ff

    if len(centers) < 8:
        return np.nan, np.nan, {"ok": False, "n_bins": len(centers)}

    centers = np.asarray(centers)
    d_mean = np.asarray(d_mean)
    fric = np.asarray(fric)

    xbar = float(centers.mean())
    cc = centers - xbar
    coef = np.polyfit(cc, d_mean, fit_deg)
    # The regressor was centred, so the intercept belongs to x = xbar and not to
    # x = 0. It has to be restored: f(x) = K(x - x0) gives
    # x0 = xbar - intercept / slope. Leaving xbar out biases the result by
    # exactly the centre of the sweep range. The slope also replaces a nominal K,
    # so uncertainty in K moves the slope and not the zero: K need not be known.
    if fit_deg == 1:
        slope, const = coef[0], coef[1]
        x0_hat = xbar - const / slope if abs(slope) > 1e-3 else np.nan
    else:
        x0_hat = xbar - coef[-1] / K

    resid = d_mean - np.polyval(coef, cc)
    return x0_hat, float(np.mean(fric)), {
        "ok": True,
        "n_bins": int(len(centers)),
        "resid_rms_N": float(np.sqrt(np.mean(resid**2))),
        "bin_w_mm": bin_w * 1e3,
        "K_fit": float(coef[0]) if fit_deg == 1 else float("nan"),
    }


def estimate_zero_static(log):
    """Static zero crossing: the mean position over the last second is the zero."""
    m = log["t"] > (P.T - 1.0)
    return float(np.mean(log["x"][m]))


# ----------------------- main -----------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    x0_true_deg = 3.7
    x0_true = x0_true_deg / DEG * P.L
    xA = 30.0 / DEG * P.L

    print("=" * 76)
    print(f"true zero offset = {x0_true_deg:.2f} deg = {x0_true*1000:.2f} mm")
    print(f"equivalent aligning stiffness K = {K:.0f} N/m")
    print(f"friction dead band = Ff/K = {P.Ff/K*1000:.2f} mm = {P.Ff/K/P.L*DEG:.2f} deg")
    print(f"static-method error bound = {P.Ff/(K*P.L)*DEG:.2f} deg  (target 0.5 deg)")
    print("=" * 76)

    res = {}

    # Scenario 1: passive return at low speed, released at 12 deg, where the
    # aligning force barely exceeds friction and the rack hardly moves.
    xS = 12.0 / DEG * P.L
    prof1 = [(0.05, "free", 0.0), (2.00, "track", xS), (10.0, "free", 0.0)]
    log1 = run_scenario(x0_true, prof1, seed=42)
    x_static = estimate_zero_static(log1)
    e_static = (x_static - x0_true) / P.L * DEG
    print(f"\n[1] passive return rests at {x_static*1000:.2f} mm, "
          f"zero-position error {e_static:+.2f} deg  <-- ceiling of the static method")
    res["passive"] = {"x_rest_mm": x_static * 1e3, "err_deg": e_static,
                      "deadzone_deg": P.Ff / K / P.L * DEG}

    # Scenario 2: bidirectional rate-limited excitation, dynamically observed
    prof2 = [(0.05, "free", 0.0),
             (1.10, "track", xA),
             (2.20, "track", -xA),
             (3.30, "track", xA),
             (4.40, "track", -xA),
             (5.50, "track", 0.0),
             (10.0, "free", 0.0)]
    log2 = run_scenario(x0_true, prof2, seed=42)
    x0_bd, ff_hat, diag = estimate_zero_bidirectional(log2)
    e_bd = (x0_bd - x0_true) / P.L * DEG
    print(f"\n[2] bidirectional excitation with disturbance decomposition")
    print(f"    bins = {diag.get('n_bins')}, residual RMS = "
          f"{diag.get('resid_rms_N', float('nan')):.1f} N")
    print(f"    zero estimate = {x0_bd*1000:+.3f} mm  ->  {x0_bd/P.L*DEG:+.3f} deg")
    print(f"    error = {e_bd:+.3f} deg   (static {e_static:+.2f} deg)")
    print(f"    identified friction = {ff_hat:.1f} N  (truth {P.Ff:.1f} N)")
    res["bidir"] = {"x0_hat_mm": x0_bd * 1e3, "err_deg": e_bd,
                    "Ff_hat": ff_hat, "Ff_true": P.Ff, **diag}

    # Scenario 3: friction sweep
    print(f"\n[3] friction sweep: whether the error follows Ff as predicted")
    sweep = []
    Ff_save = P.Ff
    for ff in [50.0, 100.0, 150.0, 220.0, 300.0]:
        P.Ff = ff
        lg_static = run_scenario(x0_true, prof1, seed=7)   # passive return, static method
        st = (estimate_zero_static(lg_static) - x0_true) / P.L * DEG
        lg = run_scenario(x0_true, prof2, seed=7)          # bidirectional, dynamic method
        xh, ffh, dg = estimate_zero_bidirectional(lg)
        e = (xh - x0_true) / P.L * DEG
        sweep.append({"Ff": ff, "err_deg": float(e), "err_static_deg": float(st),
                      "Ff_hat": float(ffh),
                      "static_bound_deg": float(ff / (K * P.L) * DEG)})
        print(f"    Ff={ff:5.0f} N | dynamic {e:+7.3f} deg | static {st:+7.2f} deg "
              f"| static bound {ff/(K*P.L)*DEG:5.2f} deg | friction {ffh:6.1f} N")
    P.Ff = Ff_save
    res["friction_sweep"] = sweep

    # Scenario 4: noise sweep
    print(f"\n[4] position noise sweep")
    ns = []
    for sc in [1.0, 5.0, 20.0, 50.0]:
        lg = run_scenario(x0_true, prof2, seed=11, noise_scale=sc)
        xh, ffh, dg = estimate_zero_bidirectional(lg)
        e = (xh - x0_true) / P.L * DEG
        ns.append({"noise_scale": sc, "sigma_um": P.x_noise * sc * 1e6,
                   "err_deg": float(e), "Ff_hat": float(ffh)})
        print(f"    sigma={P.x_noise*sc*1e6:6.1f} um  ->  {e:+7.3f} deg")
    res["noise_sweep"] = ns

    # Scenario 5: several true zero offsets
    print(f"\n[5] three different true offsets")
    zs = []
    for d0 in [-4.5, 0.0, 3.7, 6.2]:
        xt = d0 / DEG * P.L
        lg = run_scenario(xt, prof2, seed=21)
        xh, ffh, dg = estimate_zero_bidirectional(lg)
        e = (xh - xt) / P.L * DEG
        zs.append({"x0_true_deg": d0, "x0_hat_deg": float(xh / P.L * DEG),
                   "err_deg": float(e)})
        print(f"    truth {d0:+6.2f} deg -> estimate {xh/P.L*DEG:+6.2f} deg "
              f"(error {e:+.3f} deg)")
    res["zero_sweep"] = zs

    res["meta"] = {
        "note": "feasibility probe: an upper bound on what the observer can achieve, not a calibration result",
        "x0_true_deg": x0_true_deg, "K_N_m": float(K),
        "deadzone_deg": float(P.Ff / K / P.L * DEG),
        "static_bound_deg": float(P.Ff / (K * P.L) * DEG),
        "dt": P.dt, "T": P.T, "v_max": P.v_max,
        "filter": "Karnopp stiction + viscous damping",
    }
    with open(os.path.join(OUT_DIR, "mvp_zero_observer.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)

    # ----------------------- figures -----------------------
    fig, axs = plt.subplots(2, 2, figsize=(11.5, 7.4))

    ax = axs[0, 0]
    ax.plot(log1["t"], log1["x"] * 1e3, lw=1.6, color="#1f77b4", label="rack travel")
    ax.axhline(x0_true * 1e3, color="k", ls="--", lw=1.2, label="true zero")
    ax.axhline(x_static * 1e3, color="#d62728", ls=":", lw=1.6, label="rest position after passive return")
    ax.fill_between([0, P.T], (x0_true - P.Ff / K) * 1e3,
                    (x0_true + P.Ff / K) * 1e3, color="#d62728", alpha=0.08)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("rack travel (mm)")
    ax.set_title(f"(a) passive return stops at the edge of the dead band, error {e_static:+.2f} deg")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.3)

    ax = axs[0, 1]
    ax.plot(log2["t"], log2["x"] * 1e3, lw=1.2, color="#2ca02c")
    ax.axhline(x0_true * 1e3, color="k", ls="--", lw=1.0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("rack travel (mm)")
    ax.set_title("(b) bidirectional rate-limited excitation, three round trips at +-30 deg")
    ax.grid(alpha=0.3)

    ax = axs[1, 0]
    vmask = (np.abs(log2["v"]) > 0.02) & (log2["t"] > 0.4)
    xs = log2["x"][vmask] * 1e3
    ds = log2["dh"][vmask]
    vs = log2["v"][vmask]
    ax.scatter(xs[vs > 0], ds[vs > 0], s=0.8, alpha=0.20, label="forward", color="#d62728")
    ax.scatter(xs[vs < 0], ds[vs < 0], s=0.8, alpha=0.20, label="reverse", color="#2ca02c")
    ax.axhline(-K * x0_true, color="k", ls="--", lw=1.2, label="truth, -K*x0")
    ax.set_xlabel("rack travel (mm)")
    ax.set_ylabel("ESO disturbance estimate d_hat (N)")
    ax.set_title("(c) averaging both directions at each position separates friction from the zero")
    ax.legend(fontsize=8, markerscale=10)
    ax.grid(alpha=0.3)

    ax = axs[1, 1]
    fx = [s["Ff"] for s in sweep]
    ax.plot(fx, [abs(s["err_deg"]) for s in sweep], "o-", lw=1.6,
            label="bidirectional mean, dynamic", color="#1f77b4")
    ax.plot(fx, [abs(s["err_static_deg"]) for s in sweep], "^--", lw=1.2,
            label="static zero crossing, measured", color="#d62728")
    ax.plot(fx, [s["static_bound_deg"] for s in sweep], ":",
            color="#d62728", alpha=0.7, label="static bound Ff/(K*L)")
    ax.axhline(0.5, color="gray", ls="-.", lw=1.0, label="0.5 deg design target")
    ax.set_yscale("log")
    ax.set_xlabel("Coulomb friction Ff (N)")
    ax.set_ylabel("zero-position error (deg, log scale)")
    ax.set_title("(d) the dynamic decomposition sits more than an order below the static method")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    fig.tight_layout()
    fp = os.path.join(FIG_DIR, "fig_mvp_zero_observer.png")
    fig.savefig(fp, dpi=200)
    plt.close(fig)

    print(f"\nresults -> {os.path.join(OUT_DIR, 'mvp_zero_observer.json')}")
    print(f"figures -> {fp}")


if __name__ == "__main__":
    main()
