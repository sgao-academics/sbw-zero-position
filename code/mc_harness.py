# -*- coding: utf-8 -*-
"""Shared harness for the added experiment set.

One scan primitive, one parameter-override mechanism, one observer call.
Every added result file in this paper is produced by a driver that imports
this module, so the plant and the estimator cannot drift apart between
experiments.  Nothing here relaxes a criterion: thresholds live with the
driver that uses them.

Units are SI throughout.  Angles handed in and out are in degrees only at
the boundary, because the paper prints degrees.
"""
import numpy as np

import vehicle7dof as vm
from vehicle7dof import Vehicle7DOF, VPar
from zero_observer import ZeroObserver, trapezoid_profile

DEG = 180.0 / np.pi


def make_params(**over):
    """A parameter object with a few fields overridden.

    A subclass is used rather than mutating VPar, so two experiments can run
    in the same process (and in the same pool worker) without contaminating
    each other.  Unknown keys are rejected: a typo would otherwise silently
    do nothing and the experiment would appear to pass.
    """
    for k in over:
        if not hasattr(VPar, k):
            raise KeyError("unknown parameter %r" % k)
    cls = type("P", (VPar,), dict(over))
    return cls()


def reference(segs, dt, v_max=0.020, gain=8.0):
    """Rate-limited reference from [(t_end, x_target)] segments.

    A piecewise-linear interpolation would ask the servo to reverse velocity
    instantaneously at each turnaround.  No servo does that, and the transient
    it produces is not a property of the estimator, so it must not enter the
    estimator's sample stream.  The reference is therefore tracked
    proportionally with a hard speed limit, which is what a position loop
    actually sees.
    """
    n = int(np.ceil(segs[-1][0] / dt)) + 1
    t = np.arange(n) * dt
    x_ref = np.zeros(n)
    x = 0.0
    si = 0
    for i in range(n):
        while si < len(segs) - 1 and t[i] > segs[si][0]:
            si += 1
        tgt = segs[si][1]
        x += float(np.clip((tgt - x) * gain, -v_max, v_max)) * dt
        x_ref[i] = x
    return x_ref, t


def run_scan(delta0_deg=0.0, seed=0, noise_um=5.0, dt_ms=0.2,
             v=0.020, xa=0.040, n_cycle=2, t_hold=0.5,
             ctrl_scale=1.0, drop=0.0, jitter=0.0,
             params=None, obs_kw=None, trace=False, full_log=False,
             extra_time=0.6, kinematic_lock=False):
    """Run one bidirectional sweep on the vehicle plant and one observer.

    drop    : probability that a control step contributes no measurement
              (a real CAN loss drops samples, not time).
    jitter  : probability that an extra sample of the same instant is fed,
              which is how a sampling jitter shorter than one period looks
              to a fixed-rate estimator.
    trace   : also return the per-step log; off by default because a sweep is
              ~5e4 steps and 1000 sweeps of logs would not fit in memory.
    """
    p = params if params is not None else make_params()
    if ctrl_scale != 1.0:
        p = make_params(k_p=p.k_p * ctrl_scale, k_i=p.k_i * ctrl_scale,
                        k_d=p.k_d * ctrl_scale)
        # carry any other overrides already applied
        for k in ("Ff_rack", "B_rack", "A6", "A12", "k_t", "lam_cog",
                  "M_rack", "v_stick"):
            setattr(p, k, getattr(params, k) if params is not None
                    else getattr(VPar, k))
    dt = dt_ms * 1e-3

    veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(delta0_deg), p=p, dt=dt,
                      kinematic_lock=kinematic_lock)
    veh.reset(0.0)

    segs = trapezoid_profile(xa=xa, v=v, n_cycle=n_cycle, t_hold=t_hold)
    if extra_time:
        segs[-1] = (segs[-1][0] + extra_time, segs[-1][1])
    xref, tt = reference(segs, dt, v_max=v)

    rng = np.random.default_rng(seed)
    ds = max(1, int(round(1e-3 / dt)))       # keep a 1 kHz sample stream
    obs = ZeroObserver(p=p, dt=dt, downsample=ds, **(obs_kw or {}))

    keys = ("t", "x", "x_ref", "Fm", "fh", "vhat", "xm")
    log = {k: [] for k in keys} if (trace or full_log) else None

    for i in range(len(xref)):
        veh.step(delta_cmd=xref[i] / p.L_arm, vx_target=0.0)
        xm = veh.x + rng.normal(0.0, noise_um * 1e-6)
        fed = True
        if drop > 0.0 and rng.random() < drop:
            fed = False
        f_hat = np.nan
        if fed:
            f_hat = obs.feed(xm, veh.F_motor)
            if jitter > 0.0 and rng.random() < jitter:
                obs.feed(xm, veh.F_motor)
        if log is not None and (full_log or i % 25 == 0):
            log["t"].append(veh.t)
            log["x"].append(veh.x)
            log["x_ref"].append(xref[i])
            log["Fm"].append(veh.F_motor)
            log["fh"].append(f_hat)
            log["vhat"].append(obs.eso.vh)
            log["xm"].append(xm)

    est = obs.estimate()
    x_true = np.deg2rad(delta0_deg) * p.L_arm
    out = dict(
        delta0_deg=float(delta0_deg),
        zero_est_deg=float(est.zero / p.L_arm * DEG) if np.isfinite(est.zero)
        else float("nan"),
        zero_true_deg=float(delta0_deg),
        err_deg=float((est.zero - x_true) / p.L_arm * DEG)
        if np.isfinite(est.zero) else float("nan"),
        sigma_deg=float(est.ci95_deg(p.L_arm)) if np.isfinite(est.sigma)
        else float("nan"),
        K=float(est.K), K_true=float(2 * p.k_t / p.L_arm ** 2),
        resid_N=float(est.resid_rms), n_kept=int(est.n_bins),
        ok=bool(est.ok), reason=str(est.reason),
        A1=float(est.cog.get("A1", np.nan)),
        A2=float(est.cog.get("A2", np.nan)),
        lam_mm=float(est.cog.get("lam", np.nan)) * 1e3,
        Ff_true=float(p.Ff_rack),
    )
    if log is not None:
        out["log"] = {k: np.asarray(v, dtype=float) for k, v in log.items()}
    return out


def static_constrained(log_x, log_f, n_static_deg, L_arm):
    """Placeholder kept for symmetry with drivers that need it."""
    return float("nan")
