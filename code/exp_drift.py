# -*- coding: utf-8 -*-
"""Does the estimate follow a zero that moves during the service session?

The instrument is calibrated once and then used for months.  Sensor bias and
thermal expansion move the mechanical zero, so the question a service engineer
asks is not "how accurate is one estimate" but "how far behind is the estimate
when the zero creeps".  A static accuracy number cannot answer that.

Design
------
A session is a sequence of sweeps while the true zero drifts linearly.  Each
sweep yields one estimate, so the estimator is sampled in time the way an
operator would sample it.  Control period and downsampling are the paper's
(0.2 ms, 5), because a different sampling changes the estimator's own bias and
that bias would be mistaken for tracking error.

  * four drift rates, including zero (which must reproduce the static result)
  * one step case: the zero jumps 0.5 deg after the fourth sweep, which is what
    a re-clamp or a rack replacement looks like

Output: results/drift_tracking.json
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import parallel  # noqa: F401  (single-threaded BLAS, must precede numpy)
import numpy as np

from paths import RESULTS
from mc_harness import reference
from vehicle7dof import Vehicle7DOF, VPar
from zero_observer import ZeroObserver, trapezoid_profile

OUT = str(RESULTS)
DEG = 180.0 / np.pi
N_SWEEP = 8
DRIFT_LIST = [0.0, 0.02, 0.05, 0.10]      # deg/min
STEP_DEG = 0.5
STEP_AFTER_K = 4
DT = 2e-4                                  # the paper's control period
DOWNSAMPLE = 5
V = 0.020
XA = 0.040
SEEDS = [0, 1, 2, 3, 4]


def one_session(rate_deg_min, do_step=False, seed=0):
    p = VPar()
    rng = np.random.default_rng(seed)
    segs = trapezoid_profile(xa=XA, v=V, n_cycle=1, t_hold=0.5)
    xref, tt = reference(segs, DT, v_max=V)
    sweep_dt = tt[-1]

    out = []
    t_global = 0.0
    for k in range(N_SWEEP):
        z_true0 = rate_deg_min * (t_global / 60.0)
        if do_step and k >= STEP_AFTER_K:
            # the step has to move the plant, not only the comparison value;
            # otherwise the session measures a mismatch that does not exist
            z_true0 += STEP_DEG
        veh = Vehicle7DOF(mode="sbw", delta0=np.deg2rad(z_true0), p=p, dt=DT)
        veh.reset(0.0)
        obs = ZeroObserver(p=p, dt=DT, downsample=DOWNSAMPLE)
        for i in range(len(xref)):
            veh.step(delta_cmd=xref[i] / p.L_arm, vx_target=0.0)
            obs.feed(veh.x + rng.normal(0.0, 5e-6), veh.F_motor)
        est = obs.estimate()

        t_mid = t_global + 0.5 * sweep_dt
        z_true = rate_deg_min * (t_mid / 60.0)
        if do_step and k >= STEP_AFTER_K:
            z_true += STEP_DEG
        z_est = (est.zero / p.L_arm * DEG) if np.isfinite(est.zero) else np.nan
        out.append(dict(k=k, t=float(t_mid), z_true=float(z_true),
                        z_est=float(z_est), err=float(z_est - z_true),
                        ok=bool(est.ok), n=int(est.n_bins)))
        t_global += sweep_dt
    return out, sweep_dt


def _one(job):
    kind, rate, seed = job
    rows, sw = one_session(rate, do_step=(kind == "step"), seed=seed)
    return dict(kind=kind, rate=float(rate), seed=int(seed), sweep_dt=sw,
                rows=rows)


def main():
    jobs = [("drift", r, s) for r in DRIFT_LIST for s in SEEDS]
    jobs += [("step", 0.0, 900 + s) for s in SEEDS]

    t0 = time.perf_counter()
    with Pool(parallel.NW) as pool:
        res = []
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=1), 1):
            res.append(r)
            if i % 5 == 0:
                print("  %2d / %d  %.0f s" % (i, len(jobs),
                                              time.perf_counter() - t0),
                      flush=True)

    summary = []
    for rate in DRIFT_LIST:
        g = [r for r in res if r["kind"] == "drift" and r["rate"] == rate]
        if not g:
            continue
        err = np.array([[x["err"] for x in r["rows"]] for r in g], dtype=float)
        zt = np.array([x["z_true"] for x in g[0]["rows"]])
        summary.append(dict(
            rate_deg_min=rate,
            err_mean=float(np.nanmean(err)),
            err_sd=float(np.nanstd(err)),
            err_abs_mean=float(np.nanmean(np.abs(err))),
            err_abs_max=float(np.nanmax(np.abs(err))),
            sweep_dt_s=float(g[0]["sweep_dt"]),
            trace=dict(t=[x["t"] for x in g[0]["rows"]],
                       z_true=[x["z_true"] for x in g[0]["rows"]],
                       z_est_mean=[float(np.nanmean(err[:, i]) + zt[i])
                                   for i in range(err.shape[1])]),
        ))

    print("\n--- drift tracking, %d sweeps of %.1f s ---" % (N_SWEEP,
                                                            summary[0]["sweep_dt_s"]))
    print("  rate deg/min   |err| mean   max      drift over session")
    for s in summary:
        print("  %8.3f      %9.5f  %8.5f   %+8.5f"
              % (s["rate_deg_min"], s["err_abs_mean"], s["err_abs_max"],
                 s["rate_deg_min"] * N_SWEEP * s["sweep_dt_s"] / 60.0))

    st = [r for r in res if r["kind"] == "step"]
    step_rows = []
    if st:
        e = np.array([[x["err"] for x in r["rows"]] for r in st], dtype=float)
        for i in range(e.shape[1]):
            step_rows.append(dict(k=i, t=st[0]["rows"][i]["t"],
                                  err_mean=float(np.nanmean(e[:, i])),
                                  err_sd=float(np.nanstd(e[:, i]))))
        print("\n--- 0.5 deg step after sweep %d ---" % STEP_AFTER_K)
        for r in step_rows:
            print("  sweep %d  t=%6.1f s   err %+8.3f" % (r["k"], r["t"],
                                                         r["err_mean"]))

    os.makedirs(OUT, exist_ok=True)
    payload = dict(n_sweep=N_SWEEP, dt=DT, downsample=DOWNSAMPLE, v=V, xa=XA,
                   step_deg=STEP_DEG, step_after_k=STEP_AFTER_K,
                   drift=summary, step=step_rows, raw=res,
                   wall_clock_s=float(time.perf_counter() - t0))
    with open(os.path.join(OUT, "drift_tracking.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\nwritten. %.0f s" % payload["wall_clock_s"])


if __name__ == "__main__":
    main()
