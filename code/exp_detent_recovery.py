# -*- coding: utf-8 -*-
"""Why is the detent amplitude recovered at 65 % and not at 100 %?

The plant injects a cogging force of first harmonic A6 = 25.0 N.  The batch
table in the paper prints 15.49 N, i.e. 62 %.  A reviewer who compares the
parameter table with the result table will ask for the missing 38 %, so the
mechanism has to be established rather than asserted.

Two candidate mechanisms, separated by two independent knobs:

  bandwidth   the detent's temporal frequency is v/lambda.  At the calibration
              speed of 20 mm/s that is 38 Hz, close to the observer's 40 Hz.
              If bandwidth is the cause, lowering v at fixed omega helps, and
              raising omega at fixed v helps too.

  tracking    the position loop has finite stiffness k_p, so the rack hesitates
              on each detent flank.  The force the motor puts out to fight that
              hesitation is itself periodic at the detent frequency and enters
              the regression with the opposite sign, cancelling part of the
              detent.  If tracking is the cause, softening the loop helps and
              the effect scales with k_p, not with omega.

The two sweeps below decide between them, and either way the zero estimate is
a DC quantity and should be unaffected.  That is the point worth reporting.

Output: results/detent_recovery.json
"""
import parallel  # noqa: F401  (single-threaded BLAS, must precede numpy)
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

from paths import RESULTS
from mc_harness import run_scan

OUT = str(RESULTS)
A6_TRUE = 25.0
LAM_MM = 0.524
N_WORKERS = parallel.NW
N_SEED = 6

V_LIST = [0.004, 0.006, 0.010, 0.014, 0.020, 0.028, 0.040, 0.055]
OMEGA_LIST = [100.0, 150.0, 250.0, 400.0, 600.0]
GAIN_LIST = [0.25, 0.5, 1.0, 2.0, 4.0]


def _one(job):
    tag, v, omega, g, seed = job
    kw = {} if omega is None else {"omega": omega}
    r = run_scan(delta0_deg=-3.0, seed=seed, v=v, obs_kw=kw, ctrl_scale=g)
    return dict(tag=tag, v=float(v), omega=(None if omega is None else float(omega)),
                gain=float(g), seed=int(seed),
                A1=float(r["A1"]), lam=float(r["lam_mm"]),
                err=float(r["err_deg"]), sigma=float(r["sigma_deg"]),
                K=float(r["K"]), ok=bool(r["ok"]))


def build_jobs():
    jobs = []
    for v in V_LIST:                                    # speed sweep
        for s in range(N_SEED):
            jobs.append(("v", v, None, 1.0, 1000 + s))
    for om in OMEGA_LIST:                               # bandwidth sweep
        for s in range(N_SEED):
            jobs.append(("omega", 0.020, om, 1.0, 2000 + s))
    for g in GAIN_LIST:                                 # loop stiffness sweep
        for s in range(N_SEED):
            jobs.append(("gain", 0.020, None, g, 3000 + s))
    return jobs


def summarise(rows, key):
    out = {}
    for r in rows:
        k = r[key]
        out.setdefault(k, []).append(r)
    res = []
    for k in sorted(out):
        g = out[k]
        a1 = np.array([x["A1"] for x in g], dtype=float)
        er = np.array([x["err"] for x in g], dtype=float)
        lam = np.array([x["lam"] for x in g], dtype=float)
        res.append(dict(
            key=float(k),
            A1_mean=float(np.nanmean(a1)),
            A1_sd=float(np.nanstd(a1, ddof=1)),
            recovery_pct=float(np.nanmean(a1) / A6_TRUE * 100.0),
            err_abs_mean=float(np.nanmean(np.abs(er))),
            err_sd=float(np.nanstd(er, ddof=1)),
            lam_mean=float(np.nanmean(lam)),
            n=int(len(g)),
            ok_rate=float(np.mean([x["ok"] for x in g])),
        ))
    return res


def main():
    jobs = build_jobs()
    t0 = time.perf_counter()
    with Pool(N_WORKERS) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=2), 1):
            rows.append(r)
            if i % 20 == 0:
                print("  %3d / %d   %.0f s" % (i, len(jobs), time.perf_counter() - t0),
                      flush=True)

    by_v = summarise([r for r in rows if r["tag"] == "v"], "v")
    by_om = summarise([r for r in rows if r["tag"] == "omega"], "omega")
    by_g = summarise([r for r in rows if r["tag"] == "gain"], "gain")

    print("\n--- speed sweep (omega 250, nominal gains) ---")
    print("  v mm/s   f_det Hz   A1 N    recov%   |err| deg  lam mm")
    for r in by_v:
        print("  %6.1f   %7.1f   %6.2f   %6.1f   %9.5f  %.4f"
              % (r["key"] * 1e3, r["key"] / LAM_MM * 1e3, r["A1_mean"],
                 r["recovery_pct"], r["err_abs_mean"], r["lam_mean"]))

    print("\n--- bandwidth sweep (v 20 mm/s) ---")
    print("  omega    A1 N    recov%   |err| deg  lam mm")
    for r in by_om:
        print("  %6.0f  %6.2f   %6.1f   %9.5f  %.4f"
              % (r["key"], r["A1_mean"], r["recovery_pct"], r["err_abs_mean"],
                 r["lam_mean"]))

    print("\n--- loop stiffness sweep (v 20 mm/s, k_p x gain) ---")
    print("  gain     A1 N    recov%   |err| deg  lam mm")
    for r in by_g:
        print("  %6.2f  %6.2f   %6.1f   %9.5f  %.4f"
              % (r["key"], r["A1_mean"], r["recovery_pct"], r["err_abs_mean"],
                 r["lam_mean"]))

    os.makedirs(OUT, exist_ok=True)
    payload = dict(A6_true=A6_TRUE, lam_mm=LAM_MM, n_seed=N_SEED,
                   by_speed=by_v, by_bandwidth=by_om, by_gain=by_g,
                   rows=rows, wall_clock_s=float(time.perf_counter() - t0))
    with open(os.path.join(OUT, "detent_recovery.json"), "w",
              encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\nwritten. %.0f s" % payload["wall_clock_s"])


if __name__ == "__main__":
    main()
