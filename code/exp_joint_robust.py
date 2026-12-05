# -*- coding: utf-8 -*-
"""Joint robustness: five quantities varying together, not one at a time.

The published sensitivity table moves one quantity per row, which answers
"how much does this one matter" but not "what happens when several are off
nominal at once" -- and the latter is the only question a vehicle asks.
A Latin hypercube over the five ranges gives the joint distribution with
fewer runs than a full grid and no clustering, which a uniform random
sampling would produce.

Output: results/joint_robustness.json
"""
import parallel  # noqa: F401  (single-threaded BLAS, must precede numpy)
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.stats import qmc

from paths import RESULTS
from mc_harness import run_scan, make_params

OUT = str(RESULTS)
N = 600
SEED = 20261205

# (name, low, high, unit, mapped parameter or argument)
RANGES = [
    ("Ff",   50.0,  400.0, "N"),
    ("noise", 5.0,  500.0, "um"),
    ("k_t",  45.0,  120.0, "N.m/rad"),
    ("dt",    0.2,    2.0, "ms"),
    ("A6",   10.0,   40.0, "N"),
]


def _one(job):
    i, Ff, noise, kt, dt, A6 = job
    p = make_params(Ff_rack=float(Ff), k_t=float(kt), A6=float(A6))
    r = run_scan(delta0_deg=-4.5, seed=i, noise_um=float(noise),
                 dt_ms=float(dt), params=p)
    return dict(i=int(i), Ff=float(Ff), noise=float(noise), k_t=float(kt),
                dt=float(dt), A6=float(A6), err=float(r["err_deg"]),
                K=float(r["K"]), resid=float(r["resid_N"]), ok=bool(r["ok"]))


def main():
    sampler = qmc.LatinHypercube(d=len(RANGES), seed=SEED)
    u = sampler.random(N)
    lo = np.array([r[1] for r in RANGES])
    hi = np.array([r[2] for r in RANGES])
    vals = qmc.scale(u, lo, hi)
    jobs = [(i, *vals[i]) for i in range(N)]

    t0 = time.perf_counter()
    rows = []
    with Pool(parallel.NW) as pool:
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 100 == 0:
                print("  %4d / %d  %.0f s" % (i, N, time.perf_counter() - t0),
                      flush=True)
    rows.sort(key=lambda x: x["i"])

    err = np.array([r["err"] for r in rows])
    # A refused run reports NaN, not a large error.  Averaging over all 600
    # therefore yields NaN for every statistic -- which is what the first
    # version of this summary did, and it wrote a file full of NaN that reads
    # like a broken experiment.  Refusal and error are two different outcomes
    # and are counted separately.
    admitted = np.isfinite(err)
    a_all = np.abs(err)
    a = a_all[admitted]
    ok = np.array([r["ok"] for r in rows])
    # K is NaN exactly where err is NaN (the same 106 refusals), so the
    # stiffness closure has to be computed on the admitted set as well;
    # otherwise its median is NaN and the one number that tests the model
    # structure cannot be read off the file.
    kt = np.array([r["k_t"] for r in rows])
    Krel = (np.array([r["K"] for r in rows]) / (2 * kt / 0.089 ** 2) - 1)[admitted]
    kt_ok = kt[admitted]

    corr = {}
    for name, *_ in RANGES:
        v = np.array([r[name] for r in rows])[admitted]
        corr[name] = dict(
            pearson_abs=float(np.corrcoef(v, a)[0, 1]),
            spearman_abs=float(_spearman(v, a)))

    # drift of the estimator with stiffness (K is identified, so this should
    # stay near zero; that is the claim being tested)
    slope, icpt = np.polyfit(kt_ok, Krel, 1)
    r2 = 1 - np.sum((Krel - (slope * kt_ok + icpt)) ** 2) / np.sum(
        (Krel - Krel.mean()) ** 2)

    worst = rows[int(np.nanargmax(a_all))]
    summ = dict(
        n=N, scheme="Latin hypercube", n_admitted=int(admitted.sum()),
        n_refused=int((~admitted).sum()),
        ranges={name: [lo_i, hi_i] for name, lo_i, hi_i, _u in
                [(r[0], r[1], r[2], r[3]) for r in RANGES]},
        # statistics over the runs that returned an estimate; the fractions are
        # over the same admitted set, and the all-runs fractions are kept beside
        # them so that neither can be quoted as the other
        err=dict(mean=float(a.mean()), sd=float(a.std(ddof=1)),
                 median=float(np.median(err[admitted])),
                 abs_median=float(np.median(a)),
                 abs_p95=float(np.percentile(a, 95)),
                 abs_max=float(a.max()),
                 frac_within_0p5=float(np.mean(a < 0.5)),
                 frac_within_0p25=float(np.mean(a < 0.25)),
                 frac_within_0p5_all=float(np.mean(a_all < 0.5))),
        K_rel_error=dict(median_abs=float(np.median(np.abs(Krel))),
                         p95_abs=float(np.percentile(np.abs(Krel), 95)),
                         drift_vs_k_t=dict(slope=float(slope), r2=float(r2))),
        ok_rate=float(ok.mean()),
        corr=corr,
        worst=worst,
        wall_clock_s=float(time.perf_counter() - t0),
    )

    # A refused run has no value, and JSON has no NaN: writing one produces a
    # file that Python happens to read and every strict parser rejects.  Empty
    # fields are written as null, and allow_nan=False makes that a hard
    # requirement rather than a convention.
    def _clean(v):
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v

    rows_out = [{k: _clean(v) for k, v in r.items()} for r in rows]
    with open(os.path.join(OUT, "joint_robustness.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(summary=summ, rows=rows_out), f, indent=2,
                  allow_nan=False)

    print("\n--- joint robustness, %d LHS points ---" % N)
    print("admitted %d   refused %d (%.1f%%)"
          % (admitted.sum(), (~admitted).sum(), 100 * np.mean(~admitted)))
    print("|err| over admitted: median %.4f  P95 %.4f  max %.4f deg"
          % (np.median(a), np.percentile(a, 95), a.max()))
    print("within 0.5 deg: %.1f%% of admitted   ok-rate %.1f%%"
          % (100 * np.mean(a < 0.5), 100 * ok.mean()))
    print("K rel. error median %.4f%%  P95 %.4f%%  drift vs k_t slope %+.2e (R2=%.3f)"
          % (100 * np.median(np.abs(Krel)),
             100 * np.percentile(np.abs(Krel), 95), slope, r2))
    for k, v in corr.items():
        print("   corr |err| vs %-6s pearson %+.3f  spearman %+.3f"
              % (k, v["pearson_abs"], v["spearman_abs"]))
    print("worst point: |err|=%.3f  Ff=%.0f  noise=%.0f  k_t=%.0f  dt=%.2f  A6=%.0f"
          % (abs(worst["err"]), worst["Ff"], worst["noise"], worst["k_t"],
             worst["dt"], worst["A6"]))


def _spearman(x, y):
    from scipy.stats import spearmanr
    return spearmanr(x, y).statistic


if __name__ == "__main__":
    main()
