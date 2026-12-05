# -*- coding: utf-8 -*-
"""Monte Carlo over measurement realisations and true zero positions.

Why this exists
---------------
The baseline error in the paper is a single realisation, and a 23-sample
change in the retained set moves it from 0.0038 to 0.0018 deg.  Neither
number is a property of the estimator; the distribution is.  A reviewer is
entitled to ask whether the reported figure is the good tail of that
distribution, and a one-run table cannot answer it.

Design
------
* 1000 independent realisations.
* True zero drawn uniformly over +-8 deg, i.e. the accessible window.
* Everything else at the baseline (5 um position noise, 0.2 ms period,
  nominal friction, nominal contact stiffness).
* Same seed bank for the static baseline, so the two estimators see
  identical measurement streams.

Output: results/mc_zero_positions.json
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
N_MC = 800
N_WORKERS = parallel.NW
ZERO_RANGE_DEG = 8.0
SEED0 = 20261205


def _one(job):
    seed, d0 = job
    r = run_scan(delta0_deg=d0, seed=seed, noise_um=5.0, dt_ms=0.2)
    return dict(seed=int(seed), d0=float(d0), err=float(r["err_deg"]),
                sigma=float(r["sigma_deg"]), K=float(r["K"]),
                K_true=float(r["K_true"]), resid=float(r["resid_N"]),
                A1=float(r["A1"]), ok=bool(r["ok"]))


def main():
    rng = np.random.default_rng(SEED0)
    d0s = rng.uniform(-ZERO_RANGE_DEG, ZERO_RANGE_DEG, N_MC)
    jobs = [(int(s), float(d)) for s, d in enumerate(d0s)]

    t0 = time.perf_counter()
    with Pool(N_WORKERS) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=4), 1):
            rows.append(r)
            if i % 200 == 0:
                print("  %4d / %d   %.0f s" % (i, N_MC, time.perf_counter() - t0),
                      flush=True)
    rows.sort(key=lambda x: x["seed"])

    err = np.array([r["err"] for r in rows])
    sig = np.array([r["sigma"] for r in rows])
    K = np.array([r["K"] for r in rows])
    a1 = np.array([r["A1"] for r in rows])
    d0a = np.array([r["d0"] for r in rows])
    okf = np.array([r["ok"] for r in rows])

    def q(v, p):
        return float(np.percentile(v, p))

    summ = dict(
        n=N_MC,
        zero_range_deg=ZERO_RANGE_DEG,
        noise_um=5.0,
        err=dict(mean=float(err.mean()), sd=float(err.std(ddof=1)),
                 median=q(err, 50), p05=q(err, 5), p95=q(err, 95),
                 min=float(err.min()), max=float(err.max()),
                 abs_mean=float(np.abs(err).mean()),
                 abs_p95=float(np.percentile(np.abs(err), 95)),
                 abs_max=float(np.abs(err).max()),
                 frac_within_0p1=float(np.mean(np.abs(err) < 0.1)),
                 frac_within_0p5=float(np.mean(np.abs(err) < 0.5))),
        sigma_reported=dict(mean=float(sig.mean()), median=q(sig, 50)),
        coverage=dict(
            frac_err_within_own_ci95=float(np.mean(np.abs(err) <= sig)),
            note="fraction of realisations whose error lies inside the "
                 "delta-method 95% half-width computed for that same "
                 "realisation"),
        K=dict(true=float(rows[0]["K_true"]), mean=float(K.mean()),
               sd=float(K.std(ddof=1)),
               rel_bias_pct=float((K.mean() / rows[0]["K_true"] - 1) * 100)),
        A1=dict(true=25.0, mean=float(a1.mean()), sd=float(a1.std(ddof=1)),
                recovery_pct=float(a1.mean() / 25.0 * 100)),
        ok_rate=float(okf.mean()),
        trend_err_vs_zero=dict(
            r=float(np.corrcoef(d0a, np.abs(err))[0, 1]) if len(d0a) > 2 else 0.0),
        wall_clock_s=float(time.perf_counter() - t0),
    )

    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "mc_zero_positions.json"), "w",
              encoding="utf-8") as f:
        json.dump(dict(summary=summ, rows=rows), f, indent=2)

    print("\n--- Monte Carlo, %d realisations ---" % N_MC)
    print("error (deg): mean %+.4f  sd %.4f  median %+.4f  "
          "P5 %+.4f  P95 %+.4f"
          % (err.mean(), err.std(ddof=1), q(err, 50), q(err, 5), q(err, 95)))
    print("      |err|: mean %.4f  P95 %.4f  max %.4f" %
          (np.abs(err).mean(), np.percentile(np.abs(err), 95),
           np.abs(err).max()))
    print("      within 0.1 deg %.1f%%   within 0.5 deg %.1f%%"
          % (100 * summ["err"]["frac_within_0p1"],
             100 * summ["err"]["frac_within_0p5"]))
    print("K: mean %.0f (true %.0f)  bias %+.3f%%  sd %.1f"
          % (K.mean(), rows[0]["K_true"], summ["K"]["rel_bias_pct"], K.std()))
    print("A1 recovery %.1f%%   ok-rate %.1f%%   %.0f s"
          % (summ["A1"]["recovery_pct"], 100 * summ["ok_rate"],
             summ["wall_clock_s"]))


if __name__ == "__main__":
    main()
