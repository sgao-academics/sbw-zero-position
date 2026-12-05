# -*- coding: utf-8 -*-
"""What happens when the CAN bus loses samples?

Two faults, because they break the estimator in different ways:

  dropout   a control step contributes no sample.  The estimator's 1 kHz stream
            becomes irregular, but every sample it does get is honest.
  jitter    a sample is delivered twice for the same instant.  Every sample is
            honest too, but the effective weight of that instant doubles, which
            biases a least-squares fit toward wherever the duplication happens
            to fall.

A calibration runs on a vehicle, not on a bench with a clean bus, so the
question "how many dropped samples can this survive" is a deployment question,
not a stress test added for its own sake.  The sweep is taken to the point of
failure on purpose: a curve that stops before the estimate breaks says nothing.

Output: results/dropout.json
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
N_WORKERS = parallel.NW
N_SEED = 8
DROP_LIST = [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70]
JIT_LIST = [0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50]


def _one(job):
    kind, rate, seed = job
    kw = {"drop": rate} if kind == "drop" else {"jitter": rate}
    r = run_scan(delta0_deg=-4.0, seed=seed, **kw)
    return dict(kind=kind, rate=float(rate), seed=int(seed),
                err=float(r["err_deg"]), sigma=float(r["sigma_deg"]),
                K=float(r["K"]), n_kept=int(r["n_kept"]), ok=bool(r["ok"]))


def summarise(rows, kind, rate_list):
    out = []
    for rate in rate_list:
        g = [r for r in rows if r["kind"] == kind and r["rate"] == rate]
        er = np.array([r["err"] for r in g], dtype=float)
        ke = np.array([r["n_kept"] for r in g], dtype=float)
        out.append(dict(rate=rate, n=len(g),
                        err_mean=float(er.mean()),
                        err_sd=float(er.std(ddof=1)) if len(g) > 1 else 0.0,
                        err_abs_mean=float(np.abs(er).mean()),
                        err_abs_max=float(np.abs(er).max()),
                        n_kept_mean=float(ke.mean()),
                        ok_rate=float(np.mean([r["ok"] for r in g]))))
    return out


def main():
    jobs = [("drop", r, 500 + s) for r in DROP_LIST for s in range(N_SEED)]
    jobs += [("jit", r, 700 + s) for r in JIT_LIST for s in range(N_SEED)]

    t0 = time.perf_counter()
    with Pool(N_WORKERS) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=2), 1):
            rows.append(r)
            if i % 25 == 0:
                print("  %3d / %d  %.0f s" % (i, len(jobs), time.perf_counter() - t0),
                      flush=True)

    by_drop = summarise(rows, "drop", DROP_LIST)
    by_jit = summarise(rows, "jit", JIT_LIST)

    print("\n--- sample dropout ---")
    print("  rate   |err| deg   max     n_kept   ok%")
    for r in by_drop:
        print("  %4.0f%%   %8.5f  %7.4f  %7.0f  %5.0f"
              % (100 * r["rate"], r["err_abs_mean"], r["err_abs_max"],
                 r["n_kept_mean"], 100 * r["ok_rate"]))
    print("\n--- duplicate-sample jitter ---")
    print("  rate   |err| deg   max     ok%")
    for r in by_jit:
        print("  %4.0f%%   %8.5f  %7.4f  %5.0f"
              % (100 * r["rate"], r["err_abs_mean"], r["err_abs_max"],
                 100 * r["ok_rate"]))

    os.makedirs(OUT, exist_ok=True)
    payload = dict(n_seed=N_SEED, drop_list=DROP_LIST, jitter_list=JIT_LIST,
                   by_drop=by_drop, by_jitter=by_jit, rows=rows,
                   wall_clock_s=float(time.perf_counter() - t0))
    with open(os.path.join(OUT, "dropout.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("\nwritten. %.0f s" % payload["wall_clock_s"])


if __name__ == "__main__":
    main()
