# -*- coding: utf-8 -*-
"""Fairness check: does *any* resting-reading estimator survive?

The paper argues that a stationary reading cannot locate the zero.  That
argument is only as strong as the static baseline it is tested against, and a
reviewer is entitled to say "we use a better static method".  So five static
estimators are implemented here, from naive to generous, and all are given
the same data stream as the bidirectional estimator.

Estimators
----------
zero_raw      first zero crossing of the disturbance estimate, no smoothing
zero_smooth   41-sample moving average, then the crossing nearest mid-stroke
zero_mean     crossings of both directions, averaged
lsq_zero      least-squares line through f(x) over the whole stroke
hyst_mid      midpoint of the hysteresis envelope, (x_max + x_min)/2
bidir_bin     1 mm binned forward/backward average + line fit  (the binned
              estimator already in the paper, kept for the 2x2 comparison)
bidir_raw     raw-sample forward/backward regression with detent harmonics
              (the observer's estimator)

Output: results/static_baselines.json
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
from vehicle7dof import VPar

OUT = str(RESULTS)
DEG = 180.0 / np.pi
L = VPar.L_arm
ZEROS = [-8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0]
NOISES = [5.0, 50.0, 500.0]
SEEDS = [0, 1, 2]


# ---------------------------------------------------------------- estimators
def _cross_nearest_mid(xs, fs):
    neg = fs < 0
    idx = np.where(np.diff(neg.astype(int)) != 0)[0]
    if len(idx) == 0:
        return np.nan
    xc = 0.5 * (xs.max() + xs.min())
    best = min(idx, key=lambda c: abs(xs[c] - xc))
    f1, f2 = fs[best], fs[best + 1]
    if f2 == f1:
        return np.nan
    return xs[best] - f1 * (xs[best + 1] - xs[best]) / (f2 - f1)


def est_zero_raw(log):
    m = np.abs(log["vhat"]) > 0.008
    if m.sum() < 200:
        return np.nan
    return _cross_nearest_mid(log["x"][m], log["fh"][m])


def est_zero_smooth(log, n=41):
    m = np.abs(log["vhat"]) > 0.008
    if m.sum() < 200:
        return np.nan
    fs = np.convolve(log["fh"][m], np.ones(n) / n, mode="same")
    return _cross_nearest_mid(log["x"][m], fs)


def est_zero_mean(log):
    m = np.abs(log["vhat"]) > 0.008
    if m.sum() < 200:
        return np.nan
    x, f, v = log["x"][m], log["fh"][m], log["vhat"][m]
    zs = []
    for sgn in (+1, -1):
        k = v * sgn > 0.008
        if k.sum() > 100:
            z = _cross_nearest_mid(x[k], f[k])
            if np.isfinite(z):
                zs.append(z)
    return float(np.mean(zs)) if zs else np.nan


def est_lsq(log):
    m = np.abs(log["vhat"]) > 0.008
    if m.sum() < 200:
        return np.nan
    x, f = log["x"][m], log["fh"][m]
    A = np.column_stack([np.ones_like(x), x])
    c, *_ = np.linalg.lstsq(A, f, rcond=None)
    return float(-c[0] / c[1]) if abs(c[1]) > 1e3 else np.nan


def est_hyst_mid(log):
    m = np.abs(log["vhat"]) > 0.008
    if m.sum() < 200:
        return np.nan
    x = log["x"][m]
    return float(0.5 * (x.max() + x.min()))


def est_bidir_bin(log, bin_w=0.001):
    x, v, f = log["x"], log["vhat"], log["fh"]
    keep = np.abs(v) > 0.008
    x, v, f = x[keep], v[keep], f[keep]
    if len(x) < 300:
        return np.nan
    edges = np.arange(-0.045, 0.0451, bin_w)
    cen, dmid = [], []
    for b in range(len(edges) - 1):
        m = (x >= edges[b]) & (x < edges[b + 1])
        mr, ml = m & (v > 0), m & (v < 0)
        if mr.sum() < 3 or ml.sum() < 3:
            continue
        cen.append(0.5 * (edges[b] + edges[b + 1]))
        dmid.append(0.5 * (np.median(f[mr]) + np.median(f[ml])))
    if len(cen) < 10:
        return np.nan
    cen = np.asarray(cen)
    dmid = np.asarray(dmid)
    xb = cen.mean()
    s, i0 = np.polyfit(cen - xb, dmid, 1)
    return float(xb - i0 / s) if abs(s) > 1e3 else np.nan


EST = {
    "zero_raw": est_zero_raw,
    "zero_smooth": est_zero_smooth,
    "zero_mean": est_zero_mean,
    "lsq_zero": est_lsq,
    "hyst_mid": est_hyst_mid,
    "bidir_bin": est_bidir_bin,
}


def _one(job):
    d0, noise, seed = job
    r = run_scan(delta0_deg=d0, seed=seed, noise_um=noise, dt_ms=0.2,
                 full_log=True)
    log = r["log"]
    tr = np.deg2rad(d0) * L
    row = dict(d0=d0, noise=noise, seed=seed,
               bidir_raw=float((np.nan if not np.isfinite(r["zero_est_deg"])
                                else (r["zero_est_deg"] * np.pi / 180) * L - tr)
                               / L * DEG))
    for name, fn in EST.items():
        z = fn(log)
        row[name] = float((z - tr) / L * DEG) if np.isfinite(z) else float("nan")
    return row


def main():
    jobs = [(d, n, s) for d in ZEROS for n in NOISES for s in SEEDS]
    t0 = time.perf_counter()
    # imap_unordered with a progress line rather than map(): on this machine a
    # plain map() with 81 jobs and full-log returns hung for 18 minutes with
    # every worker pegged, while the same pool served 600 jobs through
    # imap_unordered without trouble.  One job measures 11.5 s, so the whole
    # sweep is a two-minute job and has to report progress while it does it.
    with Pool(parallel.NW, maxtasksperchild=4) as pool:
        rows = []
        for i, r in enumerate(pool.imap(_one, jobs, chunksize=1), 1):
            rows.append(r)
            if i % 10 == 0:
                print("  %2d / %d  %.0f s" % (i, len(jobs),
                                              time.perf_counter() - t0),
                      flush=True)

    names = list(EST) + ["bidir_raw"]
    summ = {}
    for key in names:
        for noise in NOISES:
            sub = [r[key] for r in rows if r["noise"] == noise]
            a = np.abs(np.array([v for v in sub if np.isfinite(v)]))
            nfail = sum(1 for v in sub if not np.isfinite(v))
            summ["%s@%gum" % (key, noise)] = dict(
                n=len(sub), n_fail=nfail,
                median_abs=float(np.median(a)) if len(a) else float("nan"),
                max_abs=float(a.max()) if len(a) else float("nan"),
                min_abs=float(a.min()) if len(a) else float("nan"))

    res = dict(summ, zeros=ZEROS, noises=NOISES, seeds=SEEDS,
               wall_clock_s=float(time.perf_counter() - t0), rows=rows)
    with open(os.path.join(OUT, "static_baselines.json"), "w",
              encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("%-24s %10s %10s %8s" % ("estimator @ noise", "median|e|", "max|e|",
                                   "fails"))
    for k in summ:
        s = summ[k]
        print("%-24s %10.3f %10.3f %8d"
              % (k, s["median_abs"], s["max_abs"], s["n_fail"]))


if __name__ == "__main__":
    main()
