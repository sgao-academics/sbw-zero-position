# -*- coding: utf-8 -*-
"""What the estimator costs, measured rather than asserted.

The batch form solves a least-squares problem 21 times (once per candidate
detent period) on however many samples the sweep retained, then inverts a
9 x 9 normal matrix for the covariance.  The recursive form updates in O(p^2)
per sample.  Both claims appear in the paper; this file measures the first as a
function of the sample count, so the comparison with a 200 us control step is
arithmetic rather than a remark.

The regression is timed through the observer's own code path -- the same
_design() and the same lstsq call on the same candidate grid -- filled with
samples taken from a real sweep, so nothing here is a proxy for the estimator.

Output: results/cost.json
"""
import json
import os
import sys
import time

import numpy as np

from paths import RESULTS
from mc_harness import run_scan
from zero_observer import ZeroObserver
import vehicle7dof as vm

OUT = str(RESULTS)
NS = [2000, 4000, 8000, 16000, 32000, 64000]
N_REP = 5


def main():
    p = vm.VPar()
    r = run_scan(delta0_deg=-3.0, seed=0, v=0.020, full_log=True)
    L = r["log"]
    x_all, fm_all, vh_all = L["x"], L["Fm"], L["vhat"]
    vel = np.gradient(x_all, L["t"])
    keep = (np.abs(vel) > 0.004) & (np.abs(vel) < 0.060)
    x_all, fm_all, vh_all = x_all[keep], fm_all[keep], vh_all[keep]
    print("retained samples in a baseline sweep: %d" % len(x_all))

    rows = []
    for n in NS:
        if n > len(x_all):
            continue
        idx = np.linspace(0, len(x_all) - 1, n).astype(int)
        x, f, s = x_all[idx], fm_all[idx], np.sign(vh_all[idx])

        obs = ZeroObserver(p=p, dt=2e-4)
        obs._x = list(x)
        obs._s = list(s)
        obs._f = list(f)
        # estimate() guards on this counter, not on len(_x); leaving it at zero
        # makes every timing below an early return of 0.00 ms.
        obs.n_kept = int(n)

        ts = []
        for _ in range(N_REP):
            t0 = time.perf_counter()
            est = obs.estimate()
            ts.append(time.perf_counter() - t0)
        dt_ms = 1e3 * float(np.median(ts))
        rows.append(dict(n=int(n), ms=dt_ms, ms_min=1e3 * float(np.min(ts)),
                         us_per_sample=1e3 * dt_ms / n,
                         zero_deg=float(est.zero / p.L_arm * 180 / np.pi),
                         lam_mm=float(est.cog.get("lam", np.nan)) * 1e3))
        print("  n=%6d  %7.2f ms  (min %6.2f)  %.2f us/sample  lam %.4f mm"
              % (n, dt_ms, 1e3 * float(np.min(ts)), 1e3 * dt_ms / n,
                 rows[-1]["lam_mm"]))

    ns = np.array([r["n"] for r in rows], dtype=float)
    ms = np.array([r["ms"] for r in rows], dtype=float)
    slope, icpt = np.polyfit(ns, ms, 1)
    r2 = 1 - np.sum((ms - (slope * ns + icpt)) ** 2) / np.sum((ms - ms.mean()) ** 2)
    print("\nfit: %.3e ms per sample + %.2f ms fixed   R2=%.4f"
          % (slope, icpt, r2))

    # per-step cost of the recursive form, measured the same way
    obs2 = ZeroObserver(p=p, dt=2e-4)
    n_step = 20000
    t0 = time.perf_counter()
    for i in range(n_step):
        obs2.feed(x_all[i % len(x_all)], fm_all[i % len(x_all)])
    us_step = 1e6 * (time.perf_counter() - t0) / n_step
    print("recursive per-sample update: %.2f us  (%.1f%% of a 200 us step)"
          % (us_step, us_step / 200.0 * 100))

    os.makedirs(OUT, exist_ok=True)
    payload = dict(rows=rows, fit=dict(slope_ms_per_sample=float(slope),
                                       intercept_ms=float(icpt), r2=float(r2)),
                   us_per_step=float(us_step), n_rep=N_REP,
                   control_step_us=200.0)
    with open(os.path.join(OUT, "cost.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("written")


if __name__ == "__main__":
    main()
