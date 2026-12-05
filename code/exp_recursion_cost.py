# -*- coding: utf-8 -*-
"""What it costs to run three recursions instead of one.

The observer keeps a candidate bank over the detent period, so the loop pays for
three parallel recursions rather than one.  This script measures the pair on the
same stream and in the same process and records the ratio, which is the part a
different machine cannot move.

Only the ratio is reported as a result.  The absolute level belongs to
results/cost.json, which is the run Fig. 17 draws, so the article has one
per-sample number rather than two.

Output: results/recursion_cost.json
"""
import json
import os
import time

import numpy as np

from paths import RESULTS
from mc_harness import run_scan
from zero_observer import ZeroObserver
import vehicle7dof as vm

OUT = str(RESULTS)

N_STEP = 5000        # steps timed per repeat
N_WARM = 200         # steps fed first, not timed: the first update allocates
N_REP = 5


def measure(n_rec, p, x, f):
    """Microseconds per sample for n_rec parallel recursions, median of N_REP."""
    ts = []
    for _ in range(N_REP):
        obs = [ZeroObserver(p=p, dt=2e-4) for _ in range(n_rec)]
        for i in range(N_WARM):
            for o in obs:
                o.feed(x[i], f[i])
        t0 = time.perf_counter()
        for i in range(N_WARM, N_WARM + N_STEP):
            for o in obs:
                o.feed(x[i], f[i])
        ts.append(time.perf_counter() - t0)
    return 1e6 * float(np.median(ts)) / N_STEP


def main():
    p = vm.VPar()
    r = run_scan(delta0_deg=-3.0, seed=0, v=0.020, full_log=True)
    L = r["log"]
    x_all, fm_all = L["x"], L["Fm"]
    vel = np.gradient(x_all, L["t"])
    keep = (np.abs(vel) > 0.004) & (np.abs(vel) < 0.060)
    x, f = x_all[keep], fm_all[keep]
    print("retained samples: %d" % len(x))
    if len(x) < N_WARM + N_STEP:
        raise SystemExit("not enough samples for %d timed steps" % N_STEP)

    us1 = measure(1, p, x, f)
    us3 = measure(3, p, x, f)
    print("one recursion   : %6.2f us/sample" % us1)
    print("three recursions: %6.2f us/sample   ratio %.3f" % (us3, us3 / us1))
    print("marginal per extra recursion: %6.2f us   bookkeeping %6.2f us"
          % ((us3 - us1) / 2.0, us1 - (us3 - us1) / 2.0))

    payload = dict(us_one=float(us1), us_three=float(us3),
                   ratio=float(us3 / us1),
                   marginal_per_extra=float((us3 - us1) / 2.0),
                   bookkeeping=float(us1 - (us3 - us1) / 2.0),
                   n_step=N_STEP, n_warm=N_WARM, n_rep=N_REP,
                   control_step_us=200.0)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "recursion_cost.json"), "w",
              encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print("written")


if __name__ == "__main__":
    main()
