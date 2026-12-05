# -*- coding: utf-8 -*-
"""The half-difference between the two branches, measured where the speed is steady.

Proposition 1 splits the measured force into a mean branch, which carries the
zero, and a half-difference, which carries the friction.  The paper says the
half-difference is not the Coulomb force alone: it also carries B|v|, and it
therefore grows with the sweep speed.  That is an arithmetic claim about the
plant, so it is measured here rather than asserted -- a reader who multiplies
B_rack by the sweep speed should land on the number the text prints.

Two numbers matter and they are not the same object:

  plateau   the half-difference where the rack is at its commanded speed and
            travelling in one direction.  This is F_f + B|v| plus the force
            loop's own lag, and it is what the text quotes.
  fitted    the coefficient c the observer returns from the whole record,
            reversals and stick phases included.  It is larger, because a
            constant-friction model cannot follow a reversal, and it is the
            number printed in the identification table.

Output: results/half_diff.json
"""
import json
import os

import numpy as np

from paths import RESULTS
from mc_harness import run_scan, make_params

OUT = str(RESULTS)
SPEEDS = [0.010, 0.020, 0.028, 0.040]
TRIM = 0.25          # drop this fraction of the stroke at each end
NBIN = 40


def half_difference(x, f, dt, v_ref):
    """Half the difference of the two branches, binned by position.

    The outer quarter of the stroke is dropped: that is where the rack is still
    accelerating and where the reversal transient lives, neither of which is a
    property of the friction law.
    """
    vel = np.gradient(x, dt)
    edges = np.linspace(x.min(), x.max(), NBIN + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, NBIN - 1)
    lo = x.min() + TRIM * (x.max() - x.min())
    hi = x.max() - TRIM * (x.max() - x.min())
    fwd = [[] for _ in range(NBIN)]
    bwd = [[] for _ in range(NBIN)]
    plateau = 0.9 * v_ref
    for i in range(len(x)):
        if vel[i] > plateau:
            fwd[idx[i]].append(f[i])
        elif vel[i] < -plateau:
            bwd[idx[i]].append(f[i])
    diffs = []
    for b in range(NBIN):
        c = 0.5 * (edges[b] + edges[b + 1])
        if lo <= c <= hi and fwd[b] and bwd[b]:
            diffs.append(0.5 * (float(np.mean(fwd[b])) - float(np.mean(bwd[b]))))
    return float(np.mean(diffs)), float(np.std(diffs)), len(diffs)


def main():
    p = make_params()
    rows = []
    for v in SPEEDS:
        r = run_scan(delta0_deg=-4.5, seed=0, v=v, full_log=True)
        log = r["log"]
        dt = float(np.median(np.diff(log["t"])))
        mean_n, sd_n, nbin = half_difference(log["x"], log["Fm"], dt, v)
        rows.append(dict(
            v_mm_s=1e3 * v,
            half_N=mean_n,
            sd_N=sd_n,
            n_bins=nbin,
            F_f_N=float(p.Ff_rack),
            B_rack=float(p.B_rack),
            predicted_N=float(p.Ff_rack + p.B_rack * v),
            zero_err_deg=float(r["err_deg"]),
        ))
        print("  v=%5.1f mm/s  half %7.2f N  (predict %.2f, sd %.2f, %d bins)"
              % (1e3 * v, mean_n, rows[-1]["predicted_N"], sd_n, nbin))

    os.makedirs(OUT, exist_ok=True)
    payload = dict(rows=rows, trim=TRIM, n_bins=NBIN, note=(
        "half is measured where the rack travels at 90% of its commanded speed "
        "or faster, over the middle half of the stroke; predicted is "
        "F_f + B_rack*|v| with the plant values of Table S1"))
    with open(os.path.join(OUT, "half_diff.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print("written")


if __name__ == "__main__":
    main()
