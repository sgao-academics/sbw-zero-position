# -*- coding: utf-8 -*-
"""The half-difference identity on a ball-screw axis built by another group.

Why this script exists.  Both steering rigs in the paper are steering rigs, so
neither can say whether equation (5) is a statement about steering or about the
mechanics a steering system is made of.  The deposit of Hinze and Zeh
(DaRUS-3003, CC BY 4.0) is a 400 kg table on a 0.7 m ball-screw axis driven by
an industrial servo motor: no column, no tyre, no driver, and a screw where the
rack would be.  Their constant-velocity files are full traverses in both
directions, so the pairing the identity needs is internal to every file and no
assumption about repeatability across files is required.

Method.  For each file the speed plateau is found from the run's own nominal
speed (|v| within 3% of the median over the fast half of the record), which
excludes the reversal transients where the recorded force is dominated by
inertia.  The axis positions visited in both directions are cut into bins, the
median force on each direction is taken per bin, and the half-difference is half
their difference.  A constant half-difference would be the same number at every
speed; the identity says it rises as F_f + B|v|.

Files are read with h5py because the deposit is MATLAB v7.3 (HDF5).  Get the
data with bsbench_fetch.py, or point SBW_DATA_DIR at a copy.
"""
import json
import os

import h5py
import numpy as np

from paths import DATA, RESULTS

BASE = DATA / "darus_bsbench"
OUT_JSON = str(RESULTS / "bsbench_haldiff.json")

NBIN = 14           # position bins per run, for the runs that cross the axis
BAND = 0.03         # speed plateau half-width, fraction of nominal
MINN = 40           # min samples per bin per direction
SLOW = ("const_v_1.mat", "const_v_5.mat", "const_v_10.mat")   # short traverses
SLOW_NBIN, SLOW_MINN = 6, 500


def cells(f, node):
    """MATLAB cell array of HDF5 references -> list of float arrays."""
    out = []
    if node is None:
        return out
    for c in np.asarray(node[()]).ravel():
        try:
            obj = f[c]
        except Exception:
            out.append(None)
            continue
        if isinstance(obj, h5py.Dataset):
            try:
                out.append(np.asarray(obj[()], dtype=float).ravel())
            except Exception:
                out.append(None)
        else:
            out.append(None)
    return out


def load(name):
    """-> dict of channel name -> float array for one dSPACE record."""
    with h5py.File(os.path.join(str(BASE), name), "r") as f:
        rec = sorted([k for k in f.keys() if k.startswith("rec_")])[0]
        g = f[rec]
        names = []
        for c in np.asarray(g["Y/Name"][()]).ravel():
            v = np.asarray(f[c][()])
            names.append("".join(chr(int(x)) for x in np.asarray(v).ravel()).strip())
        data = cells(f, g["Y/Data"])
    return {n: d for n, d in zip(names, data)
            if isinstance(d, np.ndarray) and d.size > 100}


def analyse(name, nbin=NBIN, minn=MINN):
    d = load(name)
    F = d["F_nut_sum"]                       # screw-nut force, 1 kHz
    t = np.arange(F.size) / 1000.0
    x4, v4 = d["x_meas_table"], d["v_meas_table"]      # 4 kHz
    tx = np.arange(x4.size) / 4000.0
    x = np.interp(t, tx, x4)
    v = np.interp(t, tx, v4)

    nom = float(np.median(np.abs(v[np.abs(v) > 0.5 * np.abs(v).max()])))
    plate = np.abs(np.abs(v) - nom) <= BAND * nom
    fwd, bwd = plate & (v > 0), plate & (v < 0)
    if fwd.sum() < 200 or bwd.sum() < 200:
        return None

    lo = max(x[fwd].min(), x[bwd].min())
    hi = min(x[fwd].max(), x[bwd].max())
    if hi - lo < 0.05:
        return None

    edges = np.linspace(lo, hi, nbin + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, nbin - 1)
    xs, half, vv = [], [], []
    for b in range(nbin):
        mp, mn = fwd & (idx == b), bwd & (idx == b)
        if mp.sum() < minn or mn.sum() < minn:
            continue
        xs.append(0.5 * (edges[b] + edges[b + 1]))
        half.append(0.5 * (np.median(F[mp]) - np.median(F[mn])))
        vv.append(0.5 * (np.median(np.abs(v[mp])) + np.median(np.abs(v[mn]))))
    if len(half) < 4:
        return None

    half = np.array(half)
    return dict(name=name, v=float(np.mean(vv)), n_bins=len(half),
                half_mean=float(np.median(half)),
                half_sd=float(half.std(ddof=1)),
                cv=float(half.std(ddof=1) / half.mean()),
                x_lo=float(lo), x_hi=float(hi),
                bins_x=[float(q) for q in xs],
                bins_half=[float(q) for q in half],
                n_fwd=int(fwd.sum()), n_bwd=int(bwd.sum()))


def fit(v, h):
    A = np.c_[np.ones_like(v), v]
    c, *_ = np.linalg.lstsq(A, h, rcond=None)
    pred = A @ c
    ss = float(((h - pred) ** 2).sum())
    tot = float(((h - h.mean()) ** 2).sum())
    n = len(v)
    s2 = ss / (n - 2)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
    return c, se, 1.0 - ss / tot, np.sqrt(s2)


if __name__ == "__main__":
    names = sorted([f for f in os.listdir(str(BASE))
                    if f.startswith("const_v_") and f.endswith(".mat")],
                   key=lambda s: int(s.replace("const_v_", "").replace(".mat", "")))
    runs = []
    for f in names:
        slow = f in SLOW
        r = analyse(f, SLOW_NBIN if slow else NBIN, SLOW_MINN if slow else MINN)
        if r:
            runs.append(r)
    if len(runs) < 8:
        raise SystemExit("only %d usable runs: check %s" % (len(runs), BASE))

    runs.sort(key=lambda r: r["v"])
    v = np.array([r["v"] for r in runs])
    h = np.array([r["half_mean"] for r in runs])

    keep = v >= 0.010
    c, se, r2, rmse = fit(v[keep], h[keep])
    pred_slow = c[0] + c[1] * v[~keep]
    dev = 100.0 * (h[~keep] / pred_slow - 1)
    cvs = np.array([r["cv"] for r in runs if r["name"] not in SLOW])

    res = {
        "source": {
            "doi": "10.18419/darus-3003",
            "title": "Identification data for plant and friction identification",
            "authors": ["Hinze, Christoph", "Zeh, Lukas"],
            "licence": "CC BY 4.0",
            "channel_force": "F_nut_sum",
            "channel_position": "x_meas_table",
            "channel_speed": "v_meas_table",
        },
        "runs": runs,
        "fit": {
            "F_f": float(c[0]), "F_f_se": float(se[0]),
            "B": float(c[1]), "B_se": float(se[1]),
            "t_B": float(c[1] / se[1]),
            "r2": float(r2), "residual_sd": float(rmse),
            "n": int(keep.sum()),
            "v_min": float(v[keep].min()), "v_max": float(v[keep].max()),
        },
        "speed_span_factor": float(v.max() / v.min()),
        "level_span_pct": float(100.0 * (h.max() / h.min() - 1)),
        "position_cv": {"median": float(np.median(cvs)),
                        "min": float(cvs.min()), "max": float(cvs.max())},
        # How far the level travels against how far it wanders within a run.
        # Both sides are taken over the fourteen-bin runs only: the three slow
        # traverses are cut into six bins because their overlap is short, and a
        # coarser grid flatters the within-run spread, so mixing the two
        # conventions would manufacture a separation the data do not show.
        "speed_over_position_ratio": float(
            (h[keep].max() - h[keep].min())
            / np.median(cvs * h[keep])),
        "stribeck": {"v": float(v[~keep][0]), "measured": float(h[~keep][0]),
                     "predicted": float(pred_slow[0]),
                     "deviation_pct": float(dev[0])},
    }

    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print("runs            : %d" % len(runs))
    print("F_f = %.2f +- %.2f N   B = %.1f +- %.1f N s/m   R2 = %.4f"
          % (c[0], se[0], c[1], se[1], r2))
    print("speed span %.0fx, level span %+.1f%%, position CV %.2f-%.2f%%"
          % (v.max() / v.min(), 100 * (h.max() / h.min() - 1),
             100 * cvs.min(), 100 * cvs.max()))
    print("stribeck point %.0f mm/s: measured %.1f N, line %.1f N, %+.1f%%"
          % (1000 * v[~keep][0], h[~keep][0], pred_slow[0], dev[0]))
    print("written %s" % OUT_JSON)
