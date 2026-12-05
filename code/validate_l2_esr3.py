# -*- coding: utf-8 -*-
"""Proposition 2 tested on a rate sweep, with the excitation measured first.

The first version of this script assumed a sinusoid sweeping about zero, so it
binned over +/-45 deg and split the branches by the sign of the angular rate.
That was wrong twice: the robot ramps the wheel to +/-540 deg and holds, so each
file contains one nearly constant |v| and the loop must be assembled across
files, not within one.  The symptom was a collapsed loop at theta = 0.

What the data actually offer is better than the original assumption.  Seven
files hold |v| at 13, 17, 23, 30, 37, 41 and 45 deg/s, which turns the corrected
Proposition 2 into a seven-point straight line:

    half(T+ - T-)  =  F_f + B |v|

so B is the slope across files and F_f the intercept, with the residual of that
line as the test.  A constant half-difference, as in the earlier draft, would
give B = 0 and a flat line here.

Channel indices are taken from the authors' data_processing_2.m:
    Y(2) angle [deg]  Y(7) torque [Nm]  Y(10) rate [deg/s]
    Y(3),Y(4) actuator force [N]  Y(5),Y(6) rack position [mm]
"""
import io
import json
import os

import numpy as np
import mat73

from paths import CODE, DATA, FIGURES, RESULTS

BASE = (DATA / "iteam" / "ESR_3263798"
        / "ESR3_EPAS_measurement&validation"
        / "ESR3_EPAS_measurement&validation" / "steering_hil_measurement_2")
OUT_JSON = str(RESULTS / "esr3_rate_sweep.json")
OUT_TXT = str(RESULTS / "esr3_rate_sweep.txt")

CH = {"angle": 1, "torque": 6, "rate": 9,
      "rpos_dl": 4, "rpos_dr": 5, "f_dl": 2, "f_dr": 3}

ANGLE_EDGES = np.arange(10.0, 531.0, 20.0)   # |theta| from 10 to 530 deg
RATE_FRAC = 0.75                             # keep only steady-|v| samples
EDGE_GUARD_S = 1.0                           # drop the turn-around transient


def load(fn):
    d = mat73.loadmat(os.path.join(BASE, fn), verbose=False)
    rec = d[list(d.keys())[0]]
    t = np.asarray(rec["X"]["Data"]).ravel().astype(float)
    Y = rec["Y"]
    cols = {k: np.asarray(Y[i]["Data"]).ravel().astype(float)
            for k, i in CH.items()}
    n = min([len(t)] + [len(v) for v in cols.values()])
    out = {"t": t[:n]}
    out.update({k: v[:n] for k, v in cols.items()})
    return out


def steady_mask(s, nominal):
    """Samples taken while the robot is holding its rate.

    The ramp has turn-arounds and hold phases at +/-540 deg; at both the rate
    collapses and the torque relaxes, so including them would report a friction
    that is really a relaxation artefact.
    """
    v = np.abs(s["rate"])
    thr = RATE_FRAC * nominal
    m = v >= thr
    # additionally require that the angle is actually moving, to exclude the
    # holds at +/-540 where the rate channel shows a small residual wobble
    da = np.gradient(s["angle"], s["t"])
    m &= np.abs(da) >= 0.5 * nominal
    return m


def branch_table(s, mask, edges=ANGLE_EDGES):
    rows = []
    up = mask & (s["rate"] > 0)
    dn = mask & (s["rate"] < 0)
    a = s["angle"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mu = up & (np.abs(a) >= lo) & (np.abs(a) < hi)
        md = dn & (np.abs(a) >= lo) & (np.abs(a) < hi)
        if mu.sum() < 30 or md.sum() < 30:
            continue
        # pair branches at matching |theta|, so an asymmetry in the spring
        # term cancels rather than being read as friction
        tu = float(np.median(s["torque"][mu]))
        td = float(np.median(s["torque"][md]))
        rows.append({
            "abs_angle": 0.5 * (lo + hi),
            "sign": +1,
            "T_up": tu, "T_dn": td,
            "mean": 0.5 * (tu + td),
            "half": 0.5 * (tu - td),
            "v_up": float(np.median(s["rate"][mu])),
            "v_dn": float(np.median(s["rate"][md])),
            "n_up": int(mu.sum()), "n_dn": int(md.sum()),
        })
    return rows


def fit_line(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return None
    A = np.vstack([np.ones_like(x), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return {"intercept": float(coef[0]), "slope": float(coef[1]),
            "R2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "n": int(len(x))}


def stiffness_profile(rows):
    """d(mean)/d(theta) on the positive-angle side only, in N m/deg.

    Only |theta| > 0 rows exist, so the mean branch is reconstructed for both
    signs from the same magnitudes; the derivative is taken against |theta|.
    """
    rows = sorted(rows, key=lambda r: r["abs_angle"])
    out = []
    for a, b in zip(rows[:-1], rows[1:]):
        d = b["abs_angle"] - a["abs_angle"]
        if d <= 0:
            continue
        out.append({"abs_angle": 0.5 * (a["abs_angle"] + b["abs_angle"]),
                    "k": (b["mean"] - a["mean"]) / d})
    return out


RUNS = [
    (9, "9_Robot_13degps.mat", 13, "baseline"),
    (10, "10_Robot_17degps.mat", 17, "baseline"),
    (11, "11_Robot_23degps.mat", 23, "baseline"),
    (12, "12_Robot_30degps.mat", 30, "baseline"),
    (13, "13_Robot_37degps.mat", 37, "baseline"),
    (14, "14_Robot_41degps.mat", 41, "baseline"),
    (15, "15_Robot_45degps.mat", 45, "baseline"),
    (16, "16_Robot_23degps_PowerOn.mat", 23, "EPS powered"),
    (17, "17_Robot_37degps_PowerOn.mat", 37, "EPS powered"),
    (25, "25_Robot_13degps_LinActDisconn.mat", 13, "rack disconnected"),
    (26, "26_Robot_23degps_LinActDisconn.mat", 23, "rack disconnected"),
    (27, "27_Robot_37degps_LinActDisconn.mat", 37, "rack disconnected"),
    (28, "28_Robot_45degps_LinActDisconn.mat", 45, "rack disconnected"),
]

lines = []
results = []
for idx, fn, nominal, tag in RUNS:
    p = os.path.join(BASE, fn)
    if not os.path.exists(p):
        lines.append("#%-2d %-42s MISSING" % (idx, fn))
        continue
    s = load(fn)
    m = steady_mask(s, nominal)
    rows = branch_table(s, m)
    if len(rows) < 4:
        lines.append("#%-2d %-42s too few bins (%d) with mask %d/%d"
                     % (idx, fn, len(rows), int(m.sum()), len(m)))
        continue
    half = np.array([r["half"] for r in rows])
    v_med = float(np.median([r["v_up"] for r in rows]))
    prof = stiffness_profile(rows)
    inner = [d["k"] for d in prof if d["abs_angle"] <= 60]
    outer = [d["k"] for d in prof if d["abs_angle"] >= 250]
    rec = {
        "id": idx, "file": fn, "nominal": nominal, "tag": tag,
        "n_steady": int(m.sum()), "frac_steady": float(m.mean()),
        "v_median": v_med,
        "half_mean": float(np.mean(half)),
        "half_std": float(np.std(half)),
        "half_cv": float(np.std(half) / abs(np.mean(half))) if np.mean(half) else float("nan"),
        "k_inner": float(np.median(inner)) if inner else float("nan"),
        "k_outer": float(np.median(outer)) if outer else float("nan"),
        "bins": rows, "profile": prof,
    }
    rec["decay"] = (abs(rec["k_inner"]) / abs(rec["k_outer"])
                    if rec["k_outer"] and abs(rec["k_outer"]) > 1e-9 else float("nan"))
    results.append(rec)

    lines.append("")
    lines.append("=" * 104)
    lines.append("#%-2d %-42s nominal %2d deg/s   [%s]" % (idx, fn, nominal, tag))
    lines.append("   steady samples %d/%d (%.0f%%), median |v| = %.1f deg/s"
                 % (rec["n_steady"], int(m.size), 100 * rec["frac_steady"], v_med))
    lines.append("   half-difference: mean %+.3f N m, std %.3f, cv %.1f%%  <- must "
                 "be flat in theta within a run"
                 % (rec["half_mean"], rec["half_std"], 100 * rec["half_cv"]))
    lines.append("   stiffness k(|theta|<60)=%.4f  k(|theta|>250)=%.4f  "
                 "decay %.2fx" % (rec["k_inner"], rec["k_outer"], rec["decay"]))
    lines.append("   %-8s %-9s %-9s %-9s %-8s" %
                 ("|theta|", "T_up", "T_dn", "mean", "half"))
    for r in rows[:14]:
        lines.append("   %-8.0f %+9.3f %+9.3f %+9.3f %+8.3f"
                     % (r["abs_angle"], r["T_up"], r["T_dn"], r["mean"], r["half"]))

# ================= cross-run regression: the actual Proposition 2 test ======
lines.append("")
lines.append("=" * 104)
lines.append("PROPOSITION 2 ACROSS RUNS     half(T+ - T-) = F_f + B|v|")
baseline = [r for r in results if r["tag"] == "baseline"]
if len(baseline) >= 4:
    xs = [r["v_median"] for r in baseline]
    ys = [r["half_mean"] for r in baseline]
    fit = fit_line(xs, ys)
    lines.append("")
    lines.append("  baseline runs (EPS off, rack connected):")
    lines.append("  %-8s %-12s %-12s %-10s" % ("nominal", "median|v|", "half[m]", "cv"))
    for r in sorted(baseline, key=lambda q: q["nominal"]):
        lines.append("  %-8d %-12.1f %+12.3f %-10.1f%%"
                     % (r["nominal"], r["v_median"], r["half_mean"],
                        100 * r["half_cv"]))
    if fit:
        lines.append("")
        lines.append("  fit:  F_f = %.3f N m      B = %.5f N m s/deg     R2 = %.3f  (n=%d)"
                     % (fit["intercept"], fit["slope"], fit["R2"], fit["n"]))
        lines.append("  B > 0 : %s      F_f > 0 : %s"
                     % (fit["slope"] > 0, fit["intercept"] > 0))

# within-run flatness, which is what a constant-half-difference model denies
cvs = [r["half_cv"] for r in results]
lines.append("")
lines.append("  within-run flatness of the half-difference (cv over +/-10..530 deg):")
lines.append("    median %.1f%%, max %.1f%%" % (100 * np.median(cvs), 100 * max(cvs)))

# stiffness saturation, pooled
dec = [r["decay"] for r in baseline if np.isfinite(r["decay"])]
if dec:
    lines.append("")
    lines.append("  stiffness saturation, baseline runs: decay(core/edge) = "
                 "%.2f .. %.2f, median %.2f" % (min(dec), max(dec), np.median(dec)))

io.open(OUT_TXT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
io.open(OUT_JSON, "w", encoding="utf-8").write(
    json.dumps(results, ensure_ascii=False, indent=1))
print("\n".join(lines[-26:]))
