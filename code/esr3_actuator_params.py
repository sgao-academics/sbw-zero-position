# -*- coding: utf-8 -*-
"""Extract the two actuator constants the paper's chapter 3 needs, from
measurement_1 (the quasi-static characterisation, not the rate sweep).

  * torsion-bar stiffness, N m/rad -- measured by the input-shaft compliance
    test, in which the rack is locked and the wheel is twisted;
  * steering ratio, rad of pinion per metre of rack -- measured by the rack
    travel test, and convertible to deg of wheel per mm of rack.

Both constants are measured here rather than taken from a datasheet: a value
read off a real rack keeps the geometric argument in the text checkable, and a
nominal one would not.

The MATLAB script data_processing.m gives the channel order for each sub-test,
and it differs between them, so each is handled separately.
"""
import io
import json
import os

import numpy as np
import mat73

from paths import CODE, DATA, FIGURES, RESULTS

ROOT = (DATA / "iteam" / "ESR_3263798"
        / "ESR3_EPAS_measurement&validation"
        / "ESR3_EPAS_measurement&validation" / "steering_hil_measurement_1")
OUT = str(RESULTS / "esr3_actuator_params.txt")
OUT_JSON = str(RESULTS / "esr3_actuator_params.json")

lines = []
params = {}


def find_capture(substr):
    """Locate CaptureData.mat whose *immediate parent* matches the sub-test.

    Matching anywhere in the path is not enough: the compliance test lives at
    Input_shaft_compliance/, and a rack-travel capture at
    Input_shaft_compliance/Rack travelAndratio/ would also match, which would
    have merged two unrelated experiments.
    """
    hits = []
    for root, _, fnames in os.walk(ROOT):
        parent = os.path.basename(root).lower().replace(" ", "").replace("_", "")
        if substr.lower() not in parent:
            continue
        for fn in fnames:
            if fn.lower().endswith(".mat") and "capture" in fn.lower():
                hits.append(os.path.join(root, fn))
    # prefer the shortest path (the direct child of the sub-test)
    return sorted(hits, key=len)


def load_mat(p):
    """Read either MAT v5 or v7.3 -- the deposit mixes both.

    steering_hil_measurement_2 is v7.3 (HDF5) while measurement_1 is v5, so a
    single loader would fail on half the data.  Trying v5 first and falling
    back keeps the distinction out of the analysis code.
    """
    import scipy.io as sio
    try:
        d = sio.loadmat(p, squeeze_me=True, struct_as_record=False)
        key = [k for k in d if not k.startswith("__")][0]
        rec = d[key]
        t = np.asarray(rec.X.Data).ravel().astype(float)
        Y = rec.Y

        def ch(i):
            return np.asarray(Y[i].Data).ravel().astype(float)

        return t, Y, ch
    except Exception:
        d = mat73.loadmat(p, verbose=False)
        key = list(d.keys())[0]
        rec = d[key]
        t = np.asarray(rec["X"]["Data"]).ravel().astype(float)
        Y = rec["Y"]

        def ch(i):
            return np.asarray(Y[i]["Data"]).ravel().astype(float)

        return t, Y, ch


def fit_line(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    A = np.vstack([np.ones_like(x), x]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ c
    r2 = 1 - np.sum((y - pred) ** 2) / max(np.sum((y - np.mean(y)) ** 2), 1e-12)
    return float(c[0]), float(c[1]), float(r2)


# ---------- 1. input shaft compliance: locked rack, twist the wheel --------
lines.append("=" * 100)
lines.append("INPUT SHAFT COMPLIANCE  (rack locked, torque vs wheel angle)")
for p in find_capture("inputshaftcompliance")[:1]:
    lines.append("")
    lines.append("  " + p.replace(str(ROOT), ".."))
    try:
        t, Y, ch = load_mat(p)
        # data_processing.m: Y1 angle[deg] Y2 force_DL Y3 force_DR Y4 torque[Nm]
        ang, trq = ch(0), ch(3)
        n = min(len(ang), len(trq))
        ang, trq = ang[:n], trq[:n]
        lines.append("     n=%d  angle %+.1f..%+.1f deg  torque %+.2f..%+.2f N m"
                     % (n, ang.min(), ang.max(), trq.min(), trq.max()))
        # only the linear middle, away from backlash and from the torque limit
        amax = np.percentile(np.abs(ang), 95)
        m = (np.abs(ang) > 0.25 * amax) & (np.abs(trq) < 0.95 * np.abs(trq).max())
        if m.sum() > 500:
            b, k_deg, r2 = fit_line(ang[m], trq[m])
            k_rad = k_deg * 180.0 / np.pi
            lines.append("     stiffness  k = %.4f N m/deg = %.2f N m/rad   R2=%.4f"
                         % (k_deg, k_rad, r2))
            lines.append("     (comparison cable in the authors' script: 102.39 N m/rad)")
            params["torsion_bar_Nm_per_rad"] = k_rad
            params["torsion_bar_R2"] = r2
    except Exception as e:
        lines.append("     FAIL %s %s" % (type(e).__name__, str(e)[:90]))

# ---------- 2. rack travel and ratio -------------------------------------
lines.append("")
lines.append("=" * 100)
lines.append("RACK TRAVEL AND RATIO  (pinion angle vs rack displacement)")
for p in find_capture("travelandratio")[:1]:
    lines.append("")
    lines.append("  " + p.replace(str(ROOT), ".."))
    try:
        t, Y, ch = load_mat(p)
        # data_processing.m: Y1 angle[deg] Y2 fDL Y3 fDR Y4 posDL[mm] Y5 posDR[mm]
        ang, pdl, pdr = ch(0), ch(3), ch(4)
        n = min(len(ang), len(pdl), len(pdr))
        ang, pdl, pdr = ang[:n], pdl[:n], pdr[:n]
        lines.append("     n=%d  angle %+.1f..%+.1f deg  posDL %+.1f..%+.1f mm"
                     % (n, ang.min(), ang.max(), pdl.min(), pdl.max()))
        m = np.isfinite(ang) & np.isfinite(pdl) & (np.abs(pdl) > 2.0)
        if m.sum() > 500:
            b, k, r2 = fit_line(pdl[m] / 1000.0, ang[m] / 180.0 * np.pi)   # rad per m
            lines.append("     ratio  SWA[rad] = %.2f * x_rack[m] + %.5f   R2=%.5f"
                         % (k, b, r2))
            deg_per_mm = k * 180.0 / np.pi / 1000.0
            mm_per_rev = 360.0 / deg_per_mm
            lines.append("     -> %.3f deg of wheel per mm of rack;  one wheel turn = %.2f mm rack"
                         % (deg_per_mm, mm_per_rev))
            lines.append("     (authors' cable in data_processing.m: 102.7192 rad/m, offset 0.0051)")
            params["ratio_rad_per_m"] = k
            params["ratio_deg_per_mm"] = deg_per_mm
            params["rack_mm_per_wheel_rev"] = mm_per_rev
            params["ratio_R2"] = r2
            # rack force available in the same file
            f_total = ch(1)[:n] + ch(2)[:n]
            if len(f_total) == n:
                lines.append("     rack force range: %+.0f .. %+.0f N"
                             % (np.nanmin(f_total), np.nanmax(f_total)))
                params["rack_force_range_N"] = [float(np.nanmin(f_total)),
                                                float(np.nanmax(f_total))]
    except Exception as e:
        lines.append("     FAIL %s %s" % (type(e).__name__, str(e)[:90]))
    if "ratio_rad_per_m" in params:
        break

io.open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
io.open(OUT_JSON, "w", encoding="utf-8").write(json.dumps(params, indent=1))
print("\n".join(lines))
