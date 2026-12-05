# -*- coding: utf-8 -*-
"""Characterise the periodic ripple of the mean branch.

On a tyre-free bench the elastic term K(x - x0) vanishes, so whatever is left in
the mean branch is f_cog(x) -- the cogging torque of the second Proposition.  If
the ripple has a well-defined period tied to the rack pitch, the decomposition
gains its second term from measurement rather than from assumption, which is
worth more than the flat-line statement the figure currently makes.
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
OUT = str(RESULTS / "esr3_cogging.txt")
OUT_JSON = str(RESULTS / "esr3_cogging.json")

CH_ANGLE, CH_TORQUE, CH_RATE = 1, 6, 9
DEG_PER_MM = 5.885      # measured in esr3_actuator_params.py

lines = []
res = {}

for fn, nominal in [("9_Robot_13degps.mat", 13), ("15_Robot_45degps.mat", 45)]:
    p = os.path.join(BASE, fn)
    d = mat73.loadmat(p, verbose=False)
    rec = d[list(d.keys())[0]]
    Y = rec["Y"]

    def ch(i):
        return np.asarray(Y[i]["Data"]).ravel().astype(float)

    ang, trq, rate = ch(CH_ANGLE), ch(CH_TORQUE), ch(CH_RATE)
    n = min(len(ang), len(trq), len(rate))
    ang, trq, rate = ang[:n], trq[:n], rate[:n]

    # --- build the mean branch on an even angle grid ------------------
    # Only steady-|v| samples: at the turn-arounds the torque relaxes and would
    # masquerade as a very long-period ripple.
    m = (np.abs(rate) > 0.75 * nominal) & (np.abs(ang) < 520)
    up = m & (rate > 0)
    dn = m & (rate < 0)
    grid = np.arange(-520, 521, 1.0)
    mean = np.full(len(grid), np.nan)
    for i, g in enumerate(grid):
        mu = up & (np.abs(ang - g) <= 0.6)
        md = dn & (np.abs(ang - g) <= 0.6)
        if mu.sum() < 8 or md.sum() < 8:
            continue
        mean[i] = 0.5 * (np.median(trq[mu]) + np.median(trq[md]))

    ok = np.isfinite(mean)
    g, y = grid[ok], mean[ok]
    lines.append("=" * 96)
    lines.append("%s   (%d grid points, mean branch %+.3f .. %+.3f N m)"
                 % (fn, len(g), y.min(), y.max()))

    # --- remove any residual linear trend before the spectrum ---------
    A = np.vstack([np.ones_like(g), g]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    y_det = y - A @ coef
    lines.append("   linear part: %.5f + %.6f*theta  ->  K = %.5f N m/deg"
                 % (coef[0], coef[1], coef[1]))
    lines.append("   ripple after detrend: rms %.3f N m, peak %.3f N m"
                 % (np.std(y_det), np.max(np.abs(y_det))))

    # --- spectrum in cycles per degree --------------------------------
    step = float(np.median(np.diff(g)))
    ys = y_det - np.mean(y_det)
    win = np.hanning(len(ys))
    spec = np.abs(np.fft.rfft(ys * win))
    freq = np.fft.rfftfreq(len(ys), d=step)          # cycles per degree
    spec[0] = 0
    top = np.argsort(spec)[::-1][:6]
    lines.append("   dominant periods:")
    peaks = []
    for k in top:
        if freq[k] <= 0:
            continue
        period_deg = 1.0 / freq[k]
        # parabolic refinement around the peak
        if 0 < k < len(spec) - 1:
            a, b, c2 = spec[k - 1], spec[k], spec[k + 1]
            denom = (a - 2 * b + c2)
            dk = 0.5 * (a - c2) / denom if abs(denom) > 1e-12 else 0.0
        else:
            dk = 0.0
        f_ref = freq[k] + dk * (freq[1] - freq[0])
        p_ref = 1.0 / f_ref if f_ref > 0 else float("nan")
        peaks.append({"period_deg": float(p_ref),
                      "period_mm": float(p_ref / DEG_PER_MM),
                      "amplitude": float(spec[k])})
        lines.append("     period %6.1f deg  = %5.2f mm rack   amplitude %7.1f"
                     % (p_ref, p_ref / DEG_PER_MM, spec[k]))
    res[fn] = {"detrended_rms": float(np.std(y_det)),
               "slope_Nm_per_deg": float(coef[1]),
               "peaks": peaks[:5]}

    # --- is the ripple symmetric about zero? --------------------------
    # Cogging is odd about each tooth boundary but symmetric in the mean; the
    # useful check is that it oscillates about zero rather than sitting on one
    # side, which would indicate a bias rather than cogging.
    lines.append("   above/below zero: %d / %d points (balance %.2f)"
                 % (int(np.sum(y_det > 0)), int(np.sum(y_det < 0)),
                    np.sum(y_det > 0) / max(len(y_det), 1)))

# a sanity number: rack pitch implied by the strongest period
if res:
    first = list(res.values())[0]
    if first["peaks"]:
        p = first["peaks"][0]["period_mm"]
        lines.append("")
        lines.append("strongest period %.2f mm of rack; for an 8-tooth pinion the "
                     "pitch would be about %.2f mm" % (p, p / 1.0))

io.open(OUT, "w", encoding="utf-8").write("\n".join(lines) + "\n")
io.open(OUT_JSON, "w", encoding="utf-8").write(json.dumps(res, indent=1))
print("\n".join(lines))
