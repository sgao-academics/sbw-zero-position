# -*- coding: utf-8 -*-
"""
Test one premise against the real driving data of commaSteeringControl:
the steering-wheel zero is not 0, and it does not settle to 0 at standstill.

Selection, stated explicitly so the result cannot flatter itself:
  - vEgo < 0.5 m/s, near standstill
  - steeringPressed == False, no driver steering intent
  - |steeringAngleDeg| < 180, excluding parking manoeuvres
The distribution of steeringAngleDeg is then reported, in particular whether
its median departs from 0.
"""
import io
import os
import zipfile

import numpy as np

from paths import CODE, DATA, FIGURES, RESULTS

SRC = str(DATA / "comma_steering" / "GENESIS_G70_2018.zip")
OUT = str(RESULTS / "comma_zero_bias.json")

COLS = ["vEgo", "steeringAngleDeg", "steeringPressed", "latAccelSteeringAngle", "t"]


def load_frames(zf, names):
    for n in names:
        try:
            raw = zf.read(n).decode("utf-8", "ignore")
            if "vEgo" not in raw[:500]:
                continue
            import csv as _csv
            rdr = _csv.DictReader(io.StringIO(raw))
            for row in rdr:
                try:
                    v = float(row["vEgo"])
                    a = float(row["steeringAngleDeg"])
                    p = str(row["steeringPressed"]).strip().lower() == "true"
                    t = float(row.get("t", 0.0))
                except (ValueError, TypeError, KeyError):
                    continue
                yield v, a, p, t
        except Exception:
            continue


def main():
    with zipfile.ZipFile(SRC) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        print(f"CSV files: {len(names)}")
        vs, angs, ts = [], [], []
        for v, a, p, t in load_frames(zf, names):
            if v < 0.5 and (not p) and abs(a) < 180.0:
                vs.append(v)
                angs.append(a)
                ts.append(t)

    angs = np.asarray(angs)
    print(f"\nsamples near standstill with no steering intent: {len(angs)}")
    if len(angs) < 50:
        print("[!] too few samples: change the vehicle package or loosen the selection")
        return

    q = np.percentile(angs, [5, 25, 50, 75, 95])
    print(f"  steeringAngleDeg  median = {q[2]:+.2f} deg")
    print(f"  5/25/75/95 percentiles = {q[0]:+.2f} / {q[1]:+.2f} / {q[3]:+.2f} / {q[4]:+.2f}")
    print(f"  mean +- SD = {angs.mean():+.2f} +- {angs.std():.2f} deg")
    print(f"  share with |angle| > 1 deg = {np.mean(np.abs(angs) > 1.0)*100:.1f}%")
    print(f"  share with |angle| > 3 deg = {np.mean(np.abs(angs) > 3.0)*100:.1f}%")

    # per-segment median departure from 0; only inside a segment do the
    # vehicle and its zero stay fixed
    seg_id = np.arange(len(angs))
    import json
    res = {
        "source": "commaSteeringControl GENESIS_G70_2018 (MIT)",
        "filter": "vEgo<0.5 m/s, steeringPressed=False, |angle|<180deg",
        "n_samples": int(len(angs)),
        "median_deg": float(q[2]),
        "percentiles_5_25_75_95": [float(x) for x in q],
        "mean_deg": float(angs.mean()),
        "sd_deg": float(angs.std()),
        "frac_gt_1deg": float(np.mean(np.abs(angs) > 1.0)),
        "frac_gt_3deg": float(np.mean(np.abs(angs) > 3.0)),
        "note": "probe only - real-road EPS data, steering wheel angle from EPS sensor",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n-> {OUT}")


if __name__ == "__main__":
    main()
