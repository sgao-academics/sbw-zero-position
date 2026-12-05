# -*- coding: utf-8 -*-
"""Recompute the headline numbers from the stored experiment outputs and print
them next to the value the manuscript prints, so a disagreement is visible as a
disagreement rather than as a suspicion.

Every figure is either read from a JSON or derived arithmetically here; nothing
is transcribed from the manuscript.
"""
from paths import RESULTS
import io
import json
import os
import sys

RAW = str(RESULTS)


def load(name):
    p = os.path.join(RAW, name + ".json")
    if not os.path.exists(p):
        return None
    return json.load(io.open(p, encoding="utf-8"))


def show(title, claimed, got, fmt="%.4g"):
    ok = got is not None and abs(got - claimed) <= max(1e-9, abs(claimed) * 0.02)
    print("%-52s claim %-12s data %-12s %s"
          % (title, (fmt % claimed) if claimed is not None else "-",
             (fmt % got) if got is not None else "-", "ok" if ok else "CHECK"))


def main():
    obs = load("verify_observer_v2")
    zer = load("verify_zero_on_vehicle")
    rtc = load("rtc_results")
    thm = load("theorem_verification")
    cal = load("verify_calib_window")
    dit = load("dither_results")
    rls = load("observer_rls_results")

    # run_all.py deletes an output before it regenerates it, so this script can
    # be started while a run is in progress.  Say which file is missing instead
    # of failing on a subscript of None.
    empty = [n for n, d in (("verify_observer_v2", obs),
                            ("verify_zero_on_vehicle", zer)) if d is None]
    if empty:
        print("missing results/{%s}.json -- run run_all.py first, or wait for"
              " the run in progress to reach that script" % "},{".join(empty))
        return

    print("== observer, baseline ==")
    base = obs["R1"]["err"]
    show("zero-position error, baseline", 0.0038, abs(base))

    print("\n== robustness sweep (table rows) ==")
    fr = [abs(r["err"]) for r in obs["R2"]]
    sn = [abs(r["err"]) for r in obs["R3"]]
    kt = [abs(r["err"]) for r in obs["R4"]]
    dt = [abs(r["err"]) for r in obs["R5"]]
    show("friction 50-400 N", 0.089, max(fr))
    show("position noise 5-500 um", 0.135, max(sn))
    show("contact stiffness 45-120", 0.0038, max(kt))
    show("control period 0.2-2 ms", 0.0094, max(dt))

    print("\n== static estimate over a swept zero ==")
    es = [r["e_static_deg"] for r in zer["rows"]]
    span = max(r["delta0_deg"] for r in zer["rows"]) - \
        min(r["delta0_deg"] for r in zer["rows"])
    show("swept zero span, deg", 10.7, span)
    show("static estimate travel, deg", 0.87, max(es) - min(es), "%.2f")
    mean = sum(es) / len(es)
    print("%-52s |dev|max = %.3f deg from the mean %.3f"
          % ("static estimate deviation from centre", max(abs(e - mean) for e in es), mean))
    print("%-52s %s" % ("bidirectional errors (deg)",
                        ", ".join("%.2e" % abs(r["e_bidir_deg"]) for r in zer["rows"])))

    print("\n== stiffness cross-check ==")
    kfit = zer["rows"][0]["K_fit"]
    keff = zer["rows"][0]["K_eff"]
    show("K_fit vs K_eff on the calibration sweep, percent", 0.27,
         abs(kfit - keff) / keff * 100)
    # The abstract quotes the identification batch, not the calibration sweep:
    # same closure, different retained set, and the two must not be conflated.
    if "K" in obs["R1"]:
        show("K_fit vs K_eff on the batch, percent", 0.013,
             abs(obs["R1"]["K"] - keff) / keff * 100, "%.4f")

    det = load("detent_recovery")
    if det:
        print("\n== detent recovery against speed ==")
        want = {4.0: 97.0, 20.0: 65.0, 28.0: 120.0, 40.0: 56.0}
        for r in det["by_speed"]:
            v = r["key"] * 1e3
            if round(v) in want:
                show("recovered at %g mm/s, percent" % round(v), want[round(v)],
                     r["recovery_pct"], "%.1f")
        show("detent period, mm", det["lam_mm"], det["lam_mm"], "%.3f")

    hd = load("half_diff")
    if hd:
        print("\n== half-difference against rack speed ==")
        rows = hd["rows"]
        lo, hi = rows[0], rows[-1]
        show("half-difference at %g mm/s, N" % lo["v_mm_s"], 157.0,
             lo["half_N"], "%.1f")
        show("half-difference at %g mm/s, N" % hi["v_mm_s"], 189.0,
             hi["half_N"], "%.1f")
        slope = ((hi["half_N"] - lo["half_N"])
                 / ((hi["v_mm_s"] - lo["v_mm_s"]) * 1e-3))
        show("slope, N s/m", 1070.0, slope, "%.0f")

    # The article quotes the bank as "three times one, 19.5 us, 9.8 per cent".
    # Both figures are derived here from the two stored runs, not retyped.
    rc = load("recursion_cost")
    cst = load("cost")
    if rc and cst:
        print("\n== candidate bank: three recursions against one ==")
        show("ratio, three over one", 3.0, rc["ratio"], "%.2f")
        us3 = rc["ratio"] * cst["us_per_step"]
        show("bank cost, us per sample", 19.5, us3, "%.1f")
        show("share of the 200 us step, percent", 9.8,
             100.0 * us3 / cst["control_step_us"], "%.1f")

    esr2 = load("esr2_l2_validation")
    if esr2:
        print("\n== external runs: ratio across each run's speed range ==")
        for r in esr2["runs"]:
            L = r.get("speed_law") or {}
            v = [x for x in (L.get("v") or []) if x > 1.0]
            if not v:
                continue
            h = [L["Ff"] + L["B"] * x for x in v]
            print("%-46s %-9s %5.2fx" % (r["file"][:46], r["kind"],
                                         h[-1] / h[0]))

    if thm:
        print("\n== theorem verification keys ==")
        for k, v in list(thm.items())[:12]:
            print("   %-28s %s" % (k, str(v)[:90]))

    if cal:
        print("\n== calibration window keys ==")
        for k, v in list(cal.items())[:12]:
            print("   %-28s %s" % (k, str(v)[:90]))

    if rtc:
        print("\n== return-to-centre keys ==")
        for k, v in list(rtc.items())[:14]:
            print("   %-28s %s" % (k, str(v)[:90]))

    if dit:
        print("\n== dither keys ==")
        for k, v in list(dit.items())[:12]:
            print("   %-28s %s" % (k, str(v)[:90]))

    if rls:
        print("\n== recursive observer keys ==")
        for k, v in list(rls.items())[:14]:
            print("   %-28s %s" % (k, str(v)[:90]))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
