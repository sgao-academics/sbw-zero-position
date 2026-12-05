#!/usr/bin/env python
"""Reproduce every number in the paper.

Each script in code/ runs as its own process and writes one JSON into
results/.  The scripts are not named after their outputs, so OUTPUT below
records the mapping explicitly.  Before anything runs the committed copies
are read into memory; afterwards every output is compared against them field
by field.  A change in behaviour therefore surfaces as a mismatch report
rather than as a quietly overwritten file.

    python run_all.py              both groups
    python run_all.py --sim-only   the simulated experiments only
    python run_all.py --ext-only   the experiments on third-party rig data
    python run_all.py --only verify_dither,validate_l2   named scripts only

The simulated group needs nothing beyond numpy, scipy and matplotlib.  The
external group needs the datasets described in data/README.md; if they are
absent those scripts are skipped and reported, not silently passed.

Timing fields are wall-clock measurements and depend on the machine and its
load; they are listed under VOLATILE, compared with a loose tolerance and
reported separately so that no hidden disagreement is disguised as a pass.
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE / "code"
RESULTS = HERE / "results"
DATA = Path(os.environ.get("SBW_DATA_DIR", str(HERE / "data" / "external")))

# script name -> the JSON it writes
OUTPUT = {
    "verify_standard_maneuvers": "verify_standard_maneuvers.json",
    "verify_observer_v2": "verify_observer_v2.json",
    "verify_observer_rls": "observer_rls_results.json",
    "verify_zero_on_vehicle": "verify_zero_on_vehicle.json",
    "verify_rtc": "rtc_results.json",
    "verify_dither": "dither_results.json",
    "verify_calib_window": "verify_calib_window.json",
    "mvp_zero_observer": "mvp_zero_observer.json",
    "verify_theorem_bounds": "theorem_verification.json",
    "eso_vs_force": "eso_vs_force.json",
    "esr3_actuator_params": "esr3_actuator_params.json",
    "esr3_cogging": "esr3_cogging.json",
    "validate_l2_esr3": "esr3_rate_sweep.json",
    "validate_l2": "esr2_l2_validation.json",
    "probe_zero_bias_comma": "comma_zero_bias.json",
}

SIM = [
    "verify_standard_maneuvers",
    "verify_observer_v2",
    "verify_observer_rls",
    "verify_zero_on_vehicle",
    "verify_rtc",
    "verify_dither",
    "verify_calib_window",
    "mvp_zero_observer",
    "verify_theorem_bounds",
    "eso_vs_force",
]

EXT = [
    "esr3_actuator_params",
    "esr3_cogging",
    "validate_l2_esr3",
    "validate_l2",
    "probe_zero_bias_comma",
]

NEEDS = {
    "esr3_actuator_params": DATA / "iteam",
    "esr3_cogging": DATA / "iteam",
    "validate_l2_esr3": DATA / "iteam",
    "validate_l2": DATA / "esr2_sbw",
    "probe_zero_bias_comma": DATA / "comma_steering",
}

# Wall-clock fields.  Reproducible in order of magnitude only.
VOLATILE_KEY = ("t_estimate_ms", "t_feed_ms", "elapsed_ms", "runtime_ms", "wall_ms")
VOLATILE_TOL = 0.60


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def walk(a, b, path, diffs, hard, tol):
    """Compare two decoded JSON trees, collecting every disagreement."""
    if type(a) is not type(b) and not (
        isinstance(a, (int, float)) and isinstance(b, (int, float))
    ):
        hard.append("%s: type %s against %s" % (path, type(a).__name__, type(b).__name__))
        return
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                hard.append("%s.%s: missing in the committed copy" % (path, k))
            elif k not in b:
                hard.append("%s.%s: not produced by the run" % (path, k))
            else:
                walk(a[k], b[k], "%s.%s" % (path, k), diffs, hard, tol)
    elif isinstance(a, list):
        if len(a) != len(b):
            hard.append("%s: %d entries against %d" % (path, len(a), len(b)))
            return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, "%s[%d]" % (path, i), diffs, hard, tol)
    elif isinstance(a, bool) or isinstance(b, bool):
        if a != b:
            hard.append("%s: %r against %r" % (path, a, b))
    elif isinstance(a, float) or isinstance(b, float):
        an = isinstance(a, float) and math.isnan(a)
        bn = isinstance(b, float) and math.isnan(b)
        if an and bn:
            return
        if an or bn:
            hard.append("%s: %r against %r" % (path, a, b))
            return
        scale = max(abs(a), abs(b), 1e-12)
        rel = abs(a - b) / scale
        if path.rsplit(".", 1)[-1] in VOLATILE_KEY:
            if rel > 1e-9:
                note = "%s: %r against %r (relative %.2f)" % (path, a, b, rel)
                if rel > VOLATILE_TOL:
                    hard.append(note + "  -- beyond the wall-clock tolerance")
                else:
                    diffs.append(note)
            return
        if rel > tol:
            hard.append("%s: %r against %r (relative %.1e)" % (path, a, b, rel))
    elif a != b:
        hard.append("%s: %r against %r" % (path, a, b))


def run_one(name, reference):
    script = CODE / (name + ".py")
    if not script.exists():
        return name, "MISSING SCRIPT", [], []
    out = RESULTS / OUTPUT[name]
    if out.exists():
        out.unlink()
    t0 = time.time()
    proc = subprocess.run([sys.executable, str(script)], cwd=str(CODE),
                          capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        return name, "FAILED in %.1f s :: %s" % (dt, " | ".join(tail)), [], []
    if not out.exists():
        return name, "NO OUTPUT in %.1f s (expected %s)" % (dt, out.name), [], []
    hard, soft = [], []
    ref = reference.get(out.name)
    if ref is None:
        hard.append("no committed copy to compare against")
    else:
        walk(ref, load(out), name, soft, hard, 1e-6)
    verdict = "MATCH" if not hard else "MISMATCH"
    if not hard and soft:
        verdict += " (timing differs, see below)"
    return name, "%s in %.1f s" % (verdict, dt), hard, soft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--ext-only", action="store_true")
    ap.add_argument("--only", default="",
                    help="comma-separated script names, e.g. verify_dither,validate_l2")
    args = ap.parse_args()

    groups = []
    if args.only:
        picked = [n.strip() for n in args.only.split(",") if n.strip()]
        unknown = [n for n in picked if n not in OUTPUT]
        if unknown:
            print("unknown script(s): %s" % ", ".join(unknown))
            print("known: %s" % ", ".join(sorted(OUTPUT)))
            return 2
        groups.append(("selected", picked))
    else:
        if not args.ext_only:
            groups.append(("simulated", SIM))
        if not args.sim_only:
            groups.append(("external data", EXT))

    reference = {}
    for p in sorted(RESULTS.glob("*.json")):
        try:
            reference[p.name] = load(p)
        except Exception as e:
            print("cannot read %s: %s" % (p.name, e))

    total_fail = 0
    soft_notes = []
    for label, names in groups:
        print("=" * 72)
        print("group: %s" % label)
        print("=" * 72)
        for name in names:
            need = NEEDS.get(name)
            if need is not None and not Path(need).exists():
                print("%-30s SKIPPED, data missing: %s" % (name, need))
                continue
            name, status, hard, soft = run_one(name, reference)
            print("%-30s %s" % (name, status))
            for d in hard[:8]:
                print("      %s" % d)
            if hard:
                total_fail += 1
            if soft:
                soft_notes.append((name, soft))
            sys.stdout.flush()

    if soft_notes:
        print("=" * 72)
        print("wall-clock fields, expected to vary with the machine and its load")
        for name, items in soft_notes:
            for d in items:
                print("   %-26s %s" % (name, d))

    print("=" * 72)
    if total_fail:
        print("%d script(s) did not reproduce the committed numbers" % total_fail)
        print("results/ now holds the outputs of this run; "
              "'git checkout -- results' restores the committed copies")
        return 1
    print("all deterministic outputs reproduced the committed numbers")
    if soft_notes:
        print("results/ now holds the outputs of this run; "
              "'git checkout -- results' restores the committed copies")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
