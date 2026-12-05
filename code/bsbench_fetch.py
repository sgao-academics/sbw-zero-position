# -*- coding: utf-8 -*-
"""Download the ball-screw bench files used by bsbench_haldiff.py.

The deposit is 263 MB in total; only the constant-velocity group is needed here,
which is 83 MB in twenty-four files.  The data are CC BY 4.0 and are not
redistributed with this package, so this script fetches them from DaRUS.

    python code/bsbench_fetch.py              # the constant-velocity group
    python code/bsbench_fetch.py --all        # every file in the deposit

Files already present with a plausible size are left alone, so the script is
safe to re-run and resumes a partial download by skipping what landed.
"""
import argparse
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from paths import DATA

BASE = DATA / "darus_bsbench"
PID = "doi:10.18419/DARUS-3003"
API = "https://darus.uni-stuttgart.de/api"
UA = {"User-Agent": "Mozilla/5.0 (reproduction package)"}


def listing():
    url = "%s/datasets/:persistentId/?persistentId=%s" % (API, PID)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        d = json.loads(r.read().decode("utf-8"))
    files = d["data"]["latestVersion"]["files"]
    return [(f["dataFile"]["filename"], f["dataFile"]["id"],
             f["dataFile"].get("filesize", 0)) for f in files]


def fetch(item):
    name, fid, size = item
    path = os.path.join(str(BASE), name)
    if os.path.exists(path) and os.path.getsize(path) > 0.9 * size:
        return name, "cached"
    url = "%s/access/datafile/%d" % (API, fid)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                        timeout=180) as r:
                blob = r.read()
            with open(path, "wb") as fh:
                fh.write(blob)
            return name, "%.1f MB" % (len(blob) / 1e6)
        except Exception as exc:
            if attempt == 2:
                return name, "FAILED %r" % (exc,)
            time.sleep(3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="every file in the deposit, not just the constant-velocity group")
    args = ap.parse_args()

    os.makedirs(str(BASE), exist_ok=True)
    items = listing()
    if not args.all:
        items = [it for it in items if it[0].startswith("const_v")]
    total = sum(it[2] for it in items) / 1e6
    print("fetching %d files, %.1f MB, into %s" % (len(items), total, BASE))
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, status in sorted(pool.map(fetch, items)):
            print("  %-26s %s" % (name, status), flush=True)
    print("done; bsbench_haldiff.py can now run")
