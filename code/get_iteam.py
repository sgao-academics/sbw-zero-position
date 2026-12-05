# -*- coding: utf-8 -*-
"""Download and unpack the ITEAM deposits used for the bench validation.

Record 3263798 carries the ESR 3 electric power steering measurements:

    ESR3_EPAS_measurement&validation.zip   quasi-static characterisation and
                                           the two rate sweeps, used by
                                           esr3_actuator_params.py,
                                           esr3_cogging.py and validate_l2_esr3.py
    ESR3_HIL&DILtests.zip                  hardware- and driver-in-the-loop runs

Both deposits are CC BY 4.0, so no institutional approval is needed.  Files
land under data/external/iteam/ESR_<record id>/ in this package, which is the
layout the analysis scripts expect.

    python get_iteam.py                       the two ESR 3 archives
    python get_iteam.py '{"3263798": ["..."]}'   an explicit record/file map
"""
import io
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request
import zipfile

from paths import CODE, DATA, FIGURES, RESULTS

CTX = ssl.create_default_context()
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

DEST = str(DATA / "iteam")
LOG = str(RESULTS / "iteam_download.log")

# record id -> files we want
WANT = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {
    "3263798": ["ESR3_EPAS_measurement&validation.zip", "ESR3_HIL&DILtests.zip"],
}

lines = []


def fetch(rid, key):
    url = ("https://zenodo.org/api/records/%s/files/%s/content"
           % (rid, urllib.parse.quote(key, safe="")))
    outdir = os.path.join(DEST, "ESR_" + rid)
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, key)
    if os.path.exists(out) and os.path.getsize(out) > 100000:
        lines.append("skip (already there) %s  %.1f MB"
                     % (key, os.path.getsize(out) / 1e6))
        return out, True
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=120, context=CTX) as r, \
                open(out, "wb") as fh:
            total = int(r.headers.get("Content-Length") or 0)
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
        dt = time.time() - t0
        lines.append("ok   %-46s %7.2f MB  %5.1fs  %5.2f MB/s"
                     % (key, done / 1e6, dt, done / 1e6 / max(dt, 1e-6)))
        if total and done != total:
            lines.append("     WARNING content-length %d != %d" % (total, done))
        return out, True
    except Exception as e:
        lines.append("FAIL %-46s %s %s" % (key, type(e).__name__, str(e)[:90]))
        return None, False


for rid, keys in WANT.items():
    lines.append("")
    lines.append("=" * 88)
    lines.append("record %s" % rid)
    for k in keys:
        path, ok = fetch(rid, k)
        if not ok or not path:
            continue
        # unpack shallowly -- the ITEAM archives are often nested
        dest = os.path.join(os.path.dirname(path), os.path.splitext(k)[0])
        try:
            with zipfile.ZipFile(path) as z:
                bad = z.testzip()
                names = z.namelist()
                z.extractall(dest)
            lines.append("     unpacked %d entries -> %s" % (len(names), dest))
            if bad:
                lines.append("     WARN corrupt member: %s" % bad)
        except Exception as e:
            lines.append("     UNPACK FAIL %s %s" % (type(e).__name__, str(e)[:80]))

io.open(LOG, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n".join(lines))
