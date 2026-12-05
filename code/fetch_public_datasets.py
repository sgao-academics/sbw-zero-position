# -*- coding: utf-8 -*-
"""Download and inventory the public steering-system datasets. Read-only: the data is never modified."""
import os
import sys
import zipfile
import urllib.request

from paths import CODE, DATA, FIGURES, RESULTS

BASE = str(DATA)
TARGETS = [
    ("volvo_sbw_forcefeedback",
     "https://zenodo.org/records/3263796/files/ESR2_SteerByWireForceFeedback.zip?download=1"),
    ("volvo_eps",
     "https://zenodo.org/records/3263796/files/ESR2_ElectricPowerAssistedSteering.rar?download=1"),
]


def dl(name, url):
    os.makedirs(BASE, exist_ok=True)
    ext = ".zip" if url.endswith(".zip?download=1") else ".rar"
    dst = os.path.join(BASE, name + ext)
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print(f"[skip] present {dst}  {os.path.getsize(dst)/1e6:.2f} MB")
        return dst
    print(f"[get ] {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst, "wb") as f:
        f.write(r.read())
    print(f"[ok  ] {dst}  {os.path.getsize(dst)/1e6:.2f} MB")
    return dst


def peek_zip(path, max_files=40):
    print(f"\n=== ZIP contents: {os.path.basename(path)} ===")
    with zipfile.ZipFile(path) as z:
        infos = sorted(z.infolist(), key=lambda i: -i.file_size)
        for i, info in enumerate(infos[:max_files]):
            print(f"  {info.file_size:12d}  {info.filename}")
        if len(infos) > max_files:
            print(f"  ... {len(infos)} entries in total")


if __name__ == "__main__":
    for name, url in TARGETS:
        try:
            p = dl(name, url)
            if p.endswith(".zip"):
                peek_zip(p)
            else:
                print(f"[rar] {p} needs rarfile or unrar, handled separately")
        except Exception as e:
            print(f"[FAIL] {name}: {type(e).__name__} {e}")
