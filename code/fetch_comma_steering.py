# -*- coding: utf-8 -*-
"""Fetch the smallest vehicle package of commaSteeringControl from a Hub mirror and inventory its real fields."""
import json
import os
import urllib.request
import zipfile

from paths import CODE, DATA, FIGURES, RESULTS

BASE = str(DATA / "comma_steering")
HOST = "https://hf-mirror.com"
REPO = "yangyangchen01/commaSteeringControl"


def api(path):
    req = urllib.request.Request(f"{HOST}/api/datasets/{REPO}/{path}",
                                 headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    os.makedirs(BASE, exist_ok=True)
    tree = api("tree/main/data")
    files = [(t["path"], t.get("size", 0)) for t in tree if t["type"] == "file"]
    files.sort(key=lambda x: x[1])
    print(f"{len(files)} vehicle packages, the five smallest:")
    for p, s in files[:5]:
        print(f"  {s/1e6:8.2f} MB  {p}")

    target = files[0][0]
    dst = os.path.join(BASE, os.path.basename(target))
    if not (os.path.exists(dst) and os.path.getsize(dst) > 1000):
        url = f"{HOST}/datasets/{REPO}/resolve/main/{target}"
        print(f"\n[get] {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=300) as r, open(dst, "wb") as f:
            f.write(r.read())
    print(f"[ok ] {dst}  {os.path.getsize(dst)/1e6:.2f} MB")

    with zipfile.ZipFile(dst) as z:
        infos = sorted(z.infolist(), key=lambda i: -i.file_size)
        print("\nZIP contents, first 12:")
        for i in infos[:12]:
            print(f"  {i.file_size:12d}  {i.filename}")
        # smallest readable data file
        cand = [i for i in infos if i.filename.lower().endswith(
            (".csv", ".parquet", ".txt", ".json", ".jsonl"))]
        if cand:
            pick = min(cand, key=lambda i: i.file_size)
            print(f"\n=== preview {pick.filename} ===")
            with z.open(pick) as f:
                head = f.read(4000).decode("utf-8", "ignore")
            for ln in head.splitlines()[:8]:
                print("  " + ln[:300])
        else:
            print("\n[!] no csv or parquet inside, listing every extension:")
            exts = {}
            for i in infos:
                e = os.path.splitext(i.filename)[1].lower()
                exts[e] = exts.get(e, 0) + 1
            print("   ", exts)


if __name__ == "__main__":
    main()
