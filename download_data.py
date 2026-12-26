"""Download the clinical radar vital-signs dataset from Figshare.

Schellenberger et al. (2020), "A dataset of clinically recorded radar vital
signs with synchronised reference sensor signals", Scientific Data 7, 291.
Data DOI: 10.6084/m9.figshare.12186516

The data are NOT redistributed with this repository. This script fetches the
original archives from Figshare, checks their MD5 sums and unpacks them.

Usage
-----
    python download_data.py                 # all 30 subjects
    python download_data.py --parts 1       # subjects 01-10 only
    python download_data.py --data-dir D:/radar_data

The target folder defaults to $AHM_DATA_DIR, or ./data if that is not set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ARTICLE_ID = 12186516
API_URL = f"https://api.figshare.com/v2/articles/{ARTICLE_ID}"
CHUNK = 1 << 20  # 1 MiB

# Archive name -> part number used on the command line
PARTS = {
    "datasets_subject_01_to_10_scidata.zip": 1,
    "datasets_subject_11_to_20_scidata.zip": 2,
    "datasets_subject_21_to_30_scidata.zip": 3,
}


def default_data_dir() -> Path:
    return Path(os.environ.get("AHM_DATA_DIR", Path(__file__).parent / "data"))


def list_files() -> list[dict]:
    req = urllib.request.Request(API_URL, headers={"User-Agent": "dataset-downloader"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["files"]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    headers = {"User-Agent": "dataset-downloader"}
    if done:
        headers["Range"] = f"bytes={done}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "ab" if done else "wb") as out:
        if done and resp.status != 206:  # server ignored the range request
            out.seek(0)
            out.truncate()
            done = 0
        last_pct = -1
        while True:
            block = resp.read(CHUNK)
            if not block:
                break
            out.write(block)
            done += len(block)
            pct = int(100 * done / size) if size else 0
            if pct != last_pct and pct % 5 == 0:
                print(f"  {dest.name}: {pct:3d}% ({done / 1e9:.2f} / {size / 1e9:.2f} GB)", flush=True)
                last_pct = pct
    tmp.replace(dest)


def safe_extract(zip_path: Path, target: Path) -> None:
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            out = (target / member.filename).resolve()
            if target not in out.parents and out != target:
                raise RuntimeError(f"Refusing to extract outside target: {member.filename}")
        zf.extractall(target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=default_data_dir())
    ap.add_argument("--parts", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3],
                    help="which archives to fetch (1: subjects 1-10, 2: 11-20, 3: 21-30)")
    ap.add_argument("--keep-zip", action="store_true", help="keep archives after extraction")
    args = ap.parse_args(argv)

    data_dir: Path = args.data_dir
    raw_dir = data_dir / "raw"
    zip_dir = data_dir / "zips"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data directory: {data_dir.resolve()}")

    files = list_files()
    wanted = [f for f in files if PARTS.get(f["name"]) in args.parts or f["name"].endswith(".xlsx")]

    for f in wanted:
        name, size, url, md5 = f["name"], f["size"], f["download_url"], f.get("computed_md5")
        marker = raw_dir / f".{name}.done"
        if marker.exists():
            print(f"[skip] {name} already extracted")
            continue
        dest = (raw_dir if name.endswith(".xlsx") else zip_dir) / name
        if not (dest.exists() and dest.stat().st_size == size):
            print(f"[get ] {name} ({size / 1e9:.2f} GB)")
            download(url, dest, size)
        if md5:
            got = md5sum(dest)
            if got != md5:
                print(f"[fail] MD5 mismatch for {name}: {got} != {md5}", file=sys.stderr)
                dest.unlink()
                return 1
            print(f"[ ok ] MD5 verified for {name}")
        if name.endswith(".zip"):
            print(f"[unzip] {name}")
            safe_extract(dest, raw_dir)
            if not args.keep_zip:
                dest.unlink()
        marker.touch()

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
