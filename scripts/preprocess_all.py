"""Demodulate every recording and detect ECG R-peaks, caching the results.

    python scripts/preprocess_all.py [--workers 6] [--force]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ahm.io import find_recordings  # noqa: E402
from ahm.pipeline import load_cached, preprocess  # noqa: E402


def _job(p: str, force: bool) -> str:
    return str(preprocess(p, force=force))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    files = find_recordings()
    if not files:
        sys.exit("No recordings found. Run download_data.py and/or set AHM_DATA_DIR.")
    print(f"{len(files)} recordings")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_job, str(f), args.force): f for f in files}
        for k, fut in enumerate(as_completed(futs), 1):
            d = load_cached(fut.result())
            print(f"[{k:3d}/{len(files)}] {d['subject']} {d['scenario']:9s} {d['duration']:6.0f} s  "
                  f"ECG lead {d['ecg_lead']} rr_ok={d['ecg_rr_score']:.3f}  ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
