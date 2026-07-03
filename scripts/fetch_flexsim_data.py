"""Download FlexSIM Example datasets.

Run this on a machine with open network access (NOT inside the sandbox).
It uses the parsed URLs from benchmarks/flexsim_examples.py and caches
into runs/flexsim_cache/<dataset-id>/<filename>.

Usage:
    python scripts/fetch_flexsim_data.py                    # fetch all direct-tif datasets
    python scripts/fetch_flexsim_data.py --id 1_TIRF_Tubulin  # one
    python scripts/fetch_flexsim_data.py --include-archives   # also grab rar/7z/zip bundles
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(_HERE, os.pardir)))

from benchmarks.flexsim_examples import (
    discover_datasets, _DEFAULT_CACHE_DIR)


def main():
    ap = argparse.ArgumentParser(description="Download FlexSIM example raw data")
    ap.add_argument("--flexsim-root", default=None,
                    help="Path to FlexSIM repo (default auto-detect)")
    ap.add_argument("--cache-dir", default=None,
                    help="Output cache dir (default runs/flexsim_cache)")
    ap.add_argument("--id", action="append", default=None,
                    help="Only fetch this dataset id (may be repeated)")
    ap.add_argument("--include-archives", action="store_true",
                    help="Also download rar/7z/zip bundles (you will have to "
                         "extract them yourself)")
    ap.add_argument("--force", action="store_true",
                    help="Re-download even if cached")
    args = ap.parse_args()

    cache = args.cache_dir or _DEFAULT_CACHE_DIR
    os.makedirs(cache, exist_ok=True)

    dsets = discover_datasets(args.flexsim_root)
    if args.id:
        wanted = set(args.id)
        dsets = [d for d in dsets if d.id in wanted]
    if not args.include_archives:
        dsets = [d for d in dsets if d.is_directly_loadable()]

    print(f"Will fetch {len(dsets)} dataset(s) into {cache}")
    n_ok = n_err = n_skip = 0
    for d in dsets:
        fname = d.data_filename or os.path.basename(d.data_url.split("?")[0])
        out_dir = os.path.join(cache, d.id)
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, fname)
        if os.path.exists(out) and not args.force:
            sz = os.path.getsize(out) / 1e6
            print(f"  [cached] {d.id}  ({sz:.1f} MB)")
            n_skip += 1
            continue
        print(f"  [fetch]  {d.id}  <- {d.data_url}")
        try:
            urllib.request.urlretrieve(d.data_url, out + ".part")
            os.replace(out + ".part", out)
            sz = os.path.getsize(out) / 1e6
            print(f"    ok ({sz:.1f} MB) -> {out}")
            n_ok += 1
        except Exception as e:
            print(f"    ERROR: {e}")
            n_err += 1
            if os.path.exists(out + ".part"):
                try: os.remove(out + ".part")
                except OSError: pass
    print(f"\nDone: {n_ok} fetched / {n_skip} cached / {n_err} failed")


if __name__ == "__main__":
    main()
