"""Batch PCVP + CORA reconstruction for the data/20260604 datasets.

Each dataset folder under data/20260604/ holds one or more 9-frame (3 angle x
3 phase) SIM .tif stacks:
  beads_1, beads_2, cell_1..4   -> same sample imaged at 5 powers (100/75/50/25/10 mW)
  other_cells                   -> several independent cells (100 mW each)

Reconstruction parameters (user-specified, 2026-06-07):
  dx = 72.2 nm, lambda = 515 nm, NA = 1.5 (NA_det = NA_illum),
  eta (resolution-improvement factor) = 0.3, PCVP search band = +/-20 px.

This is a thin driver: it reuses scripts/reconstruct_beads_pcvp.py::run_one
verbatim (the validated bead PCVP+CORA pipeline) so the per-tif outputs match
result/20260520/...  exactly. The only customisation is the output folder
naming -- we mirror the data layout as

  result/20260604/<dataset>/<tif_stem>/{SR_image.tif, ..., qc.json}

by overriding reconstruct_beads_pcvp.short_name to return the full unique tif
stem (the default short_name collapses different datasets to "beads_100mW",
which would collide across beads_1/beads_2/cells).
"""
from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import reconstruct_beads_pcvp as R  # noqa: E402

# --- output folder name = full unique tif stem (mirror, no collisions) -------
R.short_name = lambda fname: Path(fname).stem  # noqa: E731

# --- fixed acquisition / reconstruction parameters ---------------------------
PARAMS = {
    "NA": 1.5,
    "Lambda": 515.0,          # nm (emission; build_meta sets lambda_ex = lambda_em)
    "dx": 72.2,               # nm/pixel (binning 2x2, from info.txt: 0.07222 um)
    "illumination_factor": 0.3,  # eta
}
Q_BAND_PX = 20.0
METHOD = "cora"
MU_REL = 1e-3
SUPPORT_THRESH_REL = 1e-4
APO_FWHM_FRAC = 1.3

DATA_ROOT = PROJECT_ROOT / "data" / "20260604"
OUT_ROOT = PROJECT_ROOT / "result" / "20260604"


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    datasets = sorted(p for p in DATA_ROOT.iterdir() if p.is_dir())
    if not datasets:
        raise SystemExit(f"No dataset folders in {DATA_ROOT}")

    tasks = []
    for ds in datasets:
        for tif in sorted(ds.glob("*.tif")):
            tasks.append((ds.name, tif))
    print(f"Found {len(tasks)} stacks across {len(datasets)} datasets:")
    for ds in datasets:
        n = len(sorted(ds.glob("*.tif")))
        print(f"  {ds.name}: {n} stacks")

    summary = []
    t_start = time.time()
    for i, (ds_name, tif) in enumerate(tasks, 1):
        out_root = OUT_ROOT / ds_name
        print(f"\n[{i}/{len(tasks)}] dataset={ds_name}")
        try:
            rec = R.run_one(
                tif, PARAMS, out_root,
                q_band_px=Q_BAND_PX, w1=1.2, w2=0.1, method=METHOD,
                mu_rel=MU_REL, support_thresh_rel=SUPPORT_THRESH_REL,
                apo_fwhm_frac=APO_FWHM_FRAC,
            )
            rec["_dataset"] = ds_name
            rec["_rel_out"] = f"{ds_name}/{Path(tif.name).stem}"
            summary.append(rec)
        except Exception as exc:  # noqa: BLE001 -- keep batch going, record failure
            print(f"  !! FAILED: {exc}")
            traceback.print_exc()
            summary.append({
                "_dataset": ds_name,
                "file": tif.name,
                "error": str(exc),
            })

    with open(OUT_ROOT / "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    dt = time.time() - t_start
    ok = sum(1 for r in summary if "error" not in r)
    print(f"\nAll done in {dt/60:.1f} min. {ok}/{len(tasks)} succeeded.")
    print(f"Summary -> {OUT_ROOT / '_summary.json'}")


if __name__ == "__main__":
    main()
