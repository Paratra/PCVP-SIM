"""Re-render the PCVP score maps for the existing data/20260604 reconstructions
in the manuscript figure style (figures/score_maps_re1.95_dBW10/), WITHOUT
re-running CORA.

For each result/20260604/<dataset>/<stem>/ folder it reads the used q from
qc.json, reloads the matching raw stack (floor-subtracted exactly as the
pipeline does), rebuilds the PCVP coherence map, and overwrites the three score
PNGs per direction via reconstruct_beads_pcvp.save_pcvp_score_maps (now styled).
A single shared standalone colorbar is written to result/20260604/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import reconstruct_beads_pcvp as R  # noqa: E402
from plot_score_maps_3d import _save_standalone_colorbar  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "data" / "20260604"
OUT_ROOT = PROJECT_ROOT / "result" / "20260604"


def meta_from_qc(qc: dict) -> dict:
    m = qc["meta"]
    return dict(H=int(m["H"]), W=int(m["W"]), dx=float(m["dx"]),
                NA_det=float(m["NA_det"]), NA_illum=float(m.get("NA_illum", m["NA_det"])),
                lambda_em=float(m["lambda_em"]), lambda_ex=float(m.get("lambda_ex", m["lambda_em"])),
                eta=float(m.get("eta", 0.3)), n_angles=int(m.get("n_angles", 3)),
                n_phases=int(m.get("n_phases", 3)))


def main() -> None:
    folders = sorted(p for p in OUT_ROOT.glob("*/*") if (p / "qc.json").exists())
    print(f"Re-plotting score maps for {len(folders)} reconstructions ...")
    t0 = time.time()
    for i, folder in enumerate(folders, 1):
        qc = json.load(open(folder / "qc.json", encoding="utf-8"))
        ds = folder.parent.name
        stem = folder.name
        tif = DATA_ROOT / ds / f"{stem}.tif"
        if not tif.exists():
            print(f"  [{i}/{len(folders)}] !! missing raw {tif}"); continue
        raw = tifffile.imread(str(tif)).astype(np.float64)
        stack = np.maximum(raw - float(np.percentile(raw, 1.0)), 0.0)
        meta = meta_from_qc(qc)
        q = np.asarray(qc["q_dy_dx"], dtype=np.float64)
        show_legend = "100mw" in stem.lower()  # legend only on the 100 mW data
        R.save_pcvp_score_maps(stack, meta, q, folder, crop_px=None,
                               win_px=20, stride_3d=2, show_legend=show_legend)
        print(f"  [{i}/{len(folders)}] {ds}/{stem[-16:]}")

    # one shared colorbar for the whole batch (all maps share the [0,1] Turbo scale)
    _save_standalone_colorbar(str(OUT_ROOT / "_score_map_colorbar.png"))
    print(f"\nDONE in {(time.time()-t0)/60:.1f} min. "
          f"Shared colorbar -> {OUT_ROOT / '_score_map_colorbar.png'}")


if __name__ == "__main__":
    main()
