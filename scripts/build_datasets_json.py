"""Build data/datasets.json: a machine-readable index of every real demo
dataset now copied under data/.

Output schema
-------------
{
  "generated_at": <ISO date>,
  "datasets": [
    {
      "id": "flexsim/1_TIRF_Tubulin",
      "source": "flexsim" | "pcasim_real" | "pcasim_simulation",
      "path": "flexsim/1_TIRF_Tubulin/1_TIRF_Tubulin.tif",  # relative to data/
      "shape": [n_frames, H, W],
      "dtype": "uint16" | "uint8" | "float32" | ...,
      "n_bytes": <int>,
      "has_ground_truth": false | true,
      "imaging_params": {
         "NA": <float>,
         "lambda_em_nm": <float>,
         "pixel_size_nm": <float>,
         "n_orientations": <int>,
         "n_phases": <int>,
         "stack_order": "pa" | "ap" | ...  (FlexSIM only)
      },
      "reconstruction_params": { ... },    # all extracted params.* from .m
      "paper_reference": "<short>",
      "data_url": "<original URL>",
      "source_script": "third_party/.../*.m"
    },
    ...
  ]
}
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional

import numpy as np
from tifffile import TiffFile

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.abspath(os.path.join(_HERE, os.pardir))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

_DATA = os.path.join(_ROOT, "data")


# ---------------------------------------------------------------------------
# MATLAB .m parsing (shared lightweight regex, independent of
# benchmarks/flexsim_examples.py so we can grab every params.* assignment).
# ---------------------------------------------------------------------------
_RE_FLOAT = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
_RE_ASSIGN = re.compile(
    rf"\bparams\.(\w+)\s*=\s*(\[[^\]]*\]|'[^']*'|\"[^\"]*\"|{_RE_FLOAT})\s*;"
)


def _coerce(value: str) -> Any:
    v = value.strip()
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        parts = [p.strip() for p in re.split(r"[,\s]+", inner) if p.strip()]
        try:
            return [float(p) if "." in p or "e" in p.lower() else int(p) for p in parts]
        except ValueError:
            return parts
    if (v.startswith("'") and v.endswith("'")) or (v.startswith('"') and v.endswith('"')):
        return v[1:-1]
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def _parse_matlab_script(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    out: Dict[str, Any] = {}
    for m in _RE_ASSIGN.finditer(text):
        out[m.group(1)] = _coerce(m.group(2))
    return out


def _extract_data_url(path: str) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = re.search(r"websave\([^,]+,\s*'([^']+)'", text)
    if m:
        return m.group(1)
    m = re.search(r"websave\([^,]+,\s*\"([^\"]+)\"", text)
    if m:
        return m.group(1)
    return None


def _extract_paper_reference(path: str) -> str:
    """Pull the first non-empty comment-only line after the header block."""
    if not os.path.isfile(path):
        return ""
    lines: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if s.startswith("%"):
                s = s.lstrip("%").strip()
                if "copyright" in s.lower():
                    break
                if s and not s.startswith("---"):
                    lines.append(s)
            elif lines:
                break
    return " | ".join(lines[:6])


def _read_tif_shape(path: str):
    with TiffFile(path) as tf:
        s = tf.series[0]
        return list(map(int, s.shape)), str(s.dtype)


# ---------------------------------------------------------------------------
# FlexSIM ingestion
# ---------------------------------------------------------------------------

_FLEXSIM_EXAMPLES = os.path.join(_ROOT, "third_party", "FlexSIM", "Examples")


def _find_matlab_script_for_id(ds_id: str) -> Optional[str]:
    folder = os.path.join(_FLEXSIM_EXAMPLES, ds_id)
    if not os.path.isdir(folder):
        return None
    for name in sorted(os.listdir(folder)):
        if name.endswith(".m"):
            return os.path.join(folder, name)
    return None


def _flexsim_entries() -> List[Dict[str, Any]]:
    flex_root = os.path.join(_DATA, "flexsim")
    if not os.path.isdir(flex_root):
        return []
    entries: List[Dict[str, Any]] = []
    for ds_id in sorted(os.listdir(flex_root)):
        folder = os.path.join(flex_root, ds_id)
        tif = os.path.join(folder, f"{ds_id}.tif")
        if not os.path.isfile(tif):
            continue
        script = _find_matlab_script_for_id(ds_id)
        params = _parse_matlab_script(script) if script else {}
        shape, dtype = _read_tif_shape(tif)
        n_bytes = os.path.getsize(tif)
        paper = _extract_paper_reference(script) if script else ""
        url = _extract_data_url(script) if script else None
        imaging = {
            "NA":              params.get("Na"),
            "lambda_em_nm":    params.get("lamb"),
            "pixel_size_nm":   params.get("res"),
            "n_orientations":  params.get("nbOr"),
            "n_phases":        params.get("nbPh"),
            "stack_order":     params.get("StackOrder"),
        }
        # reconstruction_params = everything else from params.*
        skip = {"Na", "lamb", "res", "nbOr", "nbPh", "StackOrder",
                "DataPath", "pathToFlexSIM"}
        recon = {k: v for k, v in params.items() if k not in skip}
        entries.append({
            "id": f"flexsim/{ds_id}",
            "source": "flexsim",
            "path": f"flexsim/{ds_id}/{ds_id}.tif",
            "shape": shape,
            "dtype": dtype,
            "n_bytes": int(n_bytes),
            "has_ground_truth": False,
            "imaging_params": imaging,
            "reconstruction_params": recon,
            "paper_reference": paper,
            "data_url": url,
            "source_script": os.path.relpath(script, _ROOT).replace("\\", "/") if script else None,
        })
    return entries


# ---------------------------------------------------------------------------
# PCASIM ingestion  (Test/RawImage/*.tif and Simulation/RawImage/raw.tif)
# ---------------------------------------------------------------------------

# From third_party/PCASIM-code/Test/RawImage/para.txt  (pixel size = 6.5/mag um,
# then ×1000 for nm).  "origin_folder" is the upstream subfolder under
# Test/RawImage/ — the only instrument label the source actually provides.
_PCASIM_REAL = [
    ("deltavision_omx_2D-SIM.tif",  {"NA": 1.42, "lambda_em_nm": 525,
                                       "pixel_size_nm": 78.6, "magnification": None,
                                       "laser_wavelength_nm": 488,
                                       "origin_folder": "GE DeltaVision OMX"}),
    ("405_1.tif", {"NA": 1.40, "lambda_em_nm": 460, "pixel_size_nm": 65.0,
                    "magnification": 100, "laser_wavelength_nm": 405,
                    "origin_folder": "Ours"}),
    ("405_2.tif", {"NA": 1.40, "lambda_em_nm": 460, "pixel_size_nm": 65.0,
                    "magnification": 100, "laser_wavelength_nm": 405,
                    "origin_folder": "Ours"}),
    ("488_1.tif", {"NA": 1.40, "lambda_em_nm": 525, "pixel_size_nm": 65.0,
                    "magnification": 100, "laser_wavelength_nm": 488,
                    "origin_folder": "Ours"}),
    ("488_2.tif", {"NA": 1.40, "lambda_em_nm": 525, "pixel_size_nm": 65.0,
                    "magnification": 100, "laser_wavelength_nm": 488,
                    "origin_folder": "Ours"}),
    ("561_1.tif", {"NA": 1.40, "lambda_em_nm": 607, "pixel_size_nm": 65.0,
                    "magnification": 100, "laser_wavelength_nm": 561,
                    "origin_folder": "Ours"}),
    ("561_2.tif", {"NA": 1.40, "lambda_em_nm": 607, "pixel_size_nm": 65.0,
                    "magnification": 100, "laser_wavelength_nm": 561,
                    "origin_folder": "Ours"}),
    ("561_3.tif", {"NA": 1.42, "lambda_em_nm": 607, "pixel_size_nm": 108.3,
                    "magnification": 60, "laser_wavelength_nm": 561,
                    "origin_folder": "Ours"}),
]

# Paper citation for the PCASIM-code package. The source files (simulation.m,
# test.m, license.txt) only name the authors (Qian, Cao, Bi, Chen, Zuo @ NJUST)
# without a specific journal / DOI, so this citation is *our* attribution based
# on the corresponding publication; treat with appropriate skepticism.
_PCASIM_CITATION_UNVERIFIED = (
    "[attribution, not in source files] Likely accompanies: Qian J., Cao Y., "
    "Bi Y., Wu H., Liu Y., Chen Q., Zuo C., 'Structured illumination microscopy "
    "based on principal component analysis', eLight 3, 4 (2023).  "
    "PCASIM-code copyright (2022) Nanjing University of Science and Technology."
)

# Stack order for PCASIM stacks is not stated explicitly in a params.* line
# the way FlexSIM exposes it.  It is inferred from the indexing formula used
# throughout PCASIM-code: para_estimation_*.m access frames as
# ``IIrawFFT(:,:,(angle-1)*nrPhases+1 : angle*nrPhases)`` — i.e. angle is the
# outer loop, phase varies fastest.  This matches FlexSIM's ``"ap"`` in the
# sense of "outer=a, inner=p".  Marked explicitly in the JSON so readers don't
# have to reverse-engineer it.
_PCASIM_STACK_ORDER = "ap"
_PCASIM_STACK_ORDER_NOTE = (
    "inferred from para_estimation_*.m:  IIrawFFT(:,:,(angle-1)*nrPhases+1 : "
    "angle*nrPhases)  — angle outer, phase inner.  Not explicit in the source."
)


def _pcasim_real_entries() -> List[Dict[str, Any]]:
    folder = os.path.join(_DATA, "pcasim", "real")
    entries: List[Dict[str, Any]] = []
    for fname, params in _PCASIM_REAL:
        path = os.path.join(folder, fname)
        if not os.path.isfile(path):
            continue
        shape, dtype = _read_tif_shape(path)
        # Imaging params are all directly in para.txt; stack_order is inferred.
        imaging = {
            "NA":              params["NA"],
            "lambda_em_nm":    params["lambda_em_nm"],
            "pixel_size_nm":   params["pixel_size_nm"],
            "n_orientations":  3,
            "n_phases":        3,
            "stack_order":     _PCASIM_STACK_ORDER,
            "stack_order_note": _PCASIM_STACK_ORDER_NOTE,
        }
        # reconstruction_params only contains values that are actually in the
        # PCASIM source (test.m + para.txt). Python-side defaults (edge_fade_px,
        # etc.) are intentionally *not* claimed here.
        recon = {
            "magnification":        params.get("magnification"),   # para.txt
            "laser_wavelength_nm":  params.get("laser_wavelength_nm"),  # para.txt
            "origin_folder":        params.get("origin_folder"),   # folder layout
            "filter_size":          11,   # Test/test.m:32 (PCA only)
            "mask_size":            3,    # Test/test.m:33 (PCA only)
            "deconv_iters":         1,    # Test/test.m:26 RLdeconv(...,1)
        }
        entries.append({
            "id": f"pcasim_real/{os.path.splitext(fname)[0]}",
            "source": "pcasim_real",
            "path": f"pcasim/real/{fname}",
            "shape": shape,
            "dtype": dtype,
            "n_bytes": int(os.path.getsize(path)),
            "has_ground_truth": False,
            "imaging_params": imaging,
            "reconstruction_params": recon,
            "paper_reference": _PCASIM_CITATION_UNVERIFIED,
            "data_url": None,
            "source_script": "third_party/PCASIM-code/Test/test.m",
            "source_params_file": "third_party/PCASIM-code/Test/RawImage/para.txt",
        })
    return entries


def _pcasim_simulation_entries() -> List[Dict[str, Any]]:
    path = os.path.join(_DATA, "pcasim", "simulation", "raw.tif")
    if not os.path.isfile(path):
        return []
    shape, dtype = _read_tif_shape(path)
    return [{
        "id": "pcasim_simulation/raw",
        "source": "pcasim_simulation",
        "path": "pcasim/simulation/raw.tif",
        "shape": shape,
        "dtype": dtype,
        "n_bytes": int(os.path.getsize(path)),
        "has_ground_truth": True,
        "ground_truth_notes": (
            "simulation.m reads only the FIRST 9 frames of this stack "
            "(loop `for j = 1:N` with N=9, simulation.m:33), then adds "
            "`wgn(1024, 1024, error_num-1)` noise in a sweep of 50 levels. "
            "The remaining 18 frames in the shipped raw.tif file were "
            "produced by the upstream authors -- their purpose is NOT "
            "stated in simulation.m or any comment; do NOT assume they "
            "are noise realisations of the first 9. "
            "Wave-vector / phase ground truth is not persisted in raw.tif "
            "itself; it lives in whatever phantom-generation code produced "
            "the file (not shipped). For machine-usable ground truth, "
            "regenerate comparable data with vpsim.simulate_stack (exposes "
            "q_true via meta)."
        ),
        "imaging_params": {
            "NA":              0.6,     # simulation.m:22
            "lambda_em_nm":    607,     # simulation.m:26 lambda = 0.607 um
            "pixel_size_nm":   162.5,   # simulation.m:23-24: 6.5/40 um
            "n_orientations":  3,       # simulation.m:55 param.nrDirs=3
            "n_phases":        3,       # simulation.m:56 param.nrPhases=3
            "stack_order":     _PCASIM_STACK_ORDER,
            "stack_order_note": _PCASIM_STACK_ORDER_NOTE,
        },
        "reconstruction_params": {
            "magnification":        40,     # simulation.m:23
            "laser_wavelength_nm":  561,    # simulation.m:25
            # filter_size/mask_size are NOT set in simulation.m itself; they
            # are PCA-only parameters shared with Test/test.m, where the
            # defaults are 11/3. Inherited here as the author-intended values.
            "filter_size_note":     "inherited from Test/test.m:32 (not in simulation.m)",
            "filter_size":          11,
            "mask_size_note":       "inherited from Test/test.m:33 (not in simulation.m)",
            "mask_size":            3,
            "deconv_iters":         5,      # simulation.m:59 deconvlucy(...,5)
            "noise_sweep_levels":   50,     # simulation.m:15 size_num=50
        },
        "paper_reference": _PCASIM_CITATION_UNVERIFIED,
        "data_url": None,
        "source_script": "third_party/PCASIM-code/Simulation/simulation.m",
    }]


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    all_entries: List[Dict[str, Any]] = []
    all_entries.extend(_flexsim_entries())
    all_entries.extend(_pcasim_real_entries())
    all_entries.extend(_pcasim_simulation_entries())

    index = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
        "n_datasets": len(all_entries),
        "n_by_source": {
            "flexsim":           sum(1 for e in all_entries if e["source"] == "flexsim"),
            "pcasim_real":       sum(1 for e in all_entries if e["source"] == "pcasim_real"),
            "pcasim_simulation": sum(1 for e in all_entries if e["source"] == "pcasim_simulation"),
        },
        "datasets": all_entries,
    }

    out_path = os.path.join(_DATA, "datasets.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print(f"wrote {out_path}  ({len(all_entries)} datasets)")
    return index


if __name__ == "__main__":
    main()
