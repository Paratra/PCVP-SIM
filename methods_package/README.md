# SIM Parameter Estimation Methods — Standalone Package

A self-contained Python package extracted from the parent VP-SIM research
project. Originally shipped with nine estimator keys (`vp`, `pca`, `cor`,
`pop`, `acr`, `irt`, `dcor`, `flexsim`, `fairsim`); per the parent project's
2026-05 active-method decision, **seven** are exposed at the dispatcher
level (four sub-pixel `q` estimators + three integer-pixel phase
estimators). The remaining estimator source code is preserved verbatim —
only the registry entries are commented out.

**This package contains code only.** There is no experimental data, no
benchmarks, no figures. Unzip, put this folder on your `PYTHONPATH`, and
call `run_method(name, stack, meta)`.

## Active methods

**Sub-pixel wave-vector estimators (4)** — use these for `q` accuracy benchmarks:

| Method key | Implementation | Paper |
|---|---|---|
| `pca` | `baselines/matlab_ports.py::estimate_pca` | Qian et al., eLight 3:4 (2023) |
| `cor` | `baselines/matlab_ports.py::estimate_cor` | Wicker, Opt. Express 21 (2013) |
| `flexsim` | `baselines/flexsim.py::estimate_flexsim` | Soubies et al., J. Microscopy (2024) |
| `fairsim` | `baselines/fairsim_port.py::estimate_fairsim` | Müller et al., Nat. Commun. 7:10980 (2016) |

**Integer-pixel / phase estimators (3)** — used for SIM-phase accuracy
comparisons; their `q` output is integer-pixel only:

| Method key | Implementation | Paper |
|---|---|---|
| `pop` | `baselines/matlab_ports.py::estimate_pop` | Shroff et al., Opt. Lett. 34 (2009) |
| `acr` | `baselines/matlab_ports.py::estimate_acr` | Wicker, Opt. Express 21 (2013) |
| `irt` | `baselines/matlab_ports.py::estimate_irt` | Zhou et al., Opt. Express 24 (2016) |

## Disabled in this standalone (kept as code only)

| Method key | Why it is here but disabled |
|---|---|
| `vp` | Native VP-SIM (variable-projection) estimator. Implementation files (`vpsim/vp_estimator.py`, `vpsim/recon.py`, `vpsim/fft_utils.py`) are still shipped; only the dispatcher branch in `methods.py::run_method` is commented out. |
| `pop+refine`, `acr+refine`, `irt+refine` | Nelder-Mead subpixel pass on top of POP/ACR/IRT integer peaks (`baselines/subpixel_refine.py`). Disabled because the active POP/ACR/IRT entries are intended for phase comparison, not subpixel-`q` benchmarking. |
| `dcor` | Golden-section bisection refinement on the COR coarse peak (`baselines/dcor_sim.py`). Disabled at the registry level. |

The parent project additionally hosts **PCVP** (the renamed EVP-SIM Phase-A
variant), VP-Robust, and the rest of the EVP-SIM family — these depend on
`vpsim/vp_estimator_ev.py` and `vpsim/vp_robust.py`, which were not bundled
into this standalone package. If you need PCVP here, copy
`vpsim/vp_estimator_ev.py` from the parent tree and add the corresponding
`_baseline_vp_ev_free` entry to `baselines/api.py`.

See `METHODS.md` for algorithmic detail per method.

## Layout

```
methods_package/
├── README.md          ← this file
├── METHODS.md         ← per-method algorithm + paper + file map
├── methods.py         ← unified entry: run_method("vp" | "pca" | ... , stack, meta)
├── vpsim/             ← VP-SIM core estimator + supporting utilities
│   ├── __init__.py
│   ├── vp_estimator.py
│   ├── recon.py
│   ├── fft_utils.py
│   ├── forward.py
│   ├── phantoms.py
│   ├── phase_mod.py
│   ├── metrics.py
│   ├── types_cfg.py
│   └── io_utils.py
└── baselines/         ← Baseline implementations + unified API
    ├── __init__.py    ←   7 active keys + 4 disabled-but-implemented (commented out)
    ├── api.py
    ├── matlab_ports.py   (pca, cor, pop, acr, irt — all active)
    ├── dcor_sim.py        (disabled)
    ├── flexsim.py         (active)
    ├── fairsim_port.py    (active)
    └── subpixel_refine.py (helper for the disabled pop+refine / acr+refine / irt+refine)
```

## Dependencies

- Python ≥ 3.9
- `numpy ≥ 1.22`
- `scipy ≥ 1.8`  (used only by `flexsim.py` for `imrotate`/`linear_sum_assignment`)
- `tifffile ≥ 2023.0`  (only if you load data from `.tif`)

No GPU, no MATLAB, no Java.

## Quick start

```python
import numpy as np
from methods import run_method

# (N=9, H, W) raw SIM stack for 3 orientations × 3 phases
stack = ...   # shape (9, H, W), any float-castable dtype

meta = {
    "H": stack.shape[1], "W": stack.shape[2],
    "dx":         65e-9,    # pixel size in metres (e.g. 65 nm)
    "NA_det":     1.49,     # detection NA
    "lambda_em":  525e-9,   # emission wavelength in metres
    "n_angles":   3,
    "n_phases":   3,
}

q_pca = run_method("pca", stack, meta)       # (3, 2)  dy/dx in pixels from DC
q_flexsim = run_method("flexsim", stack, meta)
q_fairsim = run_method("fairsim", stack, meta)

# POP / ACR / IRT return INTEGER-pixel q peaks; use them for SIM phase
# accuracy comparison, not for sub-pixel q benchmarking.
q_pop = run_method("pop", stack, meta)       # integer-pixel q

# run_method("vp", ...) raises ValueError until the dispatcher branch in
# methods.py is uncommented (see "Disabled in this standalone" above).
```

Run every method at once:

```python
from methods import run_all_methods, AVAILABLE_METHODS
results = run_all_methods(stack, meta)
for name in AVAILABLE_METHODS:
    print(name, results[name])
```

## Output convention

Each call returns a `(n_angles, 2)` float64 array `q_dy_dx`, with

- `q[i, 0] = qy` — vertical pixel offset from DC (rows)
- `q[i, 1] = qx` — horizontal pixel offset from DC (columns)

in the centred-FFT convention (DC at `(H/2, W/2)`).

## Input convention

`stack` can be any dtype; it is cast to `float64` internally. The
frame order is angle-major (outer = orientation, inner = phase): frame
`i*n_phases + j` = orientation `i`, phase `j`. See `methods.py::_run_vp_native`
if you need to change this for a specific baseline.

`meta` must provide `H, W, dx, NA_det, lambda_em` (SI units: metres).
Optional: `n_angles, n_phases, thetas_rad, zernike_coeffs`.

## Provenance

- VP-SIM (`vp` key, currently disabled): parent research project code.
- PCA-SIM, COR, POP, ACR, IRT (all active): re-implemented from Qian et
  al.'s PCASIM-code MATLAB package (with preprocessing chain: edge-fade +
  Lucy deconv + centred-FFT).
- FlexSIM (active): line-by-line port of the official MATLAB code
  (`EstimatePatterns.m` and its `src/EstimatePatterns/*.m` dependencies),
  including the `GridEvalJ` grid-initialiser and the `eqOrr=True` 60°
  joint branch.
- fairSIM (active): line-by-line port of the official Java code
  (`Correlation.java`, `SimAlgorithm.java`, `OtfProvider.java`), with
  Gaussian attenuation vector and the `search /= 5` sub-pixel shrink.
- dCOR (disabled): coordinate-descent 1D golden-section bisection refinement
  on top of the COR coarse peak.

Fidelity to the respective published references was audited per-method;
see the parent project's `docs/fidelity/` directory.
