# VP-SIM

**Variable-Projection Parameter Estimation for 2D Structured Illumination Microscopy.**

VP-SIM is a family of parameter-estimation methods for 2D-SIM microscopy that
jointly fit the illumination wave-vector and modulation (phase + contrast) via
a variable-projection formulation. This repository contains

- the VP-SIM estimator family (`vpsim/`), including the active hero method
  **PCVP** (registry key `pcvp`; see "Active methods" below),
- Python ports of seven classical SIM baselines — PCA-SIM, COR / FairSIM-style,
  POP, ACR, IRT, FlexSIM, fairSIM (`baselines/`),
- additional baselines kept implemented but **disabled** at the registry level
  (POP/ACR/IRT +refine subpixel variants, dCOR-SIM, VP-Robust family, the rest
  of the EVP-SIM family); see `baselines/api.py` for the `DISABLED` markers
  and instructions to re-enable any of them,
- a Monte-Carlo benchmarking framework (`benchmarks/`, `scripts/`),
- the Cramér–Rao bound reference (`theory/`),
- publication-quality figure generation (`viz/`, `scripts/make_figures.py`),
- the manuscript source (`docs/manuscript/`).

## Active methods

Eight method keys are currently exposed by the dispatcher
(`AVAILABLE_BASELINES` in `baselines/api.py`):

**Sub-pixel wave-vector estimators** — use these for `q` accuracy benchmarks:

| Key | Display name | Implementation |
|---|---|---|
| `pcvp` | PCVP (ours) | `_baseline_vp_ev_free` in `baselines/api.py` (formerly known as `vp_ev_free` / "EVP-SIM Phase A"; same underlying code, renamed at the public API only) |
| `pca` | PCA-SIM | `baselines/matlab_ports.py::estimate_pca` |
| `cor` | COR | `baselines/matlab_ports.py::estimate_cor` |
| `flexsim` | FlexSIM | `baselines/flexsim.py::estimate_flexsim` |
| `fairsim` | fairSIM | `baselines/fairsim_port.py::estimate_fairsim` |

**Integer-pixel / phase estimators** — use these for SIM-phase accuracy
comparisons; their `q` output is integer-pixel and is *not* meaningful for
sub-pixel benchmarks:

| Key | Display name | Implementation |
|---|---|---|
| `pop` | POP | `baselines/matlab_ports.py::estimate_pop` |
| `acr` | ACR | `baselines/matlab_ports.py::estimate_acr` |
| `irt` | IRT | `baselines/matlab_ports.py::estimate_irt` |

Calling `run_baseline(...)` with any other key (e.g. `dcor`, `pop+refine`,
`vp_ev`, `vp_ev_free`, `vp_robust`) raises `ValueError`. The implementation
code is preserved verbatim and can be re-enabled by uncommenting the
matching tuple entry in `AVAILABLE_BASELINES` and the registry line in
`_REGISTRY`.

> **Historical note.** Documents under `docs/manuscript/`, `docs/methods/`,
> `docs/vp_sim_modification_plan.md`, `PHASE2_SUMMARY.md`, and
> `VP_ROBUST_SUMMARY.md` reflect earlier project scopes (e.g. "seven public
> baselines", "eight-way ablation", the EVP-SIM Phase-A through Phase-E
> upgrade plan, the VP-Robust A1+A2 augmentations). They are kept for
> historical reference and do not match the current active-method set above.

## Installation

Requires Python ≥ 3.9.

```bash
pip install -e .
# or, to include test dependencies:
pip install -e ".[dev]"
```

## Quick start

```python
from vpsim import SimParams, simulate_stack, estimate_q_vp
from vpsim.recon import demodulate_3dirs_3phases
from vpsim.fft_utils import build_pupil, otf_from_pupil

params = SimParams(H=256, W=256, dx=135e-9,
                   lambda_ex=525e-9, lambda_em=525e-9,
                   NA_illum=0.8, NA_det=0.8,
                   Iph=1000.0, contrast=0.9,
                   phantom="microtubules", add_poisson=True)
stack, meta, *_ = simulate_stack(params)

P, *_ = build_pupil(meta["H"], meta["W"], meta["dx"],
                    meta["NA_det"], meta["lambda_em"], {})
OTF, _ = otf_from_pupil(P)
stack3 = stack.reshape(3, 3, meta["H"], meta["W"])
bands, _ = demodulate_3dirs_3phases(stack3, assume_in_spatial=True)

q_hat, qc = estimate_q_vp(bands, OTF)
```

## Reproducing the manuscript

```bash
# Full Monte-Carlo sweep (Iph × contrast × seeds × methods + CRB)
python scripts/run_full_sweep.py

# Ablation study
python scripts/run_ablation.py

# Regenerate figures into figures/
python scripts/make_figures.py
```

Large sweeps can be chunked via `scripts/run_sweep_chunk.py` and merged with
`scripts/merge_chunks.py`.

## Repository layout

```
vpsim/          Core algorithm (forward model, VP estimator, reconstruction, I/O)
baselines/      Baseline methods
                  active sub-pixel: PCA, COR, FlexSIM, fairSIM, PCVP
                  active phase-estimators: POP, ACR, IRT (integer-pixel q only)
                  disabled-but-implemented: dCOR, POP/ACR/IRT +refine variants,
                                             VP-Robust family, rest of EVP-SIM family
benchmarks/     Sweep runner, ablation, FlexSIM example loader, shared configs
theory/         Cramér–Rao bound
viz/            Publication-quality plotting primitives
scripts/        Executable entry points
tests/          Sanity tests (pytest)
docs/           Manuscript LaTeX sources (reflect earlier project scopes; see note above)
third_party/    Upstream MATLAB references (see third_party/README.md)
runs/           Experimental results (large, most content gitignored)
figures/        Generated figures (gitignored)
```

## Third-party code

The MATLAB reference implementations of FlexSIM and PCA-SIM are not bundled.
See `third_party/README.md` for upstream links. Only `baselines/*.py` — clean
Python re-implementations — are shipped here.

## License

MIT. See `LICENSE` (to be added).

## Baseline comparisons and third-party code (not included)

The wave-vector estimation baselines used for the paper comparisons
(COR, PCA-SIM, FlexSIM, fairSIM) and the HiFi-SIM reconstruction
(`vpsim/hifi_reconstruction.py`) are ports/derivatives of third-party code
under their own licenses and are **not redistributed** in this MIT repository.
Comparison and figure scripts that `import baselines` therefore require the
original implementations:

- FlexSIM — https://github.com/esoubies/FlexSIM (GPLv3)
- fairSIM — https://github.com/fairSIM/fairSIM (GPLv2)
- PCA-SIM / HiFi-SIM — Wen et al., *Light Sci. Appl.* **10**, 70 (2021)

The PCVP method itself (`vpsim/`, excluding the port above) is original work
released under the MIT License.
