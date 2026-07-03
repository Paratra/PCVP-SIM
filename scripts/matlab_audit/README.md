# MATLAB End-to-End Audit

Three-step procedure to verify the Python baseline ports against the
original MATLAB / MATLAB-via-eval implementations shipped in
`third_party/PCASIM-code/` and `third_party/FlexSIM/`.

If Python ports are faithful, Python-vs-MATLAB output diff should be
below **1e-4 pixels** per direction (double-precision FFT drift).
Anything above **1e-2 pixels** is a real implementation difference.

## Step 1 — Python: generate stacks + Python reference

Run once from the project root:

```bash
python scripts/matlab_audit/prep_audit_stacks.py
```

Produces:

- `data/audit/stack_seed_0.mat` · `_1.mat` · `_2.mat` — deterministic
  noiseless 256×256 microtubules stacks (identical to what
  `scripts/audit_noiseless.py` uses). Each `.mat` contains:
  - `Iraw` : `(H, W, 9)` double, peak-normalised to 255
  - `q_true` : `(3, 2)` ground-truth `(qy, qx)` in pixels
  - `thetas` : `(3,)` orientation angles (rad)
  - `meta`  : struct with H, W, dx_nm, lambda_nm, NA, eta, contrast, …
- `runs/audit_python.json` — Python output for all 11 methods on the
  same stacks.

## Step 2 — MATLAB: run each reference implementation

Open MATLAB, then:

```matlab
cd('scripts/matlab_audit')     % or wherever you checked out the repo
run_matlab_audit
```

This script:

1. Adds `third_party/PCASIM-code/Simulation/Func/` and
   `third_party/FlexSIM/src/` to the MATLAB path.
2. Loads each `stack_seed_<N>.mat`.
3. For each of the five PCASIM methods
   (`para_estimation_{PCA, COR, POP, ACR, IRT}.m`) it rebuilds the
   `simulation.m` workspace in a fresh helper function
   (`run_pcasim_method_once`) so one method's side-effects don't leak
   into the next.
4. For FlexSIM it calls `EstimatePatterns` directly with the same
   parameters as `baselines/flexsim.py` (`eqPh=1`, `eqOrr=0`,
   `StackOrder='ap'`, `damp=0.3`, `ringMaskLim=[0.3 1.0]`, …).
5. Writes `runs/audit_matlab.json` containing per-seed, per-method
   `q_est = [qy, qx]` (converted to Python's pixel convention), plus
   raw MATLAB `px, py, phaOff, k0` fields.

**Dependencies (MATLAB toolboxes)**:
- Image Processing Toolbox (for `deconvlucy`, `otf2psf`, used by
  PCASIM preprocessing).
- FlexSIM depends on the [GlobalBioIm](https://biomedical-imaging-group.github.io/GlobalBioIm/)
  framework.  FlexSIM's `InstallFlexSIM.m` adds this to the path —
  you can either run that once in your MATLAB session before
  `run_matlab_audit`, or we can extend the audit script to do it
  automatically.  Without GlobalBioIm the FlexSIM part will error
  and the PCASIM diffs will still be reported.

## Step 3 — Python: diff

```bash
python scripts/matlab_audit/compare_matlab_python.py
```

Prints a summary table and exits with status 0 if every method agrees
to within `1e-2 pixels`, status 1 otherwise.  Tighter passing
threshold (`1e-4 pixels`) is reported in the output.

## What each comparison is really testing

| method | Python side | MATLAB side | Likely diff source |
|---|---|---|---|
| pca | `baselines/matlab_ports.py::estimate_pca` | `Simulation/Func/para_estimation_PCA.m` | edge-fade + Lucy deconv preprocessing chain, ROI centering, SVD-phasor slope fit |
| cor | `baselines/matlab_ports.py::estimate_cor` | `para_estimation_COR.m` | `fit_peak` (3×10×10 coarse-to-fine), OTF-edge normalisation, final `getPeak` phase extraction |
| pop | `baselines/matlab_ports.py::estimate_pop` | `para_estimation_POP.m` | integer peak via `max(max(|B+| · NotchFilter))` |
| acr | `baselines/matlab_ports.py::estimate_acr` | `para_estimation_ACR.m` | `NfourierShift(ACR, kx, ky)`, `-phase(sum(ACR_cor))`, `phaOff` cross-direction write-back |
| irt | `baselines/matlab_ports.py::estimate_irt` | `para_estimation_IRT.m` | 3-phase recombination coefficients, integer peak |
| flexsim | `baselines/flexsim.py::estimate_flexsim` | `src/EstimatePatterns/EstimatePatterns.m` | `CrossCorr` Jmap, `GridEvalJ` grid search, `IterRefinementWavevec` gradient descent |

Not in this audit (fairSIM is Java, not MATLAB; VP / VP-EV are our own
methods):
- `fairsim` — verify separately against the Java reference
- `vp`, `vp_ev`, `vp_ev_free` — these are our methods; the noiseless
  cross-validation in `scripts/audit_noiseless.py` already confirms
  they land in the same sub-pixel basin as everyone else.
