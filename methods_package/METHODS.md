# METHODS — per-method algorithmic detail

Each method returns a `(n_angles, 2)` array of `(qy, qx)` wave-vector pixel
offsets from DC for a 2D-SIM stack.

> **Active set in this standalone package:** `pca`, `cor`, `flexsim`,
> `fairsim` (sub-pixel `q` estimators) and `pop`, `acr`, `irt` (integer-pixel
> phase estimators — used for SIM phase accuracy benchmarks, not sub-pixel
> `q` comparison). The sections below for `vp` and `dcor` document their
> algorithms for reference but those keys are commented out of `_REGISTRY` /
> `AVAILABLE_BASELINES` in `baselines/api.py`; the same is true for the
> `pop+refine` / `acr+refine` / `irt+refine` subpixel variants. Calling
> `run_method` / `run_baseline` with a disabled key raises `ValueError`. The
> parent project additionally hosts **PCVP** (renamed `vp_ev_free` /
> EVP-SIM Phase A), which depends on `vpsim/vp_estimator_ev.py` and is not
> bundled in this standalone — see the parent README.

---

## `vp` — VP-SIM (variable projection) native  [DISABLED]

**File:** `vpsim/vp_estimator.py::estimate_q_vp`

**What it does.**
For each orientation, after 3-phase demodulation produces bands `B0, B+, B-`:

1. Coarse-peak: OTF-weighted cross-correlation between `B+` and shifted `B0`,
   argmax outside a DC/high-frequency exclusion ring.
2. Two-stage VP objective on the candidate shift `q = (qy, qx)`:
   - Solve the optimal complex sideband scalar `α(q)` in closed form
     (weighted least squares) — this is the "projection" step.
   - The remaining objective is a scalar function of `q` alone; evaluate
     on an integer grid (stage 1) and a local refined grid (stage 2).
3. Quadratic parabola fit around the argmin for sub-pixel refinement.

**Why it's called "variable projection":** the linear amplitude `α` is
eliminated in closed form so only the 2-D non-linear `q` is searched.

**Inputs:** demodulated bands + detection OTF.
**Outputs:** `(n_angles, 2)` pixel offsets + per-direction QC payload.

**This bundle ships only the native `vp` —** no A1 (multi-peak top-K refinement)
and no A2 (120°-joint constrained fit with leave-one-out robustness). Those
live in `vp_robust.py` in the parent project.

---

## `pca` — PCA-SIM

**Files:** `baselines/matlab_ports.py::estimate_pca`
**Paper:** Qian J., Cao Y., Bi Y., Wu H., Liu Y., Chen Q., Zuo C.,
"Structured illumination microscopy based on principal component analysis",
*eLight* 3, 4 (2023).

**Core insight.** After band separation and double-size `placeFreq`, the
phasor matrix `exp(i·angle(ifft2(B+_ROI)))` of the unit-modulus ROI is
ideally rank-one — its leading SVD vectors encode the 2-D wave-vector as
the slopes of two orthogonal phase ramps.

**Steps:**
1. Edge-fade (cosine) + 5-iter Richardson-Lucy deconvolution with OTF
   PSF (`simulation.m:58–59` preprocessing chain).
2. Band separation, notch-filter the `+1` band, integer-peak search.
3. Extract `(2·Filter_size+1)²` ROI around peak, mask-off a central disc
   (`Mask_size=3` default), `ifft2` back to space domain, unit-modulus
   phasor-ise.
4. Rank-1 SVD (`S` truncated to `S(1,1)`).
5. Fit phase slopes column-wise and row-wise via `unwrap`+`polyfit`
   skipping the first sample; the slopes give sub-pixel `dx, dy`.

---

## `cor` — Cross-correlation / FairSIM-style (PCASIM port)

**File:** `baselines/matlab_ports.py::estimate_cor`
**Paper:** Wicker, "Non-iterative determination of pattern phase in
structured illumination microscopy using auto-correlations in Fourier
space", *Opt. Express* 21, 24692 (2013).

**Steps:**
1. Separate 3 bands via phase-shift pseudo-inverse.
2. Coarse integer peak on `|B+ · NotchFilter|`.
3. `fitPeak`: 3 rounds of 10×10 sub-pixel search, shrink factor `/3`,
   normalised by `||B0||²`.
4. `getPeak`: at final `q`, compute `B+ · conj(B0_shifted_to_q)` phase
   for the SIM absolute phase offset.
5. After estimation, rebuild the OTF provider with
   `(a=1, attStrength=0.9, attFWHM=1.0)` for downstream reconstruction.

---

## `pop` — Peak-of-Product

**File:** `baselines/matlab_ports.py::estimate_pop`
**Paper:** Shroff, Fienup, Williams, "Phase-shift estimation in
sinusoidally illuminated images for lateral superresolution",
*JOSA A* 26 (2009).

**Steps:**
1. Separate 3 bands.
2. Integer peak on `|B+ · NotchFilter|` (same as COR, stop here for wave
   vector — no sub-pixel refinement).
3. Integer peak on `|B- · NotchFilter|`; at that pixel read
   `angle(I_0_fft)` for the SIM phase offset.

Output is strictly integer-pixel; `baselines/api.py::_baseline_pop_refine`
exposes an optional Nelder-Mead sub-pixel pass (`subpixel_refine.py`).

---

## `acr` — Auto-correlation

**File:** `baselines/matlab_ports.py::estimate_acr`
**Paper:** Wicker, *Opt. Express* 21 (2013).

**Steps:**
1. Separate 3 bands, find integer peak on `|B+ · NotchFilter|`.
2. `ACR_temp = applyOTF(I_0_fft)`; `ACR_temp2 = NfourierShift(ACR_temp, kx, ky)`.
3. `ACR_cor = ACR_temp · conj(ACR_temp2)`; the global phase of
   `sum(ACR_cor)` is the SIM absolute phase offset.
4. Write the estimated `phaOff` back into `param.phaOff` so the next
   orientation's band separation uses it as the seed phase (matches
   MATLAB `para_estimation_ACR.m:24`).

Pixel output is integer (no sub-pixel refinement).

---

## `irt` — Image-Recombination Transform

**File:** `baselines/matlab_ports.py::estimate_irt`
**Paper:** Zhou et al., "Image Recombination Transform Algorithm for
Superresolution Structured Illumination Microscopy", *J. Biomed. Opt.*
21:096003 (2016).

**Steps:**
1. Integer peak on `|B+ · NotchFilter|`.
2. Recombine the three raw phases with coefficients
   `[1, e^{-i2π/3}, e^{+i2π/3}]` → single complex image.
3. FFT of the recombined image → read `angle(·)` at the peak pixel as
   the SIM phase offset.

The shortest method in the bundle: ~30 lines of logic.

---

## `dcor` — Dichotomy-refined COR  [DISABLED]

**File:** `baselines/dcor_sim.py::estimate_dcor`
**Paper:** Qian et al., "Dichotomy-optimised COR for SIM parameter
estimation", *Opt. Lasers Eng.* (2024).

**Essentials:** COR coarse peak → two-phase refinement:

1. Integer-pixel walk (up to 10 steps) over the 3×3 neighbourhood, moving
   to the best neighbour each iteration.
2. Coordinate-descent **1D golden-section** bisection along ``qy`` then
   ``qx``, halving the bracket per outer iteration. (The earlier
   "shrink-only-when-stuck" implementation was replaced with this true
   golden-section bisection so the dichotomy claim is honoured;
   convergence is geometric in both the outer bracket and the inner
   golden-section search.)

Handles low-SNR conditions where a single parabolic fit drifts.

---

## `flexsim` — FlexSIM (faithful MATLAB port)

**File:** `baselines/flexsim.py`
**Paper:** Soubies et al., "Surpassing Light Inhomogeneities in
Structured-Illumination Microscopy with FlexSIM", *J. Microscopy* (2024).

**Pipeline** (matches `EstimatePatterns.m` in the official repo):

1. **RemoveWFandMask**: per-phase optimal widefield subtraction
   (`OptWght`), then ring mask in Fourier space (`MaskFT`).
2. **CrossCorr**: cross-correlate the filtered `G` against the shifted
   widefield, build a cost map `Jmap` over the 2-D search domain.
3. **ExtractLocMin**: take `Jmap`'s deepest in-domain local min per
   orientation as initial `k`.
4. *(optional)* **GridEvalJ** (`use_grid_init=True`): dense 51×25 grid
   of the un-filtered cost `J` as a robust re-initialiser.
5. **IterRefinementWavevec**: gradient descent with line-search on `J`
   for final sub-pixel convergence.
6. *(optional)* **eqOrr=True**: joint 3-orientation 60°-constrained
   initialisation using rotated Jmap summation + Hungarian assignment
   (`scipy.optimize.linear_sum_assignment`).

Full routine parity with MATLAB: `BuildA`, `BuildFilter`, `EvalJ`,
`OptWght`, `MaskFT`, `GenerateOTF` are all ported verbatim.

---

## `fairsim` — fairSIM (faithful Java port)

**File:** `baselines/fairsim_port.py`
**Paper:** Müller et al., "Open-source image reconstruction of
super-resolution structured illumination microscopy data in ImageJ",
*Nat. Commun.* 7:10980 (2016).

**Pipeline** (matches `SimAlgorithm.estimateParameters` in the fairSIM
Java source):

1. Gaussian DC attenuation vector
   `1 - 0.99·exp(-d²/(2·(0.15·cutoff/2.355)²))` applied to the
   coarse-correlation copies of bands 0 and 1.
2. Coarse peak via spatial-domain cross-correlation map
   `FFT⁻¹(band) × conj(FFT⁻¹(band0))`, `locatePeak` with DC exclusion.
3. `fitPeak`: 3 rounds of 10×10 sub-pixel search with shrink factor
   **`/5` (the defining fairSIM choice; PCASIM uses `/3`)**, normalised
   by `||band0||²`, `commonRegion` OTF-weighted.
4. `getPeak` at the final `q`: complex inner product gives the
   SIM phase + modulation magnitude.

Default parameters match the Java literals: `weightLimit=0.05`,
`search=2.5`, `commonRegion.dist=0.15`, `fitExclude=0.5`, `fitBand=1`.

---

## Choosing a method (rough guide)

Restricted to the active set in this standalone (`pca`, `cor`, `flexsim`,
`fairsim`, `pop`, `acr`, `irt`):

| Situation | Try |
|---|---|
| Sub-pixel `q` accuracy, high SNR (Iph ≥ 3000) | `pca`, `cor`, `flexsim`, `fairsim` — all four give similar accuracy |
| Sub-pixel `q` accuracy, low SNR (Iph ≤ 300) | `fairsim` and `flexsim` have the most aggressive sub-pixel refinement |
| Phase-accuracy benchmark | `pop`, `acr`, `irt` — these are integer-only on `q` but emit a SIM phase estimate per direction |
| Comparing against published FlexSIM figure | `flexsim` |
| Comparing against published fairSIM figure | `fairsim` |
| Lightest preprocessing chain (no edge-fade / no Lucy deconv) | `flexsim`, `fairsim` |
| MATLAB PCASIM-toolbox preprocessing chain (edge-fade + Lucy deconv) | `pca`, `cor`, `pop`, `acr`, `irt` |

**Important caveat about POP / ACR / IRT.** Their wave-vector `q` output is
quantised to the integer-pixel grid; the per-direction error has a
systematic floor of ~0.71 px (a `√2 · 0.5` ring set by the average
fractional part of the true `q`). Use them for phase accuracy comparison,
not for sub-pixel `q` benchmarking.

If you need the dichotomy-refined `dcor`, the `+refine` variants of
POP/ACR/IRT, or the parent project's PCVP, re-enable the corresponding
registry entry (uncomment in `baselines/api.py`) or pull the missing
module from the parent project. All methods share the same
`(stack, meta) → q_dy_dx` contract so swapping is one line.
