# Concrete Modification Plan for Robust VP-SIM Parameter Estimation

**Goal.** Upgrade the current plain VP-SIM implementation into a robust, low-SNR-capable estimator that can compete with fairSIM and FlexSIM while preserving the mathematical identity of VP-SIM.

This document is intentionally implementation-oriented. It assumes the current package structure:

```text
methods_package/
  methods.py
  vpsim/
    vp_estimator.py
    recon.py
    phase_mod.py
    fft_utils.py
  baselines/
    ...
```

The current VP entry point is `methods.py::_run_vp_native()`, which demodulates the stack, builds an OTF, and calls `vpsim.estimate_q_vp()`. The core implementation is in `vpsim/vp_estimator.py`.

---

## 0. Summary of the observed failure

The recent Gaussian-noise sweep used:

```text
H = W = 512
dx = 135 nm
NA_det = NA_illum = 0.8
lambda_ex = lambda_em = 525 nm
eta = 0.85
phantom = microtubules
Iph = 5000
contrast = 0.9
noise model = Gaussian WGN, sigma = 10^(dBW/20), after peak normalization to 255
n_records = 1170
```

The incoherent OTF cutoff radius in Fourier pixels is approximately

\[
R_c =
\frac{2NA}{\lambda} dx N
=
\frac{2\cdot0.8}{525\text{ nm}}(135\text{ nm})512
\approx 210.65\ \text{px}.
\]

The illumination frequency is

\[
q_\mathrm{exp}=\eta R_c\approx0.85\cdot210.65\approx179.05\ \text{px}.
\]

This is close to the OTF boundary. Therefore, the baseband-sideband overlap is narrow and mostly high-frequency, which makes VP more sensitive to OTF-edge noise amplification and false peaks.

Representative aggregate results from the sweep:

| dBW | VP median | fairSIM median | FlexSIM median | VP outlier rate > 1 px |
|---:|---:|---:|---:|---:|
| 16 | 0.0049 | 0.0123 | 0.0044 | 0.0 |
| 24 | 0.0223 | 0.0156 | 0.0105 | 0.0 |
| 30 | 0.0730 | 0.0335 | 0.0252 | 0.0 |
| 32 | 0.1223 | 0.0445 | 0.0361 | 0.0 |
| 34 | 71.3482 | 0.0901 | 0.0602 | 0.6 |
| 36 | 244.5609 | 13.7303 | 64.2076 | 1.0 |

The important interpretation is:

1. At low noise, VP is already strong.
2. At intermediate noise, VP has larger variance than fairSIM and FlexSIM.
3. Around 34 dBW, VP undergoes threshold failure: the selected peak moves to a wrong basin.
4. At 36 dBW and beyond, most methods fail; the meaningful comparison window is mainly 24–34 dBW.

The current plain VP fails because it searches too broad a hypothesis space with insufficient physical/evidence regularization.

---

## 1. Current implementation issues to fix first

### 1.1 Dangerous global fallback threshold

Current code in `vpsim/vp_estimator.py::_select_best_integer_q_v3()`:

```python
if fallback_global and (not cand_scores or best_score < 0.10):
    used_global = True
    ...
```

This is dangerous. The absolute threshold `best_score < 0.10` conflates low SNR with wrong initialization.

At higher noise, even the correct peak can have a low VP coherence score. Triggering global search in that condition greatly increases the probability of selecting a random extreme-value noise peak.

**Modification.**

Replace:

```python
if fallback_global and (not cand_scores or best_score < 0.10):
```

with:

```python
if fallback_global and (not cand_scores):
```

or, better, add a relative-significance criterion:

```python
if fallback_global and (not cand_scores):
    run_global = True
elif fallback_global and allow_global_by_zscore:
    run_global = (z_global_best - z_local_best) > delta_z_global
else:
    run_global = False
```

Do not use an absolute score cutoff such as `0.10`.

---

### 1.2 Global search must be physically constrained

Current global search allows shifts up to:

\[
0.49\min(H,W)
\]

which is about 251 px for 512×512 data. In the current experiment, the expected q is only about 179 px. This allows too many irrelevant random peaks.

**Modification.**

Add an optional annular prior / legal mask:

\[
q_\mathrm{min} \le \|\mathbf q\| \le q_\mathrm{max}.
\]

For the current benchmark:

```python
q_expected = 179.05
q_band = 15.0  # start with 15 px, then test 10 and 20
q_min = q_expected - q_band
q_max = q_expected + q_band
```

Generic formula if metadata is available:

\[
q_\mathrm{expected}
=
\eta
\frac{2NA_\mathrm{illum}}{\lambda_\mathrm{ex}}dxN.
\]

If `eta` is unknown, use a wider band derived from the initial spectral peak:

```python
q_expected = np.hypot(q0_dy, q0_dx)
q_band = max(12.0, 0.12 * q_expected)
```

Add this to the global-valid mask:

```python
q_radius = np.sqrt(dy * dy + dx * dx)
valid &= (q_radius >= q_min) & (q_radius <= q_max)
```

Make this prior **soft** in the final score, not necessarily hard in all cases:

\[
L_\mathrm{annulus}(\mathbf q)
=
-\frac{(\|\mathbf q\|-q_\mathrm{expected})^2}{2\sigma_q^2}.
\]

Use the hard mask for global candidate generation and the soft penalty for ranking.

Recommended defaults:

```python
annular_prior=True
q_expected=None  # auto from metadata or initial q0
q_band_px=15.0
sigma_q_prior=10.0
```

---

### 1.3 Current PSR is not reliable enough

Current `_peak_to_sidelobe_ratio()` computes sidelobe statistics on almost the entire score map, excluding only a small radius around the chosen peak. This allows invalid regions, DC, low-overlap regions, or unrelated peaks to corrupt the PSR.

**Replace it with legal-region local-maxima statistics.**

Define:

\[
\Omega_\mathrm{legal}
=
\{
\mathbf q:
n_+(\mathbf q)\ge n_\mathrm{min},
n_-(\mathbf q)\ge n_\mathrm{min},
q_\mathrm{min}\le \|\mathbf q\|\le q_\mathrm{max}
\}.
\]

Compute robust z-score:

\[
Z(\mathbf q)
=
\frac{
S(\mathbf q)-\mathrm{median}_{\Omega_\mathrm{legal}} S
}{
1.4826\,\mathrm{MAD}_{\Omega_\mathrm{legal}}(S)+\epsilon
}.
\]

Compute top-1/top-2 local-maxima gap:

\[
\Delta Z = Z(q_1)-Z(q_2).
\]

Add helper:

```python
def robust_zscore_map(score, legal_mask, eps=1e-12):
    vals = score[legal_mask & np.isfinite(score)]
    med = np.median(vals)
    mad = 1.4826 * np.median(np.abs(vals - med)) + eps
    return (score - med) / mad, med, mad
```

Add local maxima extraction:

```python
def topk_local_maxima(score_z, legal_mask, k=20, exclusion_radius=5):
    # Greedy non-maximum suppression.
    # Return list of (dy, dx, zscore).
```

QC fields to report:

```python
z_peak
z_gap_top1_top2
n_local_maxima
posterior_entropy
used_global
q_radius
q_prior_penalty
```

---

### 1.4 Stage-2 high-frequency weighting is too aggressive at low SNR

Current weight:

\[
w(\mathbf k)
=
r(\mathbf k)^{\beta_\mathrm{high}}
\left(
\frac{|H(\mathbf k)|^2}{|H(\mathbf k)|^2+\lambda}
\right)^p.
\]

Default `beta_high=1.0` strongly emphasizes high frequencies. In the current WGN benchmark, the OTF edge is heavily contaminated by white noise; high-frequency emphasis can amplify noise and increase false peaks.

**Modification.**

Make `beta_high` adaptive:

\[
\beta_\mathrm{eff}
=
\beta_\mathrm{max}
\sigma\left(
\frac{\widehat{\mathrm{SNR}}-\mathrm{SNR}_0}{T}
\right),
\]

where \(\sigma(x)=1/(1+\exp(-x))\).

Simpler default for now:

```python
if estimated_noise_level_high:
    beta_high_eff = 0.0 or 0.25
else:
    beta_high_eff = 1.0
```

For the current benchmark, first test:

```python
beta_high in {0.0, 0.25, 0.5, 1.0}
```

Expected behavior:

- `beta_high=0.0` or `0.25` should improve 28–34 dBW robustness.
- `beta_high=1.0` may remain best only at low noise.

---

### 1.5 Wiener regularization is too small for WGN

Current code:

```python
lam_reg = wiener_rel * max(abs(H)**2)
```

Default:

```python
wiener_rel = 1e-3
```

This can still amplify OTF-edge noise. For peak-normalized additive white Gaussian noise, the regularization should increase with noise variance.

**Modification.**

Add adaptive Wiener regularization:

\[
\lambda_\mathrm{rel}
=
\lambda_0
+
c_\lambda
\frac{\hat\sigma_n^2}{\hat\sigma_s^2+\epsilon}.
\]

Short-term test:

```python
wiener_rel in {1e-3, 1e-2, 1e-1}
```

Recommended low-SNR default:

```python
wiener_rel = 1e-2
```

For extreme low SNR:

```python
wiener_rel = 1e-1
```

---

### 1.6 Subpixel quadratic refinement must check the Hessian

The current `_subpixel_refine_quadratic_v3()` fits a local quadratic and moves to the stationary point. At low SNR, the fitted surface can be flat, saddle-shaped, or convex.

For a maximization problem, the local Hessian must satisfy:

\[
H\prec 0.
\]

**Modification.**

After fitting the quadratic:

```python
eigvals = np.linalg.eigvalsh(Hmat)
if np.all(eigvals < -hessian_tol):
    accept_newton_step()
else:
    fallback_to_best_sampled_point()
```

Recommended:

```python
hessian_tol = 1e-8
max_subpixel_step = 0.75 * current_step_size
```

Also reject steps that leave the trust region:

```python
if np.linalg.norm(step) > max_subpixel_step:
    step *= max_subpixel_step / (np.linalg.norm(step) + 1e-12)
```

---

### 1.7 Use actual phase steps when available

Current `methods.py::_run_vp_native()` calls:

```python
bands, _ = demodulate_3dirs_3phases(stack_f64, assume_in_spatial=True)
```

This assumes ideal phase steps. If metadata contains real phase steps, use them.

**Modification.**

In `methods.py`:

```python
phases = meta.get("phases_rad", None)
if phases is not None:
    bands, _ = demodulate_3dirs_3phases(
        stack_f64,
        phases_per_dir=np.asarray(phases),
        assume_in_spatial=True,
    )
else:
    bands, _ = demodulate_3dirs_3phases(
        stack_f64,
        assume_in_spatial=True,
    )
```

If the current `demodulate_3dirs_3phases()` signature does not support `phases_per_dir`, add it in `vpsim/recon.py`.

---

## 2. Minimal patch: fastest path to better results

Implement this first before adding the full Bayesian evidence model.

### Minimal patch checklist

1. Remove absolute fallback threshold:
   - Delete `best_score < 0.10` global fallback.
2. Add legal annular q mask:
   - Use `q_expected` and `q_band_px`.
3. Replace PSR:
   - Use robust z-score and top1-top2 local-maxima gap on legal region.
4. Add Hessian negative-definite check.
5. Sweep `beta_high`:
   - Test `0.0`, `0.25`, `0.5`, `1.0`.
6. Sweep `wiener_rel`:
   - Test `1e-3`, `1e-2`, `1e-1`.
7. Increase overlap requirement:
   - Try `min_overlap_frac = 0.20` instead of `0.10`.

### Recommended minimal default for current benchmark

```python
vp_kwargs = dict(
    two_stage=True,
    beta_high=0.25,
    wiener_rel=1e-2,
    min_overlap_frac=0.20,
    smooth_iters=1,
    fallback_global=False,  # or only if no local candidate
    annular_prior=True,
    q_expected_px=179.05,
    q_band_px=15.0,
    subpixel_refine=True,
    require_negative_hessian=True,
)
```

This is not yet the final publishable method, but it should reduce the catastrophic 34 dBW failures.

---

## 3. Full robust VP-SIM proposal

I recommend naming the full improved method:

```text
APC-EVP-SIM
Adaptive Physically-Constrained Evidence Variable Projection SIM
```

The full method consists of:

1. OTF-aware noise-regularized equalization.
2. Physically constrained double-sideband VP.
3. Bayesian evidence over linear nuisance parameters.
4. Adaptive scale-space weighting instead of discrete stage acceptance.
5. Top-K candidate generation and posterior ranking.
6. Optional soft annular or microscope-geometry prior.
7. Confidence reporting and failure detection.

---

## 4. Mathematical model for physically constrained VP

For one illumination direction, after demodulation and OTF equalization, define:

\[
U(\mathbf k)
\]

as the zero-order spectrum, and

\[
V_+(\mathbf k),\quad V_-(\mathbf k)
\]

as the two first-order sidebands.

For candidate shift \(\mathbf q\), define shifted sidebands:

\[
Y_+(\mathbf q)=T_{+\mathbf q}V_+,
\]

\[
Y_-(\mathbf q)=T_{-\mathbf q}V_-.
\]

The current free VP model is:

\[
Y_+(\mathbf q)\approx \alpha_+U,
\]

\[
Y_-(\mathbf q)\approx \alpha_-U.
\]

Standard sinusoidal SIM implies:

\[
\alpha_-\approx \alpha_+^*.
\]

Instead of hard-coding this, decompose:

\[
\alpha_+=a+b,
\]

\[
\alpha_-^*=a-b.
\]

Equivalently:

\[
a=\frac{\alpha_++\alpha_-^*}{2},
\]

\[
b=\frac{\alpha_+-\alpha_-^*}{2}.
\]

Here:

- \(a\) is the physical conjugate sideband component.
- \(b\) is the non-physical mismatch component.

Stack the data:

\[
\mathbf y(\mathbf q)=
\begin{bmatrix}
Y_+(\mathbf q)\\
Y_-^*(\mathbf q)
\end{bmatrix}.
\]

Define templates:

\[
\mathbf x_a=
\begin{bmatrix}
U\\
U^*
\end{bmatrix},
\qquad
\mathbf x_b=
\begin{bmatrix}
U\\
-U^*
\end{bmatrix}.
\]

Then:

\[
\mathbf y(\mathbf q)=a\mathbf x_a+b\mathbf x_b+\mathbf n.
\]

Matrix form:

\[
\mathbf y(\mathbf q)=X(\mathbf q)\boldsymbol\theta+\mathbf n,
\]

with

\[
X=
\begin{bmatrix}
\mathbf x_a & \mathbf x_b
\end{bmatrix},
\qquad
\boldsymbol\theta=
\begin{bmatrix}
a\\
b
\end{bmatrix}.
\]

This model contains both extremes:

- Free VP: \(b\) unrestricted.
- Hard physical VP: \(b=0\).
- Soft physical VP: \(b\) allowed but penalized.

---

## 5. Bayesian evidence VP

Use a complex Gaussian prior:

\[
\boldsymbol\theta\sim \mathcal{CN}(0,\Lambda),
\]

where

\[
\Lambda=
\begin{bmatrix}
\tau_a^2 & 0\\
0 & \tau_b^2
\end{bmatrix}.
\]

Use

\[
\tau_b^2 < \tau_a^2
\]

to encourage conjugate-sideband physics.

Low SNR:

\[
\tau_b^2 \ll \tau_a^2.
\]

High SNR or model-mismatch regime:

\[
\tau_b^2 \approx \tau_a^2.
\]

Assume whitened noise:

\[
\mathbf n\sim\mathcal{CN}(0,\sigma^2I).
\]

Instead of maximizing over \(\boldsymbol\theta\), integrate it out:

\[
p(\mathbf y|\mathbf q)
=
\int p(\mathbf y|\mathbf q,\boldsymbol\theta)
p(\boldsymbol\theta)d\boldsymbol\theta.
\]

The covariance is:

\[
C(\mathbf q)=\sigma^2I+X\Lambda X^H.
\]

Log evidence:

\[
\ell_\mathrm{EVP}(\mathbf q)
=
-\mathbf y^HC^{-1}\mathbf y
-
\log\det C
+
\mathrm{const}.
\]

Use Woodbury to avoid large matrix inversions:

\[
\ell_\mathrm{EVP}(\mathbf q)
=
\frac{1}{\sigma^4}
\mathbf y^H
X
\left(
\Lambda^{-1}
+
\frac{1}{\sigma^2}X^HX
\right)^{-1}
X^H
\mathbf y
-
\log\det
\left(
I+
\frac{1}{\sigma^2}
\Lambda^{1/2}X^HX\Lambda^{1/2}
\right)
+\mathrm{const}.
\]

This only requires a \(2\times2\) inverse and determinant.

### Implementation helper

Add:

```python
def _eval_evidence_phys_for_q(
    U,
    Vp,
    Vm,
    base_mask,
    weights,
    q_dy,
    q_dx,
    tau_a2,
    tau_b2,
    sigma2,
    Vp_spatial=None,
    Vm_spatial=None,
    shift_basis=None,
    u_nonzero_mask=None,
):
    # Return:
    #     ell_evp, a_hat, b_hat, alpha_plus, alpha_minus,
    #     rho_phys, n_plus, n_minus, mismatch_ratio
    pass
```

The function should:

1. Shift `Vp` by `+q`.
2. Shift `Vm` by `-q`.
3. Build weighted stacked vectors:

```python
sqrtw = np.sqrt(weights[valid])
y = np.concatenate([
    sqrtw * Yp[valid],
    sqrtw * np.conj(Ym[valid]),
])
xa = np.concatenate([
    sqrtw * U[valid],
    sqrtw * np.conj(U[valid]),
])
xb = np.concatenate([
    sqrtw * U[valid],
    -sqrtw * np.conj(U[valid]),
])
X = np.stack([xa, xb], axis=1)
```

4. Compute:

```python
Lambda_inv = np.diag([1/tau_a2, 1/tau_b2])
G = X.conj().T @ X
h = X.conj().T @ y
A = Lambda_inv + G / sigma2
Ainv = np.linalg.inv(A)

gain = (h.conj().T @ Ainv @ h).real / (sigma2 * sigma2)
penalty = np.log(
    np.linalg.det(np.eye(2) + (np.diag([tau_a2, tau_b2]) @ G) / sigma2)
).real
ell = gain - penalty
theta_map = Ainv @ h / sigma2
a_hat, b_hat = theta_map
alpha_plus = a_hat + b_hat
alpha_minus = np.conj(a_hat - b_hat)
mismatch_ratio = abs(b_hat) / (abs(a_hat) + 1e-12)
```

Use `ell` as the score for low-SNR candidate ranking.

---

## 6. Hard physical VP as an intermediate version

Before implementing full evidence, test the hard physical score:

\[
S_\mathrm{phys}(\mathbf q)
=
\frac{
|c_+(\mathbf q)+c_-^*(\mathbf q)|^2
}{
u_+^2+u_-^2+\epsilon
}.
\]

where

\[
c_+(\mathbf q)=\langle U,Y_+(\mathbf q)\rangle_w,
\]

\[
c_-(\mathbf q)=\langle U,Y_-(\mathbf q)\rangle_w.
\]

Normalized version:

\[
\rho_\mathrm{phys}^2(\mathbf q)
=
\frac{
|c_+(\mathbf q)+c_-^*(\mathbf q)|^2
}{
(u_+^2+u_-^2)(v_+^2+v_-^2)+\epsilon
}.
\]

This is easier to implement than full EVP and should already reduce false peaks.

Add option:

```python
objective="free_coherence"       # current default
objective="phys_coherence"       # hard conjugate sideband
objective="phys_evidence"        # final recommended
```

---

## 7. Adaptive scale-space VP instead of discrete stage logic

Current stage logic is:

```text
stage 1: beta_high = 0
stage 2: beta_high = beta_high
```

Replace this with a scale family:

\[
w_\gamma(\mathbf k)
=
w_\mathrm{base}(\mathbf k)r(\mathbf k)^\gamma,
\qquad
\gamma\in[0,\gamma_\mathrm{max}].
\]

Each scale produces a score map:

\[
\ell_\gamma(\mathbf q).
\]

Normalize each score map on the legal region:

\[
Z_\gamma(\mathbf q)
=
\frac{
\ell_\gamma(\mathbf q)-\mathrm{median}_{\Omega_\mathrm{legal}}\ell_\gamma
}{
1.4826\,\mathrm{MAD}_{\Omega_\mathrm{legal}}\ell_\gamma+\epsilon
}.
\]

Fuse scales:

\[
\mathcal L(\mathbf q)
=
\sum_m \omega_m Z_{\gamma_m}(\mathbf q).
\]

### Two-scale default

Keep the speed of the current two-stage method but make it continuous:

\[
\gamma_0=0,\qquad \gamma_1=\gamma_\mathrm{max}.
\]

\[
\mathcal L(\mathbf q)
=
(1-\omega)Z_0(\mathbf q)+\omega Z_{\gamma_\mathrm{max}}(\mathbf q).
\]

Choose \(\omega\) dynamically:

```python
omega = sigmoid((reliability_high - reliability_low) / temperature)
```

Recommended reliability:

\[
R_\gamma
=
\Delta Z_\gamma
+
\lambda_H \log\det(-H_\gamma)_+
-
\lambda_b \frac{|b_\gamma|^2}{|a_\gamma|^2+\epsilon}.
\]

Simpler first implementation:

```python
R_gamma = top1_top2_gap_z
omega = sigmoid((R_high - R_low) / 2.0)
```

If this is too complex initially, use fixed two-scale fusion:

```python
score_fused = 0.70 * Z_low + 0.30 * Z_high
```

For this benchmark, start with high-frequency weight no more than 0.3 in the noisy regime.

---

## 8. Top-K candidate generation

Do not select only one integer peak.

Correct peaks in low SNR may not be top-1 but often remain within top-K.

Add:

```python
top_k = 20
exclusion_radius = 5
```

Candidate generation:

\[
\mathcal C=
\mathrm{TopKLocalMax}_{\mathbf q\in\Omega_\mathrm{legal}}
\mathcal L(\mathbf q).
\]

Each candidate stores:

```python
Candidate(
    q_dy,
    q_dx,
    score_fused,
    z_low,
    z_high,
    q_radius,
    n_plus,
    n_minus,
)
```

Refine all candidates locally:

```python
for cand in candidates:
    cand_refined = refine_exact_objective(cand)
```

Rank by final score:

\[
P_j
=
\frac{
\exp(\ell_j/T_q)
}{
\sum_\ell \exp(\ell_\ell/T_q)
}.
\]

Output:

- MAP candidate.
- Posterior entropy:

\[
H_P=-\sum_jP_j\log P_j.
\]

- Top-1/top-2 posterior ratio.

Use posterior entropy as confidence.

---

## 9. Optional soft geometry prior

Do not hard-code 120 degrees into the main method. It reduces generality.

Instead, add optional priors.

### 9.1 Annular prior

\[
L_q(\mathbf q)
=
-\frac{(\|\mathbf q\|-q_\mathrm{expected})^2}{2\sigma_q^2}.
\]

This is the safest prior and does not constrain orientation.

### 9.2 Equal-magnitude prior for multiple directions

For \(N\) directions:

\[
L_\kappa(\{\mathbf q_i\})
=
-\lambda_\kappa
\sum_i
(\|\mathbf q_i\|-\kappa)^2.
\]

This does not assume 120 degrees.

### 9.3 Soft calibrated geometry

If calibration provides expected vectors \(\mathbf q_i^\mathrm{calib}\):

\[
L_\mathrm{calib}
=
-\frac12
\sum_i
(\mathbf q_i-\mathbf q_i^\mathrm{calib})^T
\Sigma_i^{-1}
(\mathbf q_i-\mathbf q_i^\mathrm{calib}).
\]

### 9.4 Soft 120-degree model only as optional low-SNR extension

For standard 3-angle SIM:

\[
\mathbf g_i(\eta)
=
A\kappa
\begin{bmatrix}
\cos(\theta_0+2\pi i/3)\\
\sin(\theta_0+2\pi i/3)
\end{bmatrix}.
\]

Use:

\[
L_\mathrm{geo}
=
-\frac12
\sum_i
(\mathbf q_i-\mathbf g_i(\eta))^T
\Sigma_g^{-1}
(\mathbf q_i-\mathbf g_i(\eta)).
\]

Set \(\Sigma_g\) large by default, so the method reduces to independent VP.

Recommended strategy:

```python
geometry_prior="none"       # default for generality
geometry_prior="annular"    # recommended default for simulations
geometry_prior="calibrated" # if calibration exists
geometry_prior="soft_120"   # optional low-SNR standard-SIM mode
```

---

## 10. Code-level modification map

### 10.1 `vpsim/vp_estimator.py`

#### Modify `VPQCEstimate`

Add fields:

```python
objective: str = "free_coherence"
confidence: float = 0.0
posterior_entropy: float = 0.0
z_peak: float = 0.0
z_gap: float = 0.0
q_radius: float = 0.0
q_prior_penalty: float = 0.0
used_global: bool = False
n_candidates: int = 0
hessian_negdef: bool = True
alpha_mismatch_ratio: float = 0.0  # |b| / |a|
a_physical: complex = 0.0 + 0.0j
b_mismatch: complex = 0.0 + 0.0j
```

#### Replace `_peak_to_sidelobe_ratio()`

Keep it only for legacy debug. Add:

```python
def _legal_q_mask(shape, n_map, n_neg, min_overlap, q_min=None, q_max=None):
    ...

def _robust_zscore_map(score_map, legal_mask):
    ...

def _topk_local_maxima(score_z, legal_mask, k=20, exclusion_radius=5):
    ...
```

#### Modify `_select_best_integer_q_v3()`

Current signature:

```python
def _select_best_integer_q_v3(..., fallback_global=True, min_global_shift=4.0)
```

Replace with:

```python
def _select_best_integer_q_v3(
    rho_p,
    rho_m,
    n_map,
    q0,
    search_radius,
    coarse_step,
    min_overlap,
    smooth_iters=0,
    fallback_global=False,
    q_min=None,
    q_max=None,
    top_k=1,
    exclusion_radius=5,
    score_mode="free_coherence",
):
```

Return candidates, not just one q:

```python
return candidates, extra
```

where each candidate is:

```python
{
    "dy": int,
    "dx": int,
    "score": float,
    "z": float,
    "n_plus": int,
    "n_minus": int,
    "q_radius": float,
}
```

For backward compatibility, if `top_k=1`, the caller can use `candidates[0]`.

#### Add physical score maps

Current score map:

```python
score_map = rho_p**2 + _negq_map(rho_m)**2
```

Add:

```python
score_mode == "phys_coherence"
```

For exact map-level physical score, you need access to complex correlations, not just rho. Therefore modify `_fast_maps_v3()` to also return `uv_map`, `uu_map`, and `vv_map` or add a new function:

```python
def _fast_maps_components_v3(...):
    return uv_map, uu_map, vv_map, n_map
```

Then:

```python
uv_p, uu_p, vv_p, n_p = ...
uv_m, uu_m, vv_m, n_m = ...
uv_m_neg = _negq_map(uv_m)
uu_m_neg = _negq_map(uu_m)
vv_m_neg = _negq_map(vv_m)

z = uv_p + np.conj(uv_m_neg)
den = (uu_p + uu_m_neg) * (vv_p + vv_m_neg) + eps
score_phys = np.abs(z)**2 / den
```

#### Add evidence objective

Add:

```python
def _eval_evidence_phys_for_q(...):
    ...
```

Use it for candidate refinement and final ranking.

#### Modify `_subpixel_refine_quadratic_v3()`

Add parameters:

```python
require_negative_hessian=True
hessian_tol=1e-8
max_step_factor=0.75
objective="free_coherence" or "phys_evidence"
```

If objective is evidence, call `_eval_evidence_phys_for_q()` at sample points.

#### Modify `estimate_q_vp_one_direction()`

Add new arguments:

```python
objective: str = "free_coherence"
use_evidence: bool = False
tau_a2: float = 0.05
tau_b2: float = 0.005
sigma2: Optional[float] = None

annular_prior: bool = False
q_expected_px: Optional[float] = None
q_band_px: Optional[float] = None
sigma_q_prior: float = 10.0

top_k: int = 1
candidate_exclusion_radius: int = 5
fallback_global: bool = False

scale_fusion: str = "two_scale"  # "none", "two_scale", "multi_scale"
gamma_schedule: Tuple[float, ...] = (0.0, 0.25)
scale_weights: Optional[Tuple[float, ...]] = None
adaptive_scale_weights: bool = False

require_negative_hessian: bool = True
```

Internal logic should be:

1. Build \(U,V_+,V_-\).
2. Build legal q mask.
3. Compute scale maps for each gamma.
4. Robust-z normalize each map.
5. Fuse maps.
6. Extract top-K local candidates.
7. Refine each candidate with final exact objective.
8. Add annular prior to final ranking.
9. Return MAP candidate and QC.

### 10.2 `methods.py`

Modify `_run_vp_native()`:

1. Pass phase metadata to demodulation.
2. Auto-compute expected q if metadata contains `eta`, `NA_illum`, `lambda_ex`, `dx`.

Add:

```python
if "q_expected_px" not in vp_kwargs:
    if all(k in meta for k in ["eta", "NA_illum", "lambda_ex", "dx", "H"]):
        vp_kwargs["q_expected_px"] = (
            float(meta["eta"]) *
            2.0 * float(meta["NA_illum"]) / float(meta["lambda_ex"]) *
            float(meta["dx"]) * float(meta["H"])
        )
```

Use this only if `annular_prior=True`.

### 10.3 `vpsim/recon.py`

Add support for non-ideal phase steps in demodulation:

```python
def demodulate_3dirs_3phases(stack, phases_per_dir=None, assume_in_spatial=True):
    if phases_per_dir is None:
        phases = [0, 2*pi/3, 4*pi/3]
    else:
        phases = phases_per_dir[i]
    M = np.stack([np.ones(3), np.exp(1j*phases), np.exp(-1j*phases)], axis=1)
    Minv = np.linalg.pinv(M)
    bands = Minv @ images
```

---

## 11. Recommended implementation order

### Phase A: minimal robustness patch

Implement:

1. Remove `best_score < 0.10` fallback.
2. Add annular legal mask.
3. Add robust z-score and top1-top2 gap.
4. Add Hessian negative-definite check.
5. Sweep `beta_high` and `wiener_rel`.

Expected outcome:

- Catastrophic VP failures at 34 dBW should decrease.
- Median errors at 28–32 dBW should improve.

### Phase B: physical sideband objective

Implement:

```python
objective="phys_coherence"
```

Expected outcome:

- Lower false-peak probability.
- Better robustness at 30–34 dBW.
- Additional QC: `alpha_mismatch_ratio`.

### Phase C: top-K candidates

Implement:

```python
top_k=20
```

Refine each candidate and rank by exact objective.

Expected outcome:

- If correct q is not top-1 in noisy map but is in top-K, VP can recover it.

### Phase D: evidence VP

Implement:

```python
objective="phys_evidence"
```

Expected outcome:

- Less nuisance-parameter overfitting.
- Better low-SNR threshold behavior.

### Phase E: optional priors and scale fusion

Implement:

```python
scale_fusion="two_scale"
gamma_schedule=(0.0, 0.25)
annular_prior=True
```

Eventually:

```python
gamma_schedule=(0.0, 0.25, 0.5, 1.0)
adaptive_scale_weights=True
```

---

## 12. Ablation experiments required

Run these in exactly this order.

### Ablation 1: local-only VP

Configuration:

```python
fallback_global=False
objective="free_coherence"
top_k=1
```

Purpose:

Determine if current failures are caused by global fallback.

### Ablation 2: oracle-local VP

Initialize near ground truth:

\[
\mathbf q_0=\mathbf q_\star+\epsilon,
\qquad
\epsilon\sim U[-2,2]^2.
\]

Run only local refinement.

Purpose:

If oracle-local VP beats fairSIM/FlexSIM, then the estimator is good and the failure is initialization/search. If not, the objective/weighting is the problem.

### Ablation 3: beta sweep

```python
beta_high in {0.0, 0.25, 0.5, 1.0}
```

Purpose:

Find the best high-frequency emphasis as a function of noise.

### Ablation 4: Wiener sweep

```python
wiener_rel in {1e-3, 1e-2, 1e-1}
```

Purpose:

Check OTF-edge noise amplification.

### Ablation 5: physical objective

Compare:

```python
objective="free_coherence"
objective="phys_coherence"
```

Purpose:

Test if conjugate-sideband physics lowers false peaks.

### Ablation 6: evidence objective

Compare:

```python
objective="phys_coherence"
objective="phys_evidence"
```

Purpose:

Test if Bayesian evidence improves low-SNR robustness.

### Ablation 7: top-K

```python
top_k in {1, 5, 10, 20}
```

Purpose:

Find minimal K that recovers low-SNR correct basins.

### Ablation 8: annular prior

```python
annular_prior=False
annular_prior=True
q_band_px in {10, 15, 20, 30}
```

Purpose:

Measure the benefit and bias risk of the q-radius prior.

---

## 13. Metrics to report

Do not rely only on mean error. Mean error is dominated by catastrophic outliers.

Report:

1. Median q error.
2. 90th percentile q error.
3. Outlier rate:

\[
P_\mathrm{out}=
P(\|\hat{\mathbf q}-\mathbf q_\star\|>1\ \mathrm{px}).
\]

4. Conditional median error given no outlier.
5. Runtime.
6. Confidence calibration:
   - posterior entropy vs actual error.
   - z-gap vs actual error.
7. If CRB is computed:
   - CRB-normalized variance in non-outlier trials.

Suggested table:

| Method | Median error | Q90 error | Outlier rate >1 px | Runtime | Notes |
|---|---:|---:|---:|---:|---|

The main target is:

- Match or beat fairSIM/FlexSIM median error in 24–34 dBW.
- Reduce VP outlier rate at 34 dBW from 0.6 to near 0.0–0.1.
- Preserve low-noise VP accuracy.

---

## 14. Expected publication narrative

Do not claim that plain VP always wins. The current data show that it does not.

A stronger and more honest manuscript story is:

1. Plain VP is locally efficient and highly accurate at high SNR.
2. Plain VP exhibits threshold failure at low SNR due to false-peak selection.
3. The failure is not intrinsic to variable projection; it comes from insufficient physical/evidence regularization.
4. We introduce APC-EVP-SIM:
   - conjugate-sideband physical model,
   - Bayesian evidence over nuisance modulation parameters,
   - adaptive frequency-scale fusion,
   - top-K posterior candidate ranking,
   - optional soft q-radius or geometry prior.
5. The improved method maintains VP's CRB-level local efficiency while reducing low-SNR threshold failures.

Recommended wording:

> The proposed estimator is a physically constrained Bayesian variable-projection estimator. The conventional VP coherence objective is recovered as a special case when the sideband-mismatch prior is uninformative and a single frequency scale is used.

---

## 15. Concrete success criteria

For the current 512×512 microtubule Gaussian WGN sweep, the improved VP should aim for:

### At 24 dBW

Current VP median: about 0.022 px.  
Target: below 0.015 px.

### At 30 dBW

Current VP median: about 0.073 px.  
Target: below 0.035 px.

### At 32 dBW

Current VP median: about 0.122 px.  
Target: below 0.05 px.

### At 34 dBW

Current VP outlier rate >1 px: about 0.6.  
Target: below 0.1.

### Runtime

Current VP: about 6–7 s for 512×512 data.  
Target for robust VP:

- Minimal patch: under 8 s.
- Top-K + evidence: under 15 s.
- Still much faster than many FlexSIM runs.

---

## 16. Practical default configurations

### Fast default

```python
dict(
    objective="phys_coherence",
    top_k=5,
    fallback_global=False,
    annular_prior=True,
    q_band_px=20.0,
    beta_high=0.25,
    wiener_rel=1e-2,
    min_overlap_frac=0.20,
    smooth_iters=1,
    require_negative_hessian=True,
)
```

### Robust default

```python
dict(
    objective="phys_evidence",
    top_k=20,
    fallback_global=False,
    annular_prior=True,
    q_band_px=15.0,
    sigma_q_prior=10.0,
    gamma_schedule=(0.0, 0.25),
    scale_fusion="fixed",
    scale_weights=(0.7, 0.3),
    wiener_rel=1e-2,
    min_overlap_frac=0.20,
    tau_a2=0.05,
    tau_b2=0.005,
    require_negative_hessian=True,
)
```

### High-SNR efficient default

```python
dict(
    objective="free_coherence",
    top_k=1,
    fallback_global=False,
    annular_prior=False,
    beta_high=1.0,
    wiener_rel=1e-3,
    min_overlap_frac=0.10,
    require_negative_hessian=True,
)
```

---

## 17. Final priority list

If time is limited, implement in this exact order:

1. Remove `best_score < 0.10` global fallback.
2. Add annular legal q mask and robust z-score map.
3. Add Hessian negative-definite check.
4. Reduce `beta_high` and increase `wiener_rel` for noisy data.
5. Implement `phys_coherence`.
6. Implement top-K candidates.
7. Implement `phys_evidence`.
8. Implement adaptive scale fusion.
9. Add optional soft geometry prior.

The first four changes are likely to produce immediate improvement. The next four are the publishable VP-SIM upgrade.
