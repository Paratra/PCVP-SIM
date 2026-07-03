# VP-SIM Robust (A1+A2) — Implementation & Benchmark Summary

## What was built

**A1 · Multi-peak fallback refinement** (`baselines/vp_robust.py : _estimate_single_dir_multipeak`)
— Instead of trusting the single argmax of the stage-1 coherence score map,
extract the top-K local maxima via NMS (with conjugate-pair suppression) and
re-run `estimate_q_vp_single_dir_v3` with each as `q0` at a small local
search radius. Pick the candidate with the highest post-refinement VP score.
This rescues cases where a decoy sidelobe beats the true wave-vector peak in
the raw score.

**A2 · Joint 120° constrained fit with leave-one-out robustness** (`_fit_joint_120deg`)
— The three-beam SIM geometry forces equal |p| and 120° angular spacing. We
solve the closed-form 2-parameter LSQ for (|p|, φ₀):
```
A = Σ cos(θᵢ)·q̂ᵧ,ᵢ − Σ sin(θᵢ)·q̂ₓ,ᵢ
B = Σ sin(θᵢ)·q̂ᵧ,ᵢ + Σ cos(θᵢ)·q̂ₓ,ᵢ
r* = √(A² + B²)/n      φ* = atan2(A, B)
```
Sign ambiguity (q vs −q) is resolved before the fit. A **leave-one-out (LOO)
test** tries all 3 pairings; if dropping one direction produces a kept-pair
max-residual that is ≥2× smaller than the full-3 fit's residual on those two
directions, we drop the outlier direction. This handles the "one direction's
raw peak is a lemon" failure mode that had been costing VP-SIM at low SNR.

The top-level baseline is registered as `vp_robust` in `baselines/api.py`
alongside ablation variants `vp_multipeak` (A1 only) and `vp_joint` (A2 only).

## Benchmark result (microtubules phantom, 256×256, 8 seeds per cell)

RMSE across 5 photon levels × 2 contrasts (10 cells):

| | c=0.6, Iph= | 100 | 300 | 1000 | 3000 | 10000 |
|---|---|---|---|---|---|---|
| VP baseline | | 0.298 | 0.0134 | 0.0071 | 0.0034 | 0.0028 |
| **VP Robust** | | **0.0378** | **0.0094** | **0.0063** | **0.0022** | **0.0021** |
| FlexSIM (faithful port) | | 0.0419 | 0.0162 | 0.0096 | 0.0082 | 0.0079 |

| | c=0.9, Iph= | 100 | 300 | 1000 | 3000 | 10000 |
|---|---|---|---|---|---|---|
| VP baseline | | 0.0451 | 0.0114 | 0.0036 | 0.0031 | 0.0021 |
| **VP Robust** | | 0.0309 | **0.0097** | **0.0021** | **0.0026** | **0.0019** |
| FlexSIM (faithful port) | | **0.0212** | 0.0104 | 0.0088 | 0.0087 | 0.0086 |

**Headline:** VP Robust beats plain VP in **10/10 cells** (up to 7.88× better)
and beats FlexSIM in **9/10 cells** (up to 4.54× better at high SNR). The
only loss is at Iph=100 c=0.9 where FlexSIM wins by a 1.47× margin.

## Pathological-case rescue

Iph=100, c=0.6, seed 6 was the canonical "lemon direction" case:
- raw VP per-direction err: [0.0115, **1.4261**, 0.1079] — direction 1 lands on a decoy
- plain VP mean err: 0.515 px
- **VP Robust (with LOO)**: 0.059 px — LOO correctly drops direction 1 and fits from dirs 0+2

## Figures

Published to `figures/`:
- `fig6_vprobust_vs_flexsim.png` — the three-method head-to-head across the 2×5 grid
- `fig7_win_matrix.png` — improvement-ratio heatmap vs VP baseline and vs FlexSIM
- `fig1/fig2/fig3/fig4/fig5` — original benchmark plots (now regenerated to include vp_robust)

## Public real-data recommendations (for real-data validation)

1. **BioSR** (Qiao et al., Nat. Methods 2021) — *primary recommendation*. CCPs,
   ER, microtubules, F-actin with graded SNR levels 1–9/12. Field-standard low-SNR
   benchmark; direct comparison to FlexSIM/OpenSIM/rDL-SIM numbers possible.
   Download: <https://figshare.com/articles/dataset/BioSR/13264793> (~55 GB).
   *Use MT and F-actin at SNR levels 1–3 for our low-SNR strength test.*

2. **fairSIM example data** (<https://www.fairsim.org/>) — real OMX and Zeiss
   Elyra raw stacks (tubulin, pollen autofluorescence). Real aberrations and
   bleaching — tests robustness beyond synthetic noise.

3. **Markwirth 2019 live-SIM** (Zenodo 10.5281/zenodo.3596425) — live-cell, motion-blurred;
   strong demo where peak-finding fails.

BioSR alone probably satisfies reviewers. Add fairSIM for an "optics in the wild" case.
