# VP-SIM Project - Phase 2 Deliverables

This file indexes everything that was built for Phase 2 of the VP-SIM project.

## Headline numbers (Monte-Carlo sweep, faithful baselines)

At the reference cell `I_ph = 10000, c_d = 0.9` (microtubule phantom, 256x256, NA 0.8, 3 orientations x 3 phases, 8 seeds). POP/ACR/IRT are reported **as the original publications describe** (integer-peak only; no post-hoc subpixel refinement):

| Method               | RMSE (pix) |
|----------------------|-----------:|
| **VP-SIM (ours)**    | **0.0021** |
| dCOR-SIM             | 0.0055     |
| FlexSIM-like         | 0.0055     |
| COR/FairSIM          | 0.0253     |
| PCA-SIM              | 0.0535     |
| POP (integer peak)   | 0.5365     |
| ACR (integer peak)   | 0.5365     |
| IRT (integer peak)   | 0.5365     |
| **CRB**              | **0.0004** |

For reference, adding our safeguarded subpixel refinement on top of POP/ACR/IRT (non-standard "+refine" variants, shipped separately in the code) drops them to ~0.0055 pix — matching dCOR/FlexSIM.

**Honest headline:** VP-SIM is **1.3–2.6×** better than the best subpixel baseline (COR, dCOR-SIM, or FlexSIM-like depending on the cell) for `I_ph ≥ 300`. At the lowest tested SNR (`I_ph = 100`), COR/FairSIM slightly beats VP-SIM (0.033 vs 0.045 pix at c=0.9; 0.043 vs 0.072 pix at c=0.6). VP-SIM sits `2.5–6.6×` from the Cramér-Rao lower bound across the sweep.

## Code

- `vpsim/` - VP-SIM estimator (primary: `vp_estimator.py`)
- `baselines/` - Python re-implementations of POP, COR/FairSIM, ACR, IRT, PCA-SIM, dCOR-SIM, FlexSIM-like (unified API)
- `theory/crb.py` - closed-form Cramer-Rao bound for Poisson noise
- `benchmarks/runner.py` - sweep orchestration
- `benchmarks/ablation.py` - ablation configs and runner
- `viz/plots.py` - publication plotting primitives
- `scripts/` - sweep chunks, merge, make_figures

## Data

- `runs/full_sweep.json` - 480 records (5 Iph x 2 contrasts x 8 seeds x 3 dirs x 2 orders, 8 methods + CRB)
- `runs/ablation.json` - 3 Iph x 8 configs x 4 seeds

## Figures

In `figures/` and `docs/manuscript/figures/`:

1. `fig1_rmse_vs_photons_c0p9.png` - single-panel RMSE vs Iph at c=0.9
2. `fig1b_rmse_vs_photons_c0p6.png` - single-panel at c=0.6
3. `fig2_rmse_twopanel.png` - two-panel (both contrasts) for manuscript Fig. 1
4. `fig3_ablation.png` - 8-config ablation bar chart (manuscript Fig. 4)
5. `fig4_vp_crb_gap.png` - VP/CRB efficiency ratio (manuscript Fig. 2)
6. `fig5_scatter_iph300_c0p9.png` - per-direction error scatter (manuscript Fig. 3)

## Manuscript

- `docs/manuscript/vpsim_manuscript.tex` - full publication-grade LaTeX source (10 pages)
- `docs/manuscript/vpsim_manuscript.pdf` - compiled PDF (~670 KB, 10 pages)
- `docs/manuscript/refs.bib` - 14 BibTeX entries (Gustafsson 2000/2008, Heintzmann 1999, Shroff 2009, Wicker 2013, FairSIM, IRT, PCA-SIM, dCOR-SIM, FlexSIM, Golub 1973, O'Leary 2013, etc.)

Notation follows Gustafsson (2008): wave vector `p_d`, modulation depth `c_d`, phase `phi_d`.

## Ablation findings (c_d = 0.9, I_ph = 10000)

| Config                    | RMSE (pix) | x full |
|---------------------------|-----------:|-------:|
| full (all enabled)        | 0.0021     | 1.0    |
| no subpixel refinement    | 0.508      | 239    |
| no Wiener band eq.        | 0.011      | 5.0    |
| harsh OTF thresh 0.30     | 0.010      | 4.6    |
| no stage-2 reweight       | 0.0036     | 1.7    |
| beta=0 (uniform weights)  | 0.0036     | 1.7    |
| soft OTF thresh 0.01      | 0.0025     | 1.2    |
| no smoothing              | 0.0021     | 1.0    |

Conclusion: safeguarded subpixel refinement and Wiener equalization are the two pieces that dominate performance.
