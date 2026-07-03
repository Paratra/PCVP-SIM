"""Reconstruct Beads_Data with PCVP + CORA pipeline.

Pipeline per dataset:
  1. Load raw (9, H, W) uint16 stack (angle-major: a0p0 a0p1 a0p2 a1p0 ...).
  2. Subtract per-stack camera floor (1% percentile).
  3. Run PCVP -> q_dy_dx (3, 2) in original-N pixel units.
  4. Estimate per-direction phase offsets phi_d for CORA demod.
  5. Run cora_reconstruct + Gaussian apodisation -> SR image (2N x 2N).
  6. Save outputs per dataset:
       SR_image.tif                            float32, 2N x 2N
       merged_SR_OTF.tif                       float32, 2N x 2N  (sum_e |H_e|^2)
       SR_spectrum_premIFFT_log_mag.tif        float32, log1p(|S * apo|)
       widefield.tif                           float32, mean of 9 raw frames
       widefield_upsampled_2x.tif              float32, 2N x 2N, freq-domain zero-pad
       score_map_pcvp_dirN_2d.png   x3         PCVP coherence score, 2D heatmap
       score_map_pcvp_dirN_3d.png   x3         PCVP coherence score, 3D surface
       qc.json                                 all predicted parameters
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "dist" / "pcvp"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pcvp import (  # noqa: E402
    build_pupil,
    demodulate_3dirs_3phases,
    estimate_pcvp,
    otf_from_pupil,
)
from vpsim.cora_recon import cora_reconstruct  # noqa: E402
from vpsim.hifi_reconstruction import (  # noqa: E402
    _build_hifi_otf_provider,
    _wiener_filter_W1,
    hifi_reconstruct,
)
from vpsim.fft_utils import fft2c, ifft2c  # noqa: E402
from vpsim.recon import demodulate_three_phase_single_dir  # noqa: E402

# Reuse PCVP score-map builder + static plotters from the diagnostic script,
# so the bead score maps match the manuscript figure style
# (figures/score_maps_re1.95_dBW10/): Turbo cmap normalised to [0,1], full-field
# 2D with an inward-tick frame, 20 px zoom, 3D surface with elevated markers +
# yellow guide lines, and a standalone "score (norm.)" colorbar.
from plot_score_maps_3d import (  # noqa: E402
    build_pcvp_map,
    _normalise01,
    _plot_static_2d,
    _plot_static_2d_zoom,
    _plot_static_3d,
    _save_standalone_colorbar,
)


def parse_parameters_txt(path: Path) -> dict:
    out: dict = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            k, v = (s.strip() for s in line.split("=", 1))
            for unit in ("nm", "um", "mm", "m"):
                if v.endswith(unit):
                    v = v[: -len(unit)].strip()
                    break
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def build_meta(params: dict, H: int, W: int) -> dict:
    """Build the PCVP/HiFi meta dict from parameters.txt + user clarifications.

    parameters.txt:
      NA=1.5, Lambda=510 nm (emission), dx=72.2 nm, illumination_factor=0.3 (= eta)
    """
    na = float(params["NA"])
    lam_em_m = float(params["Lambda"]) * 1e-9
    dx_m = float(params["dx"]) * 1e-9
    eta = float(params["illumination_factor"])
    return dict(
        H=H,
        W=W,
        dx=dx_m,
        NA_det=na,
        NA_illum=na,
        lambda_em=lam_em_m,
        lambda_ex=lam_em_m,  # excitation wavelength does not enter the algorithm
        eta=eta,
        n_angles=3,
        n_phases=3,
    )


def estimate_q_with_qc(stack: np.ndarray, meta: dict, q_band_px: float):
    """Same as pcvp.run_pcvp but returns QC payload too."""
    H, W = meta["H"], meta["W"]
    P, _, _, _ = build_pupil(H, W, meta["dx"], meta["NA_det"], meta["lambda_em"])
    OTF, _ = otf_from_pupil(P)

    n_a, n_p = meta["n_angles"], meta["n_phases"]
    stack3 = stack.reshape(n_a, n_p, H, W)
    bands, _ = demodulate_3dirs_3phases(stack3, assume_in_spatial=True)

    q_exp = eta_to_q_expected(meta)
    q_dy_dx, qc = estimate_pcvp(
        bands,
        OTF,
        top_k=3,
        annular_prior=True,
        q_band_px=q_band_px,
        wiener_rel=1e-2,
        min_overlap_frac=0.20,
        require_negative_hessian=True,
        q_expected_px=q_exp,
    )
    return np.asarray(q_dy_dx, dtype=np.float64), qc, OTF


def eta_to_q_expected(meta: dict) -> float:
    return float(meta["eta"]) * 2.0 * meta["NA_illum"] / meta["lambda_ex"] * meta["dx"] * meta["H"]


def phase_and_modulation_from_alpha(alpha_plus: complex,
                                    alpha_minus: complex) -> tuple[float, float]:
    """Initial phase and modulation depth from PCVP's closed-form alpha.

    Implements Eqs. 15-16 of the PCVP manuscript (Song et al.,
    ``evp_phasea_manuscript.tex``):

    .. math::

        \\hat\\varphi_{\\theta,0} = \\tfrac{1}{2}\\,
            \\mathrm{wrap}\\!\\left[ \\arg\\hat\\alpha_{\\theta,+1}
                                   - \\arg\\hat\\alpha_{\\theta,-1} \\right],
        \\qquad
        \\hat m_\\theta = |\\hat\\alpha_{\\theta,+1}| + |\\hat\\alpha_{\\theta,-1}|.

    The two-sideband formula is symmetric in :math:`\\pm 1`, which is more
    robust than reading the phase from a single sideband.
    """
    arg_diff = np.angle(alpha_plus) - np.angle(alpha_minus)
    # Wrap arg_diff into (-pi, pi] before halving, otherwise a 2pi ambiguity
    # in the difference would leak into the half-angle.
    wrapped = (float(arg_diff) + np.pi) % (2.0 * np.pi) - np.pi
    phi = 0.5 * wrapped
    m = abs(complex(alpha_plus)) + abs(complex(alpha_minus))
    return float(phi), float(m)


def pcvp_phase_modulation_per_dir(qc: dict) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised wrapper for :func:`phase_and_modulation_from_alpha` over all
    directions in PCVP's QC payload.
    """
    n_a = len(qc)
    phi = np.zeros(n_a, dtype=np.float64)
    m = np.zeros(n_a, dtype=np.float64)
    for d in range(n_a):
        phi[d], m[d] = phase_and_modulation_from_alpha(
            qc[d].alpha_plus, qc[d].alpha_minus
        )
    return phi, m


def compute_merged_otf(meta: dict, q_dy_dx: np.ndarray, N: int) -> np.ndarray:
    """Reconstruct the SR-OTF used as Wiener denominator (sum |H|^2 over all
    bands and orientations, shifted to their final SR positions).

    Uses the *same* OTF provider as hifi_reconstruct so the merged map exactly
    matches the Wiener denominator inside that pipeline.
    """
    otf = _build_hifi_otf_provider(meta)
    pxpy_list = [(float(q_dy_dx[d, 1]), float(q_dy_dx[d, 0])) for d in range(q_dy_dx.shape[0])]
    return _wiener_filter_W1(otf, (2 * N, 2 * N), pxpy_list)


def write_tif(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), arr.astype(np.float32, copy=False))


def short_name(fname: str) -> str:
    """20260520-142053_Ming-106mW-sim image_.tif -> beads_106mW."""
    s = fname.lower()
    for tok in s.replace(".", "_").split("_"):
        if tok.endswith("mw") and tok[:-2].lstrip("-+0123456789").rstrip("0123456789") == "":
            return f"beads_{tok}"
    return Path(fname).stem


def upsample_freq_zero_pad(img: np.ndarray, scale: int = 2) -> np.ndarray:
    """Upsample an image by `scale` via zero-padding in the centred FFT.

    Preserves spatial amplitude (multiplies by scale^2 to compensate for FFT
    normalisation so the output's mean matches the input's). Returns a
    real-valued (scale*H, scale*W) array.
    """
    img = np.asarray(img, dtype=np.float64)
    H, W = img.shape
    Ho, Wo = scale * H, scale * W
    F = fft2c(img)
    F_pad = np.zeros((Ho, Wo), dtype=np.complex128)
    y0 = (Ho - H) // 2
    x0 = (Wo - W) // 2
    F_pad[y0:y0 + H, x0:x0 + W] = F
    out = np.real(ifft2c(F_pad)) * (scale * scale)
    return out


def _crop_centered(M: np.ndarray, half: int) -> np.ndarray:
    H, W = M.shape
    cy, cx = H // 2, W // 2
    return M[cy - half:cy + half + 1, cx - half:cx + half + 1]


def save_pcvp_score_maps(stack: np.ndarray, meta: dict, q_dy_dx: np.ndarray,
                         out_dir: Path, crop_px: int | None = None,
                         win_px: int = 20, stride_3d: int = 2,
                         save_colorbar: bool = False,
                         show_legend: bool = True) -> None:
    """Save the PCVP coherence score map per direction in the manuscript style.

    Delegates rendering to the shared figure functions in
    ``plot_score_maps_3d`` so the output matches
    ``figures/score_maps_re1.95_dBW10/`` exactly:
      * 2D : full-field (``crop_px=None``) Turbo heatmap of the [0,1]-normalised
        coherence S(q), inward-tick frame, no axis labels/title/legend.
      * zoom : ``win_px``×``win_px`` window centred on q_est, red q_est dot.
      * 3D : Turbo surface (elev 15°, azim −60°) with an elevated marker and a
        yellow dashed guide line.

    Real bead/cell data has no ground truth, so we pass ``gt_q=None``: only the
    q_est marker is drawn (magenta hollow square in 2D, magenta X in 3D, red dot
    in zoom). A legend is shown only when ``show_legend`` is True (the batch
    drivers enable it just for the 100 mW stacks). The navy ground-truth box from
    the reference figures is omitted (there is no GT for real experimental data).

    ``crop_px`` (None = full field), ``win_px`` (zoom window), ``stride_3d`` (3D
    surface subsampling for speed on large grids) are tunable. ``save_colorbar``
    writes a per-folder standalone colorbar (off by default; one shared colorbar
    is written at the batch root instead).
    """
    H, W = meta["H"], meta["W"]
    P, _, _, _ = build_pupil(H, W, meta["dx"], meta["NA_det"], meta["lambda_em"])
    OTF, _ = otf_from_pupil(P)

    n_a, n_p = meta["n_angles"], meta["n_phases"]
    stack3 = stack.reshape(n_a, n_p, H, W)
    for d in range(n_a):
        B0, Bp, Bm = demodulate_three_phase_single_dir(stack3[d], assume_in_spatial=True)
        M = _normalise01(build_pcvp_map(B0, Bp, Bm, OTF))
        q_est = (float(q_dy_dx[d, 0]), float(q_dy_dx[d, 1]))  # (qy, qx)

        _plot_static_2d(
            "pcvp", "", M, gt_q=None, peak_q=q_est,
            out_png=str(out_dir / f"score_map_pcvp_dir{d}_2d.png"),
            crop=crop_px, show_legend=show_legend, show_colorbar=False,
        )
        _plot_static_2d_zoom(
            "pcvp", "", M, gt_q=None, peak_q=q_est,
            out_png=str(out_dir / f"score_map_pcvp_dir{d}_2d_zoom.png"),
            win_px=win_px, show_colorbar=False, show_legend=show_legend,
        )
        _plot_static_3d(
            "pcvp", "", M, gt_q=None, peak_q=q_est,
            out_png=str(out_dir / f"score_map_pcvp_dir{d}_3d.png"),
            crop=crop_px, stride=stride_3d, show_legend=show_legend,
        )
    if save_colorbar:
        _save_standalone_colorbar(str(out_dir / "score_map_colorbar.png"))


def _gauss_apodisation(shape: tuple, q_radius_px_2N: float, fwhm_frac: float = 1.0) -> np.ndarray:
    """Gaussian apodisation centred at DC.

    FWHM = ``fwhm_frac * q_radius_px_2N``, so at the SR-OTF edge the apo
    drops off smoothly. Returns a real (H, W) mask in [0, 1].
    """
    H, W = shape
    cy, cx = H // 2, W // 2
    yy, xx = np.indices((H, W))
    r = np.hypot(yy - cy, xx - cx)
    fwhm = max(float(fwhm_frac) * float(q_radius_px_2N), 1.0)
    sigma = fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return np.exp(-0.5 * (r / sigma) ** 2).astype(np.float64)


def run_one(tif_path: Path, params: dict, out_root: Path, q_band_px: float,
            w1: float, w2: float, method: str = "cora", mu_rel: float = 1e-3,
            support_thresh_rel: float = 1e-4, apo_fwhm_frac: float = 1.3) -> dict:
    name = short_name(tif_path.name)
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}  ({tif_path.name}) ===")

    raw = tifffile.imread(str(tif_path))
    if raw.shape[0] != 9:
        raise RuntimeError(f"expected 9 frames, got {raw.shape}")
    H, W = raw.shape[1], raw.shape[2]
    raw_f = raw.astype(np.float64)
    floor = float(np.percentile(raw_f, 1.0))
    stack = np.maximum(raw_f - floor, 0.0)
    print(f"  raw shape={raw.shape} dtype={raw.dtype} "
          f"floor(1%)={floor:.1f} peak={raw_f.max():.0f}")

    meta = build_meta(params, H, W)
    q_exp = eta_to_q_expected(meta)
    print(f"  q_expected_px = {q_exp:.2f}  (annulus +/-{q_band_px:.0f})")

    t0 = time.time()
    q_dy_dx, qc, _ = estimate_q_with_qc(stack, meta, q_band_px=q_band_px)
    t_q = time.time() - t0
    print(f"  PCVP done in {t_q:.2f}s")
    radii = [float(np.hypot(*q_dy_dx[d])) for d in range(3)]
    for d in range(3):
        est = qc[d]
        print(f"    dir{d}: q=({q_dy_dx[d,0]:+7.3f},{q_dy_dx[d,1]:+7.3f}) "
              f"|q|={radii[d]:6.2f}  rho+={est.rho_plus:.3f} "
              f"rho-={est.rho_minus:.3f}  conf={est.confidence:.3f} "
              f"hess_ok={est.hessian_negdef}")

    # Recover initial phase + modulation depth from PCVP's closed-form alpha
    # (Eqs. 15-16 of the PCVP manuscript). These are used both as inputs to
    # CORA and as QC fields in qc.json.
    phi_per_dir, modul_per_dir = pcvp_phase_modulation_per_dir(qc)
    for d in range(3):
        print(f"    dir{d}: phi={phi_per_dir[d]:+.4f} rad  m={modul_per_dir[d]:.4f}  "
              f"|a+|={abs(qc[d].alpha_plus):.4f}  |a-|={abs(qc[d].alpha_minus):.4f}")

    t0 = time.time()
    pha_off: np.ndarray | None = None
    if method == "hifi":
        sr_img, inter = hifi_reconstruct(
            stack, meta, q_dy_dx, w1=w1, w2=w2,
            sub_optimization=True, return_intermediates=True,
        )
        merged_otf = compute_merged_otf(meta, q_dy_dx, H)
        sr_spec_mag = np.abs(inter["fft_final"]).astype(np.float32)
    elif method == "cora":
        # Use PCVP's paper-formula initial phase (Eq. 15) as CORA's
        # per-direction global phase offset.
        pha_off = phi_per_dir.copy()
        print(f"  CORA phase offsets from PCVP alpha (rad): {pha_off.tolist()}")
        _, inter = cora_reconstruct(
            stack, meta, q_dy_dx,
            pha_off_per_dir=pha_off,
            mu_rel=mu_rel,
            support_thresh_rel=support_thresh_rel,
            return_intermediates=True,
        )
        # Apodisation: smooth the SR-OTF's hex sidelobes by tapering the
        # raw S spectrum with a Gaussian centred at DC. FWHM is scaled to
        # the SR cutoff radius (q_max + det-OTF cutoff in N-grid pixels).
        q_max = float(np.max(np.linalg.norm(q_dy_dx, axis=1)))
        det_cutoff_px = 2.0 * meta["NA_det"] / meta["lambda_em"] * meta["dx"] * meta["H"]
        sr_cutoff_2N = q_max + det_cutoff_px  # array units on the 2N grid
        H2 = 2 * H
        apo = _gauss_apodisation((H2, H2), sr_cutoff_2N, fwhm_frac=apo_fwhm_frac)
        S_apo = inter["S"] * apo
        from vpsim.fft_utils import ifft2c
        sr_img = np.real(ifft2c(S_apo))
        sr_img = np.where(sr_img < 0.0, 0.0, sr_img)
        m_val = float(sr_img.max())
        if m_val > 0:
            sr_img = 255.0 * sr_img / m_val
        sr_img = np.ascontiguousarray(sr_img, dtype=np.float64)
        # sup = sum_e |H_e|^2 on the 2x grid (the Wiener denominator's
        # OTF-energy term) -- this IS the merged SR-OTF.
        merged_otf = np.ascontiguousarray(inter["sup"], dtype=np.float64)
        # |S * apo| is the spectrum that's about to be iFFT'd (what the user wanted).
        sr_spec_mag = np.abs(S_apo).astype(np.float32)
    else:
        raise ValueError(f"unknown method: {method}")
    t_r = time.time() - t0
    print(f"  {method.upper()} recon done in {t_r:.2f}s  "
          f"SR shape={sr_img.shape} min={sr_img.min():.1f} max={sr_img.max():.1f}")
    print(f"  merged SR-OTF shape={merged_otf.shape} "
          f"min={merged_otf.min():.3e} max={merged_otf.max():.3e} "
          f"nnz_frac={float((merged_otf > 1e-6 * merged_otf.max()).mean()):.3f}")

    # Widefield = mean of 9 raw frames (raw, not floor-subtracted; that is
    # what a microscope user sees through the eyepiece). Save native and a
    # 2x upsampled version obtained via frequency-domain zero-padding so it
    # shares the SR image's pixel grid for overlays.
    wf = raw_f.mean(axis=0)
    wf_2x = upsample_freq_zero_pad(wf, scale=2)

    write_tif(out_dir / "SR_image.tif", sr_img)
    write_tif(out_dir / "merged_SR_OTF.tif", merged_otf)
    # User request: log the spectrum magnitude before saving (raw |S| has
    # huge dynamic range; log1p makes it visually inspectable).
    write_tif(out_dir / "SR_spectrum_premIFFT_log_mag.tif",
              np.log1p(sr_spec_mag.astype(np.float32)))
    write_tif(out_dir / "widefield.tif", wf)
    write_tif(out_dir / "widefield_upsampled_2x.tif", wf_2x)

    # PCVP score maps (2D + 3D PNG per direction).
    print("  rendering PCVP score maps ...")
    save_pcvp_score_maps(stack, meta, q_dy_dx, out_dir, crop_px=200)

    qc_text = {
        "dataset": name,
        "file": tif_path.name,
        "raw_floor_subtracted": floor,
        "raw_peak": float(raw_f.max()),
        "meta": {k: (v if not isinstance(v, float) else float(v)) for k, v in meta.items()},
        "q_expected_px": q_exp,
        "q_band_px": q_band_px,
        "method": method,
        "w1_w2": [w1, w2],
        "mu_rel": mu_rel,
        "support_thresh_rel": support_thresh_rel,
        "apo_fwhm_frac": apo_fwhm_frac,
        "cora_phase_offsets_rad": (pha_off.tolist() if pha_off is not None else None),
        "q_dy_dx": q_dy_dx.tolist(),
        "q_radii_px": radii,
        "per_dir": {
            int(d): {
                "q_dy": float(qc[d].q_dy),
                "q_dx": float(qc[d].q_dx),
                # PCVP closed-form sideband coefficients (Eq. 11 in PCVP paper)
                "alpha_plus_real":  float(qc[d].alpha_plus.real),
                "alpha_plus_imag":  float(qc[d].alpha_plus.imag),
                "alpha_minus_real": float(qc[d].alpha_minus.real),
                "alpha_minus_imag": float(qc[d].alpha_minus.imag),
                # Derived illumination parameters (Eqs. 15-16 in PCVP paper)
                "initial_phase_rad": float(phi_per_dir[d]),
                "modulation_depth": float(modul_per_dir[d]),
                # Coherence diagnostics
                "rho_plus": float(qc[d].rho_plus),
                "rho_minus": float(qc[d].rho_minus),
                "confidence": float(qc[d].confidence),
                "hessian_negdef": bool(qc[d].hessian_negdef),
            } for d in range(3)
        },
        "sr_image_stats": {
            "shape": list(sr_img.shape),
            "min": float(sr_img.min()),
            "max": float(sr_img.max()),
            "mean": float(sr_img.mean()),
        },
        "merged_otf_stats": {
            "max": float(merged_otf.max()),
            "support_frac_thresh_1e-3_of_max": float(
                (merged_otf > 1e-3 * merged_otf.max()).mean()
            ),
        },
        "timings_s": {"pcvp": t_q, "recon": t_r},
    }
    with open(out_dir / "qc.json", "w", encoding="utf-8") as f:
        json.dump(qc_text, f, indent=2)
    return qc_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(PROJECT_ROOT / "data" / "Beads_Data"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "result"))
    ap.add_argument("--method", choices=["hifi", "cora"], default="cora")
    ap.add_argument("--q-band-px", type=float, default=20.0)
    ap.add_argument("--w1", type=float, default=1.2)
    ap.add_argument("--w2", type=float, default=0.1)
    ap.add_argument("--mu-rel", type=float, default=1e-3,
                    help="CORA Wiener regularisation (fraction of max(sum |H|^2))")
    ap.add_argument("--support-thresh-rel", type=float, default=1e-4,
                    help="CORA support mask threshold (fraction of max(sup))")
    ap.add_argument("--apo-fwhm-frac", type=float, default=1.3,
                    help="CORA apodisation Gaussian FWHM as fraction of SR cutoff")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_root = Path(args.out)
    params_path = data_dir / "parameters.txt"
    params = parse_parameters_txt(params_path)
    print("Parameters:", params)

    tifs = sorted(p for p in data_dir.glob("*.tif"))
    if not tifs:
        raise SystemExit(f"No .tif files in {data_dir}")

    summary = []
    for tif in tifs:
        rec = run_one(tif, params, out_root, q_band_px=args.q_band_px,
                      w1=args.w1, w2=args.w2, method=args.method,
                      mu_rel=args.mu_rel, support_thresh_rel=args.support_thresh_rel,
                      apo_fwhm_frac=args.apo_fwhm_frac)
        summary.append(rec)

    with open(out_root / "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nAll done. Summary -> {out_root / '_summary.json'}")


if __name__ == "__main__":
    main()
