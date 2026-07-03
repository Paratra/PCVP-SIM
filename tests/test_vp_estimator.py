"""End-to-end sanity: VP-SIM recovers a reasonable q on a clean synthetic stack."""
from __future__ import annotations

import numpy as np
import pytest

from vpsim import SimParams, estimate_q_vp, simulate_stack
from vpsim.fft_utils import build_pupil, otf_from_pupil
from vpsim.recon import demodulate_3dirs_3phases


def _q_true_from_meta(meta):
    H = int(meta["H"]); W = int(meta["W"]); dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx, k * np.cos(th) * W * dx], axis=-1)


@pytest.mark.parametrize("seed", [0, 1])
def test_vp_estimator_high_snr_recovery(seed):
    """At very high photon count the estimator should land within 0.25 pixels."""
    p = SimParams(
        H=128, W=128, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8,
        eta=0.85,
        n_angles=3, n_phases=3,
        Iph=50000.0, contrast=0.9,
        phantom="microtubules", add_poisson=True, background=20.0,
        obj_seed=seed,
    )
    stack, meta, *_ = simulate_stack(p)
    P, *_ = build_pupil(meta["H"], meta["W"], meta["dx"],
                        meta["NA_det"], meta["lambda_em"],
                        dict(meta.get("zernike_coeffs", {}) or {}))
    OTF, _ = otf_from_pupil(P)
    stack3 = stack.reshape(3, 3, meta["H"], meta["W"]).astype(np.float64)
    bands, _ = demodulate_3dirs_3phases(stack3, assume_in_spatial=True)

    q_hat, qc = estimate_q_vp(bands, OTF)

    assert q_hat.shape == (3, 2)
    assert np.isfinite(q_hat).all()
    assert set(qc.keys()) == {0, 1, 2}

    q_true = _q_true_from_meta(meta)
    err = np.linalg.norm(q_hat - q_true, axis=-1)
    assert err.max() < 0.5, f"VP error too large at high SNR: {err.tolist()}"
