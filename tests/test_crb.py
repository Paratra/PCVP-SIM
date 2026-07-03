"""Cramér-Rao bound sanity checks."""
from __future__ import annotations

import numpy as np

from vpsim import SimParams, simulate_stack
from theory import compute_crb_for_sim


def test_crb_shapes_and_positivity():
    p = SimParams(
        H=96, W=96, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8, eta=0.85,
        n_angles=3, n_phases=3,
        Iph=1000.0, contrast=0.9,
        phantom="microtubules", add_poisson=False, background=20.0,
        obj_seed=0,
    )
    _, meta, _, _, _, _, _, obj = simulate_stack(p)
    crb = compute_crb_for_sim(obj, meta, Iph=p.Iph, background=p.background)

    # Per-direction CRB on q (in pixels) must be finite and strictly positive.
    for key in ("crb_qy_pix", "crb_qx_pix"):
        arr = np.asarray(crb[key])
        assert arr.shape == (3,), f"{key} wrong shape: {arr.shape}"
        assert np.isfinite(arr).all(), f"{key} has non-finite entries"
        assert (arr > 0).all(), f"{key} must be positive, got {arr}"


def test_crb_scales_inversely_with_photons():
    """CRB on q (std-dev units, pixels) should scale ~ 1/sqrt(Iph).

    With 10x more photons the lower bound on the standard deviation should
    shrink by roughly sqrt(10) ~= 3.16. Background relaxes this a bit, so we
    allow a loose [2, 5] window.
    """
    p = SimParams(
        H=96, W=96, eta=0.85, contrast=0.9,
        phantom="microtubules", add_poisson=False, background=20.0,
        obj_seed=0,
    )
    _, meta, _, _, _, _, _, obj = simulate_stack(p)

    crb_lo = compute_crb_for_sim(obj, meta, Iph=1000.0, background=20.0)
    crb_hi = compute_crb_for_sim(obj, meta, Iph=10000.0, background=20.0)

    ratio = np.asarray(crb_lo["crb_qy_pix"]) / np.asarray(crb_hi["crb_qy_pix"])
    assert (ratio > 2.0).all() and (ratio < 5.0).all(), (
        f"CRB std should scale ~sqrt(10)=3.16x with 10x photons, got {ratio}"
    )
