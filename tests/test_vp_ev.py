"""Smoke tests for EVP-SIM (vp_ev family).

Covers the three Phase A-E variants:

* ``vp_ev_free``  — Phase A only (free_coherence + robustness patches)
* ``vp_ev_phys``  — Phase A + B (phys_coherence)
* ``vp_ev``       — Phase A + B + C + D + E (phys_evidence, top-K, fusion)

At high SNR all three should land within ~0.5 pixels of the ground-truth
illumination wave-vector on a 128x128 clean synthetic stack.
"""
from __future__ import annotations

import numpy as np
import pytest

from vpsim import SimParams, simulate_stack
from baselines import AVAILABLE_BASELINES, run_baseline


# Skip the entire EVP-SIM test module when the family is disabled at the
# registry level (current project state).  Re-enabling any vp_ev variant in
# ``baselines/api.py`` will automatically reactivate these tests.
pytestmark = pytest.mark.skipif(
    not any(k in AVAILABLE_BASELINES for k in ("vp_ev", "vp_ev_phys", "vp_ev_free")),
    reason="EVP-SIM (vp_ev family) is disabled at the registry level.",
)


def _q_true_from_meta(meta):
    H = int(meta["H"])
    W = int(meta["W"])
    dx = float(meta["dx"])
    k = float(meta["k_illum_cpm"])
    th = np.asarray(meta["thetas_rad"], dtype=np.float64)
    return np.stack([k * np.sin(th) * H * dx, k * np.cos(th) * W * dx], axis=-1)


@pytest.fixture(scope="module")
def clean_stack():
    p = SimParams(
        H=128, W=128, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8,
        eta=0.85,
        n_angles=3, n_phases=3,
        Iph=50000.0, contrast=0.9,
        phantom="microtubules", add_poisson=True, background=20.0,
        obj_seed=0,
    )
    stack, meta, *_ = simulate_stack(p)
    return stack, meta


def test_vp_ev_is_registered():
    for key in ("vp_ev", "vp_ev_phys", "vp_ev_free"):
        assert key in AVAILABLE_BASELINES, f"{key} not registered in AVAILABLE_BASELINES"


@pytest.mark.parametrize("method", ["vp_ev_free", "vp_ev_phys", "vp_ev"])
def test_vp_ev_variant_runs(clean_stack, method):
    """Each variant must produce (3, 2) finite output on a clean stack."""
    stack, meta = clean_stack
    q = run_baseline(method, stack, meta)
    assert q.shape == (3, 2), f"{method}: wrong shape {q.shape}"
    assert np.isfinite(q).all(), f"{method}: non-finite output {q}"


@pytest.mark.parametrize("method", ["vp_ev_free", "vp_ev_phys", "vp_ev"])
def test_vp_ev_variant_accuracy_high_snr(clean_stack, method):
    """At Iph=50000 all three variants should be within 0.5 px of truth."""
    stack, meta = clean_stack
    q_hat = run_baseline(method, stack, meta)
    q_true = _q_true_from_meta(meta)
    err = np.linalg.norm(q_hat - q_true, axis=-1)
    assert err.max() < 0.5, (
        f"{method}: error too large at high SNR: {err.tolist()}, "
        f"q_hat={q_hat.tolist()}, q_true={q_true.tolist()}"
    )
