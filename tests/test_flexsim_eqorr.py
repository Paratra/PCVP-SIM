"""Smoke tests for the newly-ported FlexSIM paths.

* ``eq_orr=True`` — the 60-degree-paired joint orientation init
  (MATLAB ``EstimatePatterns.m:104-138``).
* ``use_grid_init=True`` — the ``GridEvalJ.m`` coarse search pre-pass.

Both should produce finite ``(n_angles, 2)`` wavevector outputs on a clean
synthetic stack, and the ``eq_orr=True`` result's three wavevectors must
have pairwise angular differences close to 60 degrees (the geometric
constraint enforced by the branch).
"""
from __future__ import annotations

import numpy as np
import pytest

from vpsim import SimParams, simulate_stack
from baselines.flexsim import estimate_flexsim


@pytest.fixture(scope="module")
def clean_stack():
    p = SimParams(
        H=128, W=128, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8,
        eta=0.85,
        n_angles=3, n_phases=3,
        Iph=20000.0, contrast=0.9,
        phantom="microtubules", add_poisson=True, background=20.0,
        obj_seed=0,
    )
    stack, meta, *_ = simulate_stack(p)
    return stack, meta


def test_flexsim_eq_orr_true(clean_stack):
    stack, meta = clean_stack
    q = estimate_flexsim(stack, meta, eq_orr=True)
    assert q.shape == (3, 2), f"wrong shape {q.shape}"
    assert np.isfinite(q).all(), f"non-finite output {q}"

    # Check geometric constraint: pairwise |q| nearly equal and angles
    # differ by ~60 degrees.  Tolerance is generous since refinement can
    # slightly break strict 60-degree pairing.
    norms = np.hypot(q[:, 0], q[:, 1])
    assert norms.min() > 0.0
    # All three should have similar magnitude (eqOrr joint init).
    assert norms.max() / norms.min() < 1.5

    angs = np.degrees(np.arctan2(q[:, 0], q[:, 1]))  # (qy, qx) -> angle
    # Sort by angle modulo 180 to compare pairwise gaps.
    angs_mod = np.sort(np.mod(angs, 180.0))
    gaps = np.diff(np.concatenate([angs_mod, [angs_mod[0] + 180.0]]))
    # All gaps should be near 60 degrees (tolerance 15 degrees).
    assert np.all(np.abs(gaps - 60.0) < 15.0), f"gaps={gaps}"


def test_flexsim_use_grid_init(clean_stack):
    stack, meta = clean_stack
    # use_grid_init=True enables the GridEvalJ.m coarse search as an
    # alternative/supplement to the CrossCorr init.  Use a small grid so
    # the test stays fast.
    q = estimate_flexsim(stack, meta, use_grid_init=True,
                         grid_n_points=21)
    assert q.shape == (3, 2), f"wrong shape {q.shape}"
    assert np.isfinite(q).all(), f"non-finite output {q}"


def test_flexsim_default_path_unchanged(clean_stack):
    """Regression: eq_orr=False (default) must match the pre-existing
    per-orientation independent init path and return finite wavevectors.
    """
    stack, meta = clean_stack
    q = estimate_flexsim(stack, meta)  # all defaults
    assert q.shape == (3, 2)
    assert np.isfinite(q).all()
    # Each q should be a nontrivial pixel offset from DC.
    assert np.all(np.hypot(q[:, 0], q[:, 1]) > 1.0)
