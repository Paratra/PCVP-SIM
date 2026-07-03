"""Smoke tests for the baseline API: every registered method runs and returns
an (n_angles, 2) array of finite wave-vectors on a clean synthetic stack."""
from __future__ import annotations

import numpy as np
import pytest

from vpsim import SimParams, simulate_stack
from baselines import AVAILABLE_BASELINES, run_baseline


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


@pytest.mark.parametrize("method", AVAILABLE_BASELINES)
def test_baseline_runs(clean_stack, method):
    stack, meta = clean_stack
    q = run_baseline(method, stack, meta)
    assert q.shape == (3, 2), f"{method}: wrong shape {q.shape}"
    assert np.isfinite(q).all(), f"{method}: non-finite output {q}"
