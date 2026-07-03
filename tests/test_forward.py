"""Forward model sanity checks."""
from __future__ import annotations

import numpy as np

from vpsim import SimParams, simulate_stack


def test_simulate_stack_shape_and_finiteness():
    p = SimParams(
        H=64, W=64, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8,
        eta=0.85,
        n_angles=3, n_phases=3,
        Iph=1000.0, contrast=0.9,
        phantom="microtubules", add_poisson=True, background=20.0,
        obj_seed=0,
    )
    stack, meta, *_ = simulate_stack(p)

    assert stack.shape == (9, 64, 64), f"unexpected shape: {stack.shape}"
    assert np.isfinite(stack).all(), "stack has non-finite values"
    assert stack.min() >= 0.0, "stack should be non-negative (Poisson counts)"

    for key in ("H", "W", "dx", "NA_det", "lambda_em", "k_illum_cpm", "thetas_rad"):
        assert key in meta, f"meta missing {key}"
    assert len(meta["thetas_rad"]) == 3


def test_simulate_stack_deterministic_with_seed():
    p = SimParams(
        H=48, W=48, phantom="beads", obj_seed=42,
        Iph=500.0, contrast=0.9, add_poisson=False,
    )
    a, _, *_ = simulate_stack(p)
    b, _, *_ = simulate_stack(p)
    np.testing.assert_array_equal(a, b)
