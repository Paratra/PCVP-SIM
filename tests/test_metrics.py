"""Tests for vpsim.metrics — covers the rename from metricies.py -> metrics.py."""
from __future__ import annotations

import numpy as np

from vpsim.metrics import robust_std, snr_percentile


def test_robust_std_matches_mad_formula():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, size=10000)
    sd = robust_std(x)
    # For large Gaussian samples the MAD-based estimate should approach the true std.
    assert abs(sd - 1.0) < 0.1, f"robust_std off: {sd}"


def test_robust_std_empty_array_returns_zero():
    assert robust_std(np.array([])) == 0.0


def test_robust_std_ignores_nans():
    x = np.array([1.0, 2.0, np.nan, 3.0, 4.0, 5.0])
    sd = robust_std(x)
    assert np.isfinite(sd) and sd > 0.0


def test_snr_percentile_is_positive_on_bright_spots():
    img = np.full((64, 64), 10.0)
    img[:8, :8] = 100.0
    snr = snr_percentile(img)
    assert np.isfinite(snr)
    assert snr > 0.0
