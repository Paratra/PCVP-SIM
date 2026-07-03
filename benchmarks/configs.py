"""Shared SimParams presets for sweep / ablation scripts.

Defining the simulation geometry in one place avoids drift between
``run_full_sweep.py``, ``run_sweep_chunk.py``, ``run_ablation.py``, and
``run_ablation_chunk.py`` — each of which previously hard-coded its own copy
of the same microtubule + Poisson-noise baseline.
"""
from __future__ import annotations

from typing import Tuple

from vpsim import SimParams


BASELINE_METHODS: Tuple[str, ...] = (
    "vp", "pca", "cor", "pop", "acr", "irt", "dcor", "flexsim", "fairsim",
)

IPH_LIST_FULL: Tuple[float, ...] = (100.0, 300.0, 1000.0, 3000.0, 10000.0)
CONTRAST_LIST_FULL: Tuple[float, ...] = (0.6, 0.9)
SEEDS_FULL: Tuple[int, ...] = tuple(range(8))

IPH_LIST_ABLATION: Tuple[float, ...] = (300.0, 3000.0, 10000.0)
SEEDS_ABLATION: Tuple[int, ...] = (0, 1, 2, 3)


def microtubules_baseline(**overrides) -> SimParams:
    """Microtubule phantom + Poisson noise baseline used across sweeps.

    Any keyword argument overrides the default. For example, the ablation
    script pins ``contrast=0.9`` by calling
    ``microtubules_baseline(contrast=0.9)``.
    """
    defaults = dict(
        H=256, W=256, dx=135e-9,
        lambda_ex=525e-9, lambda_em=525e-9,
        NA_illum=0.8, NA_det=0.8,
        eta=0.85,
        n_angles=3, n_phases=3,
        phantom="microtubules",
        add_poisson=True,
        background=20.0,
    )
    defaults.update(overrides)
    return SimParams(**defaults)
