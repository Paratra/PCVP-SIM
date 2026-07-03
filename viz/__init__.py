"""Publication-quality visualization for VP-SIM benchmarks."""

from .plots import (
    plot_rmse_vs_photons,
    plot_ablation,
    plot_q_scatter,
)

__all__ = [
    "plot_rmse_vs_photons",
    "plot_ablation",
    "plot_q_scatter",
]
