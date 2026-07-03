from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class SimParams:
    """Parameter container for 2D-SIM synthetic data.

    Notes
    -----
    This dataclass is intentionally minimal and mirrors the fields used by
    ``scripts/generate_sim.py`` and ``src/sim2d.py``.

    Units
    -----
    * dx: meters/pixel
    * lambda_ex, lambda_em: meters
    * zernike_coeffs: waves RMS @ lambda_em (Noll indexing)
    """

    # Geometry
    H: int = 256
    W: int = 256
    dx: float = 135e-9

    # Illumination / detection optics
    lambda_ex: float = 525e-9
    NA_illum: float = 0.8
    lambda_em: float = 525e-9
    NA_det: float = 0.8
    eta: Optional[float] = None  # illumination frequency as fraction of incoherent cutoff

    # SIM pattern
    contrast: float = 0.9
    n_angles: int = 3
    n_phases: int = 3
    phase_jitter_std: float = 0.0

    # Noise / intensity scaling
    Iph: float = 5000.0
    background: float = 20.0
    add_poisson: bool = True

    # Object generation (random sparse)
    obj_seed: int = 0
    obj_density: float = 0.01
    obj_blur_sigma: float = 1.0

    # Aberrations (detection pupil)
    zernike_coeffs: Dict[int, float] = field(default_factory=dict)
    save_debug: bool = True

    # Phantom selection
    phantom: str = "microtubules"  # 'beads' (random), 'star', 'microtubules'

    # Star phantom
    star_spokes: int = 128
    star_radius: Optional[float] = None
    star_inner_radius: float = 0.0
    star_soft_edge: float = 0.0

    # Microtubules phantom
    mt_count: int = 60
    mt_length_um: float = 18.0
    mt_length_jitter_um: float = 8.0
    mt_width_nm: float = 70.0
    mt_persistence_rad: float = 0.15
    mt_step_px: float = 0.5
