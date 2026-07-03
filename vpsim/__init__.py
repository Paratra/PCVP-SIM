"""VP-SIM: Variable-Projection Parameter Estimation for Structured Illumination Microscopy.

Package layout
--------------
- ``vpsim.forward``           Forward model (Gustafsson 2D-SIM + Poisson/Gaussian noise).
- ``vpsim.fft_utils``         Centered FFT, pupils, OTF helpers.
- ``vpsim.phantoms``          Synthetic objects (star, microtubules, random).
- ``vpsim.recon``             Band demodulation and Wiener reconstruction primitives.
- ``vpsim.vp_estimator``      Legacy VP-SIM (variable-projection) wave-vector estimator.
                              Currently disabled at the dispatcher; kept for internal
                              use (it provides the building blocks ``_corr2c``,
                              ``_blur3x3_wrap``, ``_weights_v3``, etc. consumed by
                              ``vp_estimator_ev``).
- ``vpsim.vp_estimator_ev``   EVP-SIM estimator family.  ``objective="free_coherence"``
                              is exposed under the active registry key ``pcvp``
                              (see :mod:`baselines.api`); the ``phys_coherence`` and
                              ``phys_evidence`` modes remain implemented here but
                              are currently disabled at the dispatcher.
- ``vpsim.hifi_reconstruction``  HiFi-SIM (Wen et al. 2021) Python port for super-
                              resolution image assembly.
- ``vpsim.cora_recon``        Complex-ratio Wiener fusion (CORA-Recon) for SR assembly.
- ``vpsim.phase_mod``         Common phase/modulation VP-regression used by competing methods.
- ``vpsim.metrics``           Reconstruction quality metrics (SSIM, FRC, etc.).
- ``vpsim.types_cfg``         Dataclasses for simulation parameters.
- ``vpsim.io_utils``          TIFF I/O helpers.

The currently active parameter-estimation entry points are exposed via
:mod:`baselines.api`.  Active keys:

* Sub-pixel ``q`` estimators: ``pca``, ``cor``, ``flexsim``, ``fairsim``,
  ``pcvp``.
* Integer-pixel / phase estimators (used for SIM phase accuracy comparison;
  their ``q`` is integer only): ``pop``, ``acr``, ``irt``.

Direct use of :func:`vpsim.vp_estimator.estimate_q_vp` and
:func:`vpsim.vp_estimator_ev.estimate_q_vp_ev` is supported for internal
experimentation but bypasses the registry's "disabled" guard.
"""

from .vp_estimator import (
    VPQCEstimate,
    estimate_q_vp,
    estimate_q_vp_single_dir,
    estimate_q_initial_peak,
)

from .forward import simulate_stack
from .types_cfg import SimParams

__version__ = "0.4.0"

__all__ = [
    "VPQCEstimate",
    "estimate_q_vp",
    "estimate_q_vp_single_dir",
    "estimate_q_initial_peak",
    "simulate_stack",
    "SimParams",
]
