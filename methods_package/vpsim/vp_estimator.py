"""Re-export shell — see :mod:`vpsim.vp_estimator` for the actual implementation.

Kept thin so edits in the parent project's `vpsim/` propagate without manual
sync. When publishing the standalone `sim_methods_package.zip`, run a build
step that inlines these shells with the current source.
"""
from vpsim.vp_estimator import *  # noqa: F401,F403
from vpsim import vp_estimator as _src
globals().update({k: v for k, v in vars(_src).items() if not k.startswith("__")})
del _src
