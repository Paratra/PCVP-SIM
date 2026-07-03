"""Re-export shell — see :mod:`vpsim.phase_mod` for the actual implementation.

Kept thin so edits in the parent project's `vpsim/` propagate without manual
sync. When publishing the standalone `sim_methods_package.zip`, run a build
step that inlines these shells with the current source.
"""
from vpsim.phase_mod import *  # noqa: F401,F403
from vpsim import phase_mod as _src
globals().update({k: v for k, v in vars(_src).items() if not k.startswith("__")})
del _src
