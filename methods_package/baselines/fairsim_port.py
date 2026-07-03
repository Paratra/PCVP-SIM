"""Re-export shell — see :mod:`baselines.fairsim_port` for the actual implementation.

Kept thin so edits in the parent project's `baselines/` propagate without
manual sync. When publishing the standalone `sim_methods_package.zip`, run a
build step that inlines these shells with the current source.
"""
from baselines.fairsim_port import *  # noqa: F401,F403
from baselines import fairsim_port as _src
globals().update({k: v for k, v in vars(_src).items() if not k.startswith("__")})
del _src
