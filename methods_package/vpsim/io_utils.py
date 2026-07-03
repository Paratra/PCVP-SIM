"""Re-export shell — see :mod:`vpsim.io_utils` for the actual implementation.

Kept thin so edits in the parent project's `vpsim/` propagate without manual
sync. When publishing the standalone `sim_methods_package.zip`, run a build
step that inlines these shells with the current source.
"""
from vpsim.io_utils import *  # noqa: F401,F403
from vpsim import io_utils as _src
globals().update({k: v for k, v in vars(_src).items() if not k.startswith("__")})
del _src
