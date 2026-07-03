"""Re-export shell — see :mod:`vpsim.__init__` for the actual implementation.

Kept thin so edits in the parent project's `vpsim/` propagate without manual
sync. When publishing the standalone `sim_methods_package.zip`, run a build
step that inlines these shells with the current source.
"""
from vpsim.__init__ import *  # noqa: F401,F403
from vpsim import __init__ as _src
globals().update({k: v for k, v in vars(_src).items() if not k.startswith("__")})
del _src
