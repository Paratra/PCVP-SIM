"""Re-export shell — see :mod:`baselines.subpixel_refine` for the actual implementation.

Kept thin so edits in the parent project's `baselines/` propagate without
manual sync. When publishing the standalone `sim_methods_package.zip`, run a
build step that inlines these shells with the current source.
"""
from baselines.subpixel_refine import *  # noqa: F401,F403
from baselines import subpixel_refine as _src
globals().update({k: v for k, v in vars(_src).items() if not k.startswith("__")})
del _src
