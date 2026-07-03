"""Pytest shared fixtures and path setup.

Adds the repository root to ``sys.path`` so the tests work even when the
project has not been ``pip install -e .``'d yet.
"""
from __future__ import annotations

import os
import sys

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, os.pardir))
if _root not in sys.path:
    sys.path.insert(0, _root)
