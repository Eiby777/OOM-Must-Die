"""Backward-compat shim — re-exports from divineimage.models.window.

All window operations are model-agnostic.  New code should import from
divineimage.models.window directly.
"""

from divineimage.models.window import *  # noqa: F401, F403
