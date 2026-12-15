"""Public model API with on-demand imports.

Importing this namespace keeps numerical dependencies and individual model
modules deferred until one of their public symbols is accessed.
"""

from __future__ import annotations

from mirt._api_registry import MODELS_EXPORTS as _MODELS_EXPORTS
from mirt._api_registry import lazy_namespace

_LAZY_IMPORTS = dict(_MODELS_EXPORTS)

__all__ = list(_LAZY_IMPORTS)

__getattr__, __dir__ = lazy_namespace(__name__, globals(), _LAZY_IMPORTS, __all__)
