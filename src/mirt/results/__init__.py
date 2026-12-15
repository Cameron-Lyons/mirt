"""Public result containers with deferred implementation imports."""

from __future__ import annotations

from mirt._api_registry import lazy_namespace

_LAZY_IMPORTS = {
    "AbilityPosteriorResult": (
        "mirt.results.ability_posterior",
        "AbilityPosteriorResult",
    ),
    "FitResult": ("mirt.results.fit_result", "FitResult"),
    "ScoreResult": ("mirt.results.score_result", "ScoreResult"),
}

__all__ = list(_LAZY_IMPORTS)

__getattr__, __dir__ = lazy_namespace(__name__, globals(), _LAZY_IMPORTS, __all__)
