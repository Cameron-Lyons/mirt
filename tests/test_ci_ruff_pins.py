"""Keep the pre-commit Ruff hook on the same release as the locked installer package.

`uv.lock` tracks the Ruff version CI and `make lint` run through the `dev`
extra, while `.pre-commit-config.yaml` pins `astral-sh/ruff-pre-commit`
separately. Those pins drifted before (hook v0.8.6 while the lock already
had 0.14.10), so local hooks and CI could disagree. These checks require the
hook `rev` to match the locked `ruff` package version.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

PRECOMMIT_RUFF = re.compile(
    r"repo:\s*https://github\.com/astral-sh/ruff-pre-commit\s*\n"
    r"\s+rev:\s*v(?P<version>\d+\.\d+\.\d+)\s*$",
    re.MULTILINE,
)
LOCKED_RUFF = re.compile(
    r'^name = "ruff"\nversion = "(?P<version>\d+\.\d+\.\d+)"\s*$',
    re.MULTILINE,
)


def precommit_ruff_version(root: Path) -> str:
    text = (root / ".pre-commit-config.yaml").read_text(encoding="utf-8")
    match = PRECOMMIT_RUFF.search(text)
    if match is None:
        raise ValueError(
            "Expected astral-sh/ruff-pre-commit with a vMAJOR.MINOR.PATCH rev "
            "in .pre-commit-config.yaml"
        )
    return match.group("version")


def locked_ruff_version(root: Path) -> str:
    text = (root / "uv.lock").read_text(encoding="utf-8")
    match = LOCKED_RUFF.search(text)
    if match is None:
        raise ValueError('Expected a top-level name = "ruff" package in uv.lock')
    return match.group("version")


def require_matching_ruff_pins(root: Path) -> str:
    """Fail when the pre-commit Ruff hook and uv.lock select different releases."""
    hook = precommit_ruff_version(root)
    locked = locked_ruff_version(root)
    if hook != locked:
        raise ValueError(
            "Ruff versions disagree between .pre-commit-config.yaml "
            f"(rev: v{hook}) and uv.lock ({locked}). Set the ruff-pre-commit "
            "rev to v"
            f"{locked} (or refresh uv.lock) so local hooks match CI."
        )
    return locked


def test_repository_precommit_ruff_matches_uv_lock() -> None:
    version = require_matching_ruff_pins(ROOT)
    assert version.count(".") == 2


def test_stale_precommit_ruff_reproduces_the_historical_drift(
    tmp_path: Path,
) -> None:
    """Reproduce hook v0.8.6 vs locked 0.14.10 before the pins were aligned."""
    (tmp_path / ".pre-commit-config.yaml").write_text(
        "repos:\n"
        "  - repo: https://github.com/astral-sh/ruff-pre-commit\n"
        "    rev: v0.8.6\n"
        "    hooks:\n"
        "      - id: ruff\n",
        encoding="utf-8",
    )
    (tmp_path / "uv.lock").write_text(
        'version = 1\n\n[[package]]\nname = "ruff"\nversion = "0.14.10"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Ruff versions disagree"):
        require_matching_ruff_pins(tmp_path)
