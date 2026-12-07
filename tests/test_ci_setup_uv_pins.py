"""Dependabot must not leave astral-sh/setup-uv pins diverged under .github/.

After CI moved onto `.github/actions/setup-python`, Dependabot kept bumping
`setup-uv` only in `security.yml` while the shared composite action stayed on
an older SHA (v10.1.0 vs v10.4.x). These checks require every pin site to
agree so a one-sided bump fails CI until the composite action is updated too.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GITHUB = ROOT / ".github"

SETUP_UV_USE = re.compile(
    r"^\s*(?:-\s*)?uses:\s*astral-sh/setup-uv@(?P<sha>[0-9a-f]{40})"
    r"(?:\s*#\s*(?P<label>\S+))?\s*$",
    re.MULTILINE,
)
UV_VERSION = re.compile(
    r"^\s*(?:-\s*)?uses:\s*astral-sh/setup-uv@[0-9a-f]{40}.*\n"
    r"(?:^\s+.*\n)*?"
    r'^\s+version:\s*"(?P<version>[^"]+)"\s*$',
    re.MULTILINE,
)


def setup_uv_pins(root: Path) -> list[tuple[str, str, str | None]]:
    """Return (relative path, commit SHA, optional version comment) pins."""
    pins: list[tuple[str, str, str | None]] = []
    github = root / ".github"
    for path in sorted(github.rglob("*")):
        if path.suffix not in {".yml", ".yaml"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(root).as_posix()
        for match in SETUP_UV_USE.finditer(text):
            pins.append((relative, match.group("sha"), match.group("label")))
    return pins


def setup_uv_versions(root: Path) -> list[tuple[str, str]]:
    """Return (relative path, uv version) pairs from setup-uv steps."""
    versions: list[tuple[str, str]] = []
    github = root / ".github"
    for path in sorted(github.rglob("*")):
        if path.suffix not in {".yml", ".yaml"} or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        relative = path.relative_to(root).as_posix()
        for match in UV_VERSION.finditer(text):
            versions.append((relative, match.group("version")))
    return versions


def require_unique_setup_uv_pins(root: Path) -> tuple[str, str]:
    """Fail when setup-uv action SHAs or uv versions diverge under .github/."""
    pins = setup_uv_pins(root)
    if not pins:
        raise ValueError("Expected at least one astral-sh/setup-uv pin under .github/")
    shas = {sha for _, sha, _ in pins}
    if len(shas) != 1:
        details = ", ".join(f"{path}@{sha[:12]}" for path, sha, _ in pins)
        raise ValueError(
            "astral-sh/setup-uv is pinned to multiple revisions under .github/: "
            f"{details}. Update .github/actions/setup-python/action.yml and every "
            "workflow that installs uv to the same commit SHA and version comment."
        )
    versions = setup_uv_versions(root)
    if not versions:
        raise ValueError("Expected setup-uv steps to set version: under .github/")
    uv_versions = {version for _, version in versions}
    if len(uv_versions) != 1:
        details = ", ".join(f"{path}={version}" for path, version in versions)
        raise ValueError(
            "setup-uv installs multiple uv versions under .github/: "
            f"{details}. Keep the version: input identical at every pin site "
            "(and in CONTRIBUTING.md when that document names the CI uv version)."
        )
    sha = next(iter(shas))
    version = next(iter(uv_versions))
    return sha, version


def test_repository_setup_uv_pins_are_unique() -> None:
    sha, version = require_unique_setup_uv_pins(ROOT)
    assert len(sha) == 40
    assert version.count(".") >= 2


def test_diverged_setup_uv_pins_reproduce_the_dependabot_drift(tmp_path: Path) -> None:
    """Reproduce the composite-vs-security drift Dependabot kept reopening."""
    github = tmp_path / ".github"
    action = github / "actions" / "setup-python"
    workflows = github / "workflows"
    action.mkdir(parents=True)
    workflows.mkdir(parents=True)
    (action / "action.yml").write_text(
        "runs:\n"
        "  using: composite\n"
        "  steps:\n"
        "    - uses: astral-sh/setup-uv@"
        "bec219d24cd3e171d82865faccec33120bb574f4 # v10.1.0\n"
        '      with:\n        version: "0.12.7"\n',
        encoding="utf-8",
    )
    (workflows / "security.yml").write_text(
        "jobs:\n  python-audit:\n    steps:\n"
        "      - uses: astral-sh/setup-uv@"
        "1db35dd8eee11c5894872e0b383ae6c406cf738d # v10.4.0\n"
        '        with:\n          version: "0.12.7"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="multiple revisions"):
        require_unique_setup_uv_pins(tmp_path)


def test_diverged_uv_cli_versions_are_rejected(tmp_path: Path) -> None:
    github = tmp_path / ".github" / "workflows"
    github.mkdir(parents=True)
    (github / "a.yml").write_text(
        "- uses: astral-sh/setup-uv@"
        "36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2\n"
        '  with:\n    version: "0.12.7"\n',
        encoding="utf-8",
    )
    (github / "b.yml").write_text(
        "- uses: astral-sh/setup-uv@"
        "36300bab3f61b84e19f32b6bd26b7897f3c7e951 # v10.4.2\n"
        '  with:\n    version: "0.13.0"\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="multiple uv versions"):
        require_unique_setup_uv_pins(tmp_path)
