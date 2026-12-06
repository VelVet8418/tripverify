"""The package must have exactly one version, and be able to say which.

`__init__.py` hard-coded `__version__ = "0.1.0"` while `pyproject.toml` said
`0.2.0`. The published 0.2.0 therefore told every caller it was 0.1.0, while
`tripverify --version` -- which reads installed metadata -- said 0.2.0. One
package, two answers.

That is not cosmetic here. `ruleset_sha256` takes a `code_version`
component precisely so a result can be traced to the code that produced it,
and the README asks anyone reporting results to record the version. An
identifier that does not identify is the defect this library exists to
object to, in the one place nobody thinks to check.

Two sources of truth diverge; the only durable fix is to have one.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from importlib.metadata import version
from pathlib import Path

import tripverify


def _declared_version() -> str:
    """The version in pyproject.toml, which the build and the tag both use."""
    root = Path(__file__).resolve().parent.parent
    data = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return str(data["project"]["version"])


def test_the_module_attribute_matches_installed_metadata() -> None:
    assert tripverify.__version__ == version("tripverify")


def test_the_module_attribute_matches_pyproject() -> None:
    # Catches the case the test above cannot: an editable install whose
    # metadata is stale alongside a source tree that has moved on.
    assert tripverify.__version__ == _declared_version()


def test_the_cli_reports_the_same_version() -> None:
    result = subprocess.run(
        [sys.executable, "-I", "-m", "tripverify.cli", "--version"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout + result.stderr
    assert tripverify.__version__ in output, output


def test_the_version_is_not_a_literal_in_the_source() -> None:
    """A literal is how the two drifted apart; it must not come back.

    Deriving from metadata means a release can only be wrong if the build
    itself is, rather than whenever someone bumps one file and forgets the
    other.
    """
    root = Path(__file__).resolve().parent.parent
    source = (root / "src" / "tripverify" / "__init__.py").read_text(encoding="utf-8")
    assert "importlib.metadata" in source, "the version must come from metadata"
    # A sentinel for an uninstalled source tree is fine and does not claim to
    # be a release; a release-shaped number is the thing that drifts.
    literals = re.findall(r'__version__\s*=\s*"(\d+\.\d+\.\d+)"', source)
    assert literals == [], (
        f"release-shaped version literal(s) in __init__.py: {literals}. "
        f"Two sources of truth is how 0.1.0 and 0.2.0 drifted apart."
    )
