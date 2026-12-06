"""The judgment kernel depends on nothing optional.

Two claims in the README are load-bearing and neither is checkable by
reading the code:

    The judgment kernel calls no language model and touches no network.
    ... verifying without repairing never loads a solver.

Both are properties of the *import graph*, which drifts silently. One
convenience import of a helper that happens to live in ``runner`` or
``repair``, and a `pip install tripverify` user starts needing httpx or a
250 MB solver to check whether two activities overlap -- or, worse, the
no-network claim quietly becomes false while every test still passes.

These tests run a fresh interpreter with ``-I`` (isolated: no user site
packages, no ``PYTHONPATH``, no current directory on ``sys.path``) and
assert the optional dependencies are absent from ``sys.modules`` after the
kernel is imported. A subprocess is necessary: by the time this test module
is collected, the test suite has already imported everything, so an
in-process check would pass no matter what the kernel does.

The optional packages are deliberately *installed* in the dev environment,
so these tests fail if the kernel starts importing them. A test that only
passed because the dependency was missing would be worthless.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

#: Kernel modules a `pip install tripverify` user can import with no extras.
KERNEL_MODULES = [
    "tripverify",
    "tripverify.models",
    "tripverify.verdict",
    "tripverify.aggregate",
    "tripverify.hashing",
    "tripverify.providers",
    "tripverify.constraints.base",
    "tripverify.adapters",
    "tripverify.cli",
]

#: Packages that live behind an extra and must never be pulled in by the above.
OPTIONAL_PACKAGES = ["httpx", "ortools", "hypothesis", "pytest"]


def _import_check(modules: list[str], forbidden: list[str]) -> subprocess.CompletedProcess[str]:
    code = (
        "import sys\n"
        + "".join(f"import {m}\n" for m in modules)
        + f"loaded = [p for p in {forbidden!r} if p in sys.modules]\n"
        "print(','.join(loaded))\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_the_optional_packages_are_actually_installed() -> None:
    """Otherwise the tests below pass for the wrong reason.

    If ortools were missing from this environment, "ortools not in
    sys.modules" would hold however badly the kernel behaved. This test
    fails loudly in that case rather than letting the real checks turn
    into no-ops.
    """
    missing = []
    for package in OPTIONAL_PACKAGES:
        probe = subprocess.run(
            [sys.executable, "-I", "-c", f"import {package}"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if probe.returncode != 0:
            missing.append(package)
    assert not missing, (
        f"not installed: {missing}. The isolation tests below would pass "
        f"vacuously. Install the dev extra: pip install -e '.[dev]'"
    )


@pytest.mark.parametrize("module", KERNEL_MODULES)
def test_a_kernel_module_pulls_in_no_optional_dependency(module: str) -> None:
    result = _import_check([module], OPTIONAL_PACKAGES)
    assert result.returncode == 0, (
        f"importing {module} loaded {result.stdout.strip()}. The judgment "
        f"kernel must stay installable, and verifiable, with no extras."
    )


def test_the_whole_kernel_together_pulls_in_no_optional_dependency() -> None:
    # Importing them one at a time can hide an interaction: module A is
    # clean alone, module B is clean alone, and A+B triggers a lazy import
    # in a shared helper.
    result = _import_check(KERNEL_MODULES, OPTIONAL_PACKAGES)
    assert result.returncode == 0, (
        f"importing the kernel loaded {result.stdout.strip()}"
    )


def test_the_cli_can_verify_without_any_extra_installed() -> None:
    """Importing is not using. Run a real verification in isolation."""
    code = (
        "import sys, json, tempfile, os\n"
        "from tripverify.cli import main\n"
        "plan = {'days': 1, 'activities': ["
        "  {'poi_name': 'A', 'day': 1, 'start': '09:00', 'end': '11:00'},"
        "  {'poi_name': 'B', 'day': 1, 'start': '10:00', 'end': '12:00'}]}\n"
        "fd, path = tempfile.mkstemp(suffix='.json')\n"
        "os.write(fd, json.dumps(plan).encode()); os.close(fd)\n"
        "code = main(['verify', path, '--format', 'json'])\n"
        "os.unlink(path)\n"
        "loaded = [p for p in ['httpx', 'ortools'] if p in sys.modules]\n"
        "print(','.join(loaded))\n"
        "sys.exit(1 if loaded else 0)\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, (
        f"a verification run loaded {result.stdout.strip()}; stderr: {result.stderr[:400]}"
    )


def test_the_repair_layer_does_need_its_extra() -> None:
    """The converse, so the split is real rather than decorative.

    If `tripverify.repair.model` could be imported without ortools, the
    extra would be documentation rather than a boundary, and the tests
    above would be asserting something that costs nothing.
    """
    result = _import_check(["tripverify.repair.model"], ["ortools"])
    assert result.returncode == 1 and "ortools" in result.stdout, (
        "the repair layer is supposed to require the solver; if it does "
        "not, the kernel/solver split is not where the code thinks it is"
    )
