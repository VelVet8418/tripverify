"""tripverify - verdict semantics for travel itinerary constraint checking.

The judgment kernel is deterministic and calls no language model and no
network: the same plan under the same ruleset version always yields the same
verdicts. Data that is absent is reported as ``UNDECIDABLE`` rather than
being folded into pass or fail, so a plan cannot score well by omitting
information.
"""

__all__ = ["__version__"]

from importlib.metadata import PackageNotFoundError, version as _version

#: The installed distribution's version, read from package metadata.
#:
#: Derived rather than written out, because a literal here is a second source
#: of truth and the two drifted: this said ``0.1.0`` while ``pyproject.toml``
#: said ``0.2.0``, so the published 0.2.0 told every caller it was 0.1.0 while
#: ``tripverify --version``, which already read metadata, said otherwise. One
#: package, two answers.
#:
#: That matters beyond tidiness. ``ruleset_sha256`` takes a ``code_version``
#: component so a result can be traced to the code that produced it, and a
#: version that does not identify its code is the defect this library exists
#: to object to, in the one place nobody thinks to check.
try:
    __version__ = _version("tripverify")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "0.0.0+unknown"
