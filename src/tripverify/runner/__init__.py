"""Thin runner: drive model generations through the frozen ``scaffold-v1``.

Deliberately not a general-purpose harness. Its job is to produce the
generations this project's experiments consume, resumably, and to keep the
harness's own failures from being charged to the model under test.

This package is importable only with the ``runner`` extra installed
(``pip install "tripverify[runner]"``), because it needs an HTTP client. The
judgment kernel must never acquire a network dependency, so nothing in
``tripverify.constraints`` or ``tripverify.verdict`` may import from here.

**Nothing is re-exported from this module.** Import from the concrete module
instead (``from tripverify.runner.outcome import Outcome``). A re-export hub
would make every change here, and concurrent work would collide on it.
"""
