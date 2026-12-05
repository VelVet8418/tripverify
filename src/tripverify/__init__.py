"""tripverify - verdict semantics for travel itinerary constraint checking.

The judgment kernel is deterministic and calls no language model and no
network: the same plan under the same ruleset version always yields the same
verdicts. Data that is absent is reported as ``UNDECIDABLE`` rather than
being folded into pass or fail, so a plan cannot score well by omitting
information.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
