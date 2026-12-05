"""Constraint layer: pluggable checkers plus the ERROR isolation boundary.

Individual constraints live in sibling modules and are discovered through the
``tripverify.constraints`` entry point group; they are deliberately **not**
imported here, so that adding a constraint never means editing this file and a
broken plugin never breaks the import of the framework itself.
"""

from tripverify.constraints.base import (
    ENTRY_POINT_GROUP,
    Constraint,
    default_constraints,
    registry,
    run_constraint,
    verify_all,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "Constraint",
    "default_constraints",
    "registry",
    "run_constraint",
    "verify_all",
]
