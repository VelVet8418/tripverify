"""Minimal-edit repair: the smallest change that makes a broken plan verify.

A layer strictly above the judgment kernel. The kernel never imports it, and
verifying without repairing never loads a solver -- ``ortools`` lives in the
``repair`` extra (``pip install "tripverify[repair]"``) for the same reason
``httpx`` lives in ``runner``.

Repair is a minimum weighted **MCS** (minimal correction set). The hard
constraints are the plan's feasibility requirements; the soft constraints say
"keep this field as the traveller wrote it"; the cheapest soft set you must
break *is* the minimal edit. One solve yields the repair, and on infeasibility
the conflict core explains why no edit set exists.

**Unknown input is excluded from the model and reported, never defaulted.**
An activity with no ``start`` cannot be placed; an activity with no ``cost``
makes the budget unknowable. The kernel answers those with ``UNDECIDABLE``;
this layer's counterpart is to leave them out and say which ones and why.
Assuming a missing price is zero would be the same defect in a new place.

**Nothing is re-exported here.** Import from the concrete module instead
(``from tripverify.repair.solve import repair``).
"""
