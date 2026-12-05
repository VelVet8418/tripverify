# tripverify

**Travel itinerary constraint checking with an honest verdict space.**

When a checker cannot tell whether a constraint holds, it says so. It does not
quietly round the answer up to *pass* or down to *fail*.

[![CI](https://github.com/VelVet8418/tripverify/actions/workflows/ci.yml/badge.svg)](https://github.com/VelVet8418/tripverify/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/tripverify.svg)](https://pypi.org/project/tripverify/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)

---

## 30 seconds

```bash
pip install tripverify
```

```python
from decimal import Decimal
from datetime import time
from tripverify.models import Plan, Activity, Money
from tripverify.constraints.base import verify_all

plan = Plan(
    days=1,
    budget=Money(amount=Decimal("300")),
    activities=[
        Activity(poi_name="Gulangyu Islet", day=1,
                 start=time(9, 0), end=time(12, 0),
                 cost=Money(amount=Decimal("35"))),
        Activity(poi_name="Nanputuo Temple", day=1,
                 start=time(11, 0), end=time(13, 0)),
    ],
)

for v in verify_all(plan):
    print(f"{v.state:<16} {v.constraint_id}")
```

```
UNDECIDABLE      budget_total
SATISFIED        logical_consistency
VIOLATED         temporal_consistency
UNDECIDABLE      transit_feasibility
```

Three different answers, and only one of them is "no".

- **`VIOLATED`** — 09:00–12:00 and 11:00–13:00 overlap. You cannot be in two
  places at once. This is a real defect in the plan.
- **`UNDECIDABLE`** (budget) — the temple has no price. The known 35 is under
  300, so the total *might* fit, or might not. Nobody knows.
- **`UNDECIDABLE`** (transit) — no routing provider is configured, so no
  travel time exists for any leg.

Every other itinerary checker we are aware of has to pick *pass* or *fail* for
those last two. Both choices are wrong, and each is wrong in a way that
corrupts whatever you measure with it.

## Why that matters

A checker that treats missing data as **pass** rewards saying less. The authors
of one travel benchmark found this in their own scorer and wrote it down:

> *"The dimension rewarded withholding information."*

They measured it: deleting the `arrival_time` field moved a model's score from
0.447 up to **0.483**. Omission paid.

A checker that treats missing data as **fail** has the opposite bug: it charges
the model for the harness's own gaps. We found both patterns live in published
benchmarks, pointing in opposite directions.

The fix is not better defaults. It is admitting that a boolean has no room for
"I don't know".

## The five states

| State | Meaning |
|---|---|
| `SATISFIED` | Evidence shows the constraint holds |
| `VIOLATED` | Evidence shows it is broken |
| `UNDECIDABLE` | The data needed to decide is missing |
| `NOT_APPLICABLE` | The constraint does not apply to this plan |
| `ERROR` | The checker itself failed |

`ERROR` is deliberately separate from `UNDECIDABLE`. "The world has no opening
hours for this museum" and "my parser crashed" are different problems with
different owners, and collapsing them hides bugs inside what looks like a data
gap.

**`UNDECIDABLE` is never silently folded.** Aggregate scores are reported under
all three conventions at once, because which one you pick changes the answer:

```
strict            0.6667   (UNDECIDABLE counts as failure)
lenient           1.0000   (UNDECIDABLE counts as pass)
scoped            1.0000   (UNDECIDABLE excluded from denominator)
```

If a leaderboard reports one number without saying which convention it used,
that number is not comparable to anything.

## Command line

```bash
tripverify verify plan.json
tripverify verify plan.json --format json --constraints budget_total,temporal_consistency
```

Formats are auto-detected; ChinaTravel and TravelPlanner plans are converted
on the way in, and any field that has no canonical home is listed rather than
dropped in silence.

Exit codes: `0` clean, `1` something was violated, `2` the run itself was not
valid (too many `ERROR`s to trust), `64` bad usage.

## Design rules

- **The judgment kernel calls no language model and touches no network.** Same
  plan, same ruleset version, same verdicts — always. A verifier you cannot
  reproduce is not a verifier.
- **Every verdict carries its evidence**: which activities, which sources, what
  each source said, and why that led here. When two sources disagree, both
  values are reported and neither is silently preferred.
- **Missing data has exactly one legal route** into a verdict: a provider
  returning `NoData`. A provider that raises is a bug, and is reported as one.
- **Reproducibility is hashed over five components**, including the OSM extract
  and OSRM build parameters. Leave those out and two machines can produce
  different travel times under the same hash.

## Status

Early. The core verdict semantics, the constraint kernel, format adapters and
the CLI are implemented and tested; the solver-based repair layer, the Xiamen
fixture and the MCP server are not yet.

Issues and PRs welcome — especially disagreements about where a verdict
boundary should sit. Those are the interesting bugs.

## License

Apache-2.0
