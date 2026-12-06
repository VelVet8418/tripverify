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

## Running a batch

Generating plans is a separate concern from judging them, and the split is
deliberate: the judgment kernel must never acquire a network dependency, so
the model-calling half lives behind an extra.

```bash
pip install "tripverify[runner]"
tripverify run tasks.jsonl --models models.json --ledger out.jsonl -k 3
```

The runner exists because a benchmark run is tens of thousands of calls over
several days, and the two ways that goes wrong are both silent:

- **A crash mid-run.** Every generation is keyed on
  `(scaffold_version, task_id, model_id, prompt_hash, k_index)` and appended
  to a JSONL ledger. Rerunning the same command resumes; a ledger whose last
  line was cut in half by the crash loses that line and nothing else.
- **A gateway failing on your behalf.** Outcomes are `OK` / `PARSE_FAIL` /
  `REFUSED` / `TRANSPORT_FAIL`, and the last one is **not** treated as done.
  A 503 is the harness's failure, not the model's: counting it as complete
  would drop that item from the experiment while the denominator still
  counted it. Rates attributed to a model exclude it; a separate
  `transport_fail_rate` reports the run's own health.

The prompt protocol is frozen as `scaffold-v1` — single turn, no tools, forced
JSON, temperature 0.7, one parse retry, 8192 output tokens, extended thinking
off — and shipped with the package. Changing any of it ships as `scaffold-v2`
and reruns, because a score produced under a silently edited protocol is not
comparable to one that came before it.

## Fixing a plan

Knowing a plan is broken is less useful than knowing the smallest change that
would fix it. That lives behind its own extra, for the same reason the runner
does: the judgment kernel must not acquire a solver.

```bash
pip install "tripverify[repair]"
tripverify repair plan.json
```

```
result: 1 edit, total cost 60 (proven minimal: no cheaper repair exists under these weights)

edits:
  SHIFT_TIME     Nanputuo Temple [#1]  10:00 -> 11:00   cost 60
```

Repair is a **minimum weighted correction set**. The hard constraints are the
plan's feasibility requirements; the soft ones say "keep this as the traveller
wrote it"; the cheapest soft set you have to break *is* the minimal edit. One
solve gives the repair, and when no repair exists, the same machinery says
which requirements cannot hold together:

```
$ tripverify repair impossible.json
result: INFEASIBLE -- no set of edits satisfies every requirement. A conflict
core is printed instead of a repair.

conflict core (1 item): this cannot be met by any set of edits.
  Proven minimal: every item below is necessary. Changing any one of them
  removes the conflict.
  Requirements they cannot all meet (1):
    - The total cost must stay within the budget of -6.02 CNY
exit code: 1
```

Three things it will not do:

- **Invent what it does not know.** An activity with no start time cannot be
  placed and an unknown price makes a total unknowable. Those are reported in
  a block you cannot miss, and the result explicitly makes no claim about
  them. They are this layer's `UNDECIDABLE`.
- **Call a guess minimal.** `proven_minimal` is true only when the solver
  proved optimality. A repair found before a timeout is a repair that works,
  not the smallest one, and it says so.
- **Replan.** It shifts times, moves days and drops stops. It never renames a
  stop or adds one — substituting a different POI is a new itinerary, not a
  repair of yours.

We do **not** claim repair is cheaper than replanning; Nebel and Koehler
showed that conservative plan modification is as hard as planning, and harder
in places. The argument for it is *plan stability* (Fox et al., ICAPS-06): you
asked for your itinerary with the fewest cuts, not for an optimal one.

Start times are quantised to 15 minutes by default. That is measured, not
assumed: on a 20-activity plan a minute-level grid took 6550 ms and a
15-minute grid 286 ms, **reaching the identical optimum**. The weights
(shift 1/minute, change day 120, drop 240) are not measured — they are a guess
at a human preference, the CLI labels them as such, and any result you publish
should say which weights produced it.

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

Early. Implemented and tested: the verdict semantics, the constraint kernel,
format adapters, the verify CLI, the batch runner, and the repair layer. Not
yet: the Xiamen opening-hours fixture, routing providers, and the MCP server.

Until the fixture exists there is no opening-hours checker, which is worth
stating plainly because we were caught by it ourselves: twelve
model-generated Xiamen itineraries all verified clean, and three of them put
an island visit after the last ferry. Nothing in the output hinted that
opening hours had never been looked at. `verify_all(plan, expected=[...])`
now reports a constraint you asked for and did not get as `UNDECIDABLE`, so
the gap is visible rather than silent — but the checker itself is still
missing.

Issues and PRs welcome — especially disagreements about where a verdict
boundary should sit. Those are the interesting bugs.

## License

Apache-2.0
