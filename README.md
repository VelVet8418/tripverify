# tripverify

**English** | [简体中文](README.zh-CN.md)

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
NOT_APPLICABLE   budget_conformance
UNDECIDABLE      budget_total
SATISFIED        logical_consistency
UNDECIDABLE      opening_hours
VIOLATED         temporal_consistency
UNDECIDABLE      transit_feasibility
```

Four different answers, and only one of them is "no".

- **`VIOLATED`** — 09:00–12:00 and 11:00–13:00 overlap. You cannot be in two
  places at once. This is a real defect in the plan.
- **`UNDECIDABLE`** (budget) — the temple has no price. The known 35 is under
  300, so the total *might* fit, or might not. Nobody knows.
- **`UNDECIDABLE`** (opening hours, transit) — no `poi` table and no routing
  provider are configured, so no opening window and no travel time exist to
  compare against.
- **`NOT_APPLICABLE`** (`budget_conformance`) — that check compares spending
  with a limit the *query* imposed, and none was passed in. The plan's own
  `budget` is `budget_total`'s business.

Every other itinerary checker we are aware of has to pick *pass* or *fail* for
the three `UNDECIDABLE` lines. Both choices are wrong, and each is wrong in a way that
corrupts whatever you measure with it.

## Feature index

| Capability | CLI | Python entry point | Module |
|---|---|---|---|
| Verify one plan, report verdicts and all three conventions | `tripverify verify PLAN.json` | `verify_all(plan, providers, constraints, expected)` | `tripverify.constraints.base` |
| Five-state verdicts and the evidence tuple | — | `VerdictState`, `Verdict`, `Evidence`, `Report` | `tripverify.verdict` |
| Three-convention aggregation, decidability and error rates | (always printed by `verify`) | `aggregate(report)` | `tripverify.aggregate` |
| Per-checker fault isolation into `ERROR` | — | `run_constraint(constraint, plan, providers)` | `tripverify.constraints.base` |
| Constraint discovery via entry points (cached) | `--constraints a,b` | `registry()`, `default_constraints()`, `clear_registry_cache()` | `tripverify.constraints.base` |
| Input format conversion, with unmapped fields listed | `--adapter auto\|canonical\|chinatravel\|travelplanner` | `ADAPTERS`, `get_adapter(name)` — foreign formats only; `auto` and `canonical` are resolved by the CLI and are not keys | `tripverify.adapters` |
| External facts, and the one legal route to `UNDECIDABLE` | — | `Provider`, `ProviderValue`, `NoData` | `tripverify.providers` |
| Ruleset hash over five components | `--fixture-id`, `--osm-extract`, `--osrm-params` | `ruleset_sha256(...)`, `HASH_FIELD_ORDER` | `tripverify.hashing` |
| Batch generation into a resumable ledger | `tripverify run TASKS.jsonl --models M.json --ledger OUT.jsonl` | `run_batch(...)` | `tripverify.runner.driver` |
| Frozen prompt protocol and idempotency key | — | `SCAFFOLD_VERSION`, `render_prompt`, `cache_key` | `tripverify.runner.scaffold` |
| Minimum-edit repair, or the conflict core when none exists | `tripverify repair PLAN.json` | `repair(plan, weights, max_seconds, seed)` | `tripverify.repair.solve` |
| What each edit costs | `--weights W.json` | `EditWeights` | `tripverify.repair.weights` |

Constraints registered in the `tripverify.constraints` entry point group:

| `constraint_id` | What it judges | Module |
|---|---|---|
| `budget_total` | Total declared spending against the declared budget, with a lower-bound ruling from partial prices | `tripverify.constraints.budget` |
| `temporal_consistency` | Per-activity window validity (including bounded cross-midnight) and pairwise overlap on a trip-relative minute axis | `tripverify.constraints.temporal` |
| `transit_feasibility` | Travel time for each adjacent leg against the idle time left, from the `routing` provider only | `tripverify.constraints.transit` |
| `logical_consistency` | Bilocation: two activities claiming the identical interval on the same day | `tripverify.constraints.structural` |
| `required_poi` | Literal presence of explicitly named POIs; takes a `names` argument, so it is not instantiable from a bare entry point and must be passed to `verify_all` | `tripverify.constraints.structural` |
| `opening_hours` | Each visit against the POI's published window, from the `poi` provider only; cross-midnight on both sides; a `00:00`–`00:00` window is `UNDECIDABLE` because "open all day" and "hours unrecorded" are the same six characters | `tripverify.constraints.hours` |
| `budget_conformance` | Total spending against a limit the *query* imposed; the plan's own `budget` field is never consulted | `tripverify.constraints.budget` |

Optional extras, and what each pulls in:

| Extra | Install | Pulls in | For |
|---|---|---|---|
| `runner` | `pip install "tripverify[runner]"` | `httpx>=0.27` | `tripverify run`, i.e. `tripverify.runner` |
| `repair` | `pip install "tripverify[repair]"` | `ortools>=9.15` | `tripverify repair`, i.e. `tripverify.repair` |
| `dev` | `pip install "tripverify[dev]"` | `pytest`, `pytest-asyncio`, `hypothesis`, `mypy`, plus `httpx` and `ortools` | running the test suite and the type check |

The base install depends on `pydantic` alone. `httpx` and `ortools` are kept
out of it deliberately: "the judgment kernel calls no language model and
touches no network" is a load-bearing claim, and a test enforces it
mechanically.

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

How one constraint arrives at one of them:

```mermaid
flowchart TD
    CHK["Constraint.check(plan, providers)"]
    CHK --> RAISE{"raised, or returned<br/>a non-Verdict?"}
    RAISE -->|yes| ERR["ERROR"]
    RAISE -->|no| APPLY{"applies to<br/>this plan?"}
    APPLY -->|no| NA["NOT_APPLICABLE"]
    APPLY -->|yes| MAL{"data stated but<br/>malformed?"}
    MAL -->|yes| ERR
    MAL -->|no| DATA{"every needed<br/>fact available?"}
    DATA -->|no| BOUND{"partial evidence<br/>already decisive?"}
    BOUND -->|yes| VIO["VIOLATED"]
    BOUND -->|no| UND["UNDECIDABLE"]
    DATA -->|yes| HOLD{"property<br/>holds?"}
    HOLD -->|yes| SAT["SATISFIED"]
    HOLD -->|no| VIO
```

Two branches in that diagram are the ones worth arguing about.

**"Data stated but malformed" is `ERROR`, not `UNDECIDABLE`.** A budget of
`NaN`, or costs in a currency the budget is not denominated in, are not facts
nobody supplied — the plan asserted them, and they cannot be compared. Parking
that in `UNDECIDABLE` would let the scoped convention drop it from the
denominator entirely.

**"Partial evidence already decisive" is why `VIOLATED` outranks
`UNDECIDABLE`.** Costs are non-negative (a negative cost breaks that premise,
and is reported as `ERROR` rather than reasoned around), so the sum of the *known* prices is a
lower bound on the true total: once that bound alone exceeds the limit, no
price for the unpriced items brings the plan back under budget. The mirror
inference is unsound — a known subtotal under the limit proves nothing — so
that case stays `UNDECIDABLE` instead of being flattered into `SATISFIED`.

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

### Two granularities

The three conventions above count one judgement per constraint. That cannot
tell a plan that visits one museum after closing from a plan that does it
eight times out of fifteen: both are a single `VIOLATED`. So the report also
counts one judgement per *activity*:

```
element level (one judgement per activity, activity-scope constraints only):
  counts            14 satisfied, 1 violated, 0 undecidable
  strict            0.9333
```

Only constraints that judge activity by activity can be counted this way, and
each one says so in its class: `scope = "activity"` for `opening_hours`,
`logical_consistency`, `temporal_consistency` and `transit_feasibility`;
`scope = "plan"` for the budget checks and `required_poi`, where there is no
per-activity pass or fail. An activity-scope verdict lists every judged
activity with its own state in `evidence.element_states`, and the kernel
rejects as `ERROR` any verdict whose breakdown does not fold back to its own
state. The count is a property of the checker's declaration, never a guess
made by whoever aggregates the results.

The unit is the activity throughout. Three mutually overlapping visits count
three, not three overlapping pairs; a transit leg that is too short marks both
of its ends. What cannot be counted per activity is listed under
`not counted` instead of disappearing from the denominator.

**Use the counts, not the rates, to compare two itineraries.** An element-level
rate divides by the number of activities the itinerary itself chose, so adding
four harmless stops dilutes one real mistake: three plans that each break
exactly one opening time scored 0.9778, 0.9804 and 0.9825 purely in order of
length. The rate answers "how much of *this* plan holds up", which is a fair
question about one plan and a rigged one across plans. `satisfied`, `violated`
and `undecidable` are reported next to the rates for exactly this reason.

## The pipeline

```mermaid
flowchart TD
    IN["plan.json<br/>canonical / ChinaTravel / TravelPlanner"]
    IN --> AD["tripverify.adapters<br/>format sniffed, unmapped fields listed"]
    AD --> PLAN["tripverify.models.Plan"]
    PLAN --> VA["constraints.base.verify_all<br/>one run_constraint per checker"]
    REG["entry points<br/>tripverify.constraints"] --> VA
    PROV["tripverify.providers<br/>NoData is the only route to UNDECIDABLE"] --> VA
    VA --> V["verdict.Verdict list<br/>state + Evidence"]
    V --> REP["verdict.Report<br/>semantics_version, ruleset_sha256"]
    REP --> AGG["aggregate.aggregate"]
    AGG --> S["strict<br/>UNDECIDABLE = failure"]
    AGG --> L["lenient<br/>UNDECIDABLE = pass"]
    AGG --> C["scoped<br/>UNDECIDABLE off the denominator"]
```

`NOT_APPLICABLE` never enters any denominator, and `ERROR` enters neither the
numerator nor the denominator of any pass rate — it is surfaced separately as
`error_rate`, which gates `run_valid` at 1%. When a denominator is empty the
rate is `NaN`, never `0.0`: reporting "nothing was decidable" as "everything
failed" is the exact defect this library exists to avoid.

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

How one generation lands in one of the four, and where each one counts:

```mermaid
flowchart TD
    REQ["one generation<br/>(task, model, k)"]
    REQ --> T{"usable answer<br/>from the gateway?"}
    T -->|no| TF["TRANSPORT_FAIL"]
    T -->|yes| P{"a JSON plan object<br/>could be extracted?"}
    P -->|yes| OK["OK"]
    P -->|no| R{"reads as<br/>a refusal?"}
    R -->|yes| RF["REFUSED"]
    R -->|no| PF["PARSE_FAIL"]
    OK --> DEN["COUNTED_IN_DENOMINATOR<br/>holds OK and nothing else"]
    OK --> MA["MODEL_ATTRIBUTABLE<br/>OK, PARSE_FAIL, REFUSED"]
    PF --> MA
    RF --> MA
    TF --> HLT["transport_fail_rate<br/>denominator is every record;<br/>retried on resume"]
```

Extraction is attempted before the refusal check, deliberately: a valid plan
whose text happens to contain "I cannot visit the temple on Monday" is `OK`,
and checking refusal phrases first would misclassify it.

`COUNTED_IN_DENOMINATOR` holds `OK` alone, so a model that failed to emit a
plan is never scored as a plan that violated constraints. `MODEL_ATTRIBUTABLE`
holds the other three minus `TRANSPORT_FAIL`, which is what keeps harness
trouble out of `parse_fail_rate` and `refusal_rate`. A ledger is append-only,
so a generation that hit a 503 and succeeded on the next resume leaves two
records; `TRANSPORT_FAIL` is superseded by anything, and nothing else is ever
superseded.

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

```mermaid
flowchart TD
    PL["Plan"] --> BLD["repair.model.build<br/>requirements and keeps,<br/>each behind an assumption literal"]
    PL --> EXC["repair.edits.Exclusion<br/>unknown start / end / cost:<br/>left out of the model, reported"]
    W["repair.weights.EditWeights<br/>shift 1/min, day 120, drop 240,<br/>15-minute grid"] --> BLD
    BLD --> SLV["repair.solve.repair<br/>CP-SAT, requirements assumed,<br/>keeps left free"]
    SLV --> F{"feasible?"}
    F -->|yes| MCS["minimum weighted correction set<br/>SHIFT_TIME / CHANGE_DAY / DROP_ACTIVITY"]
    MCS --> RES["RepairResult.repaired_plan<br/>proven_minimal only if status was OPTIMAL"]
    F -->|no| CORE["repair.core.extract_conflict<br/>conflict core, shrunk by deletion"]
    RES --> RT["round trip, held by the command:<br/>verify_all on the repaired plan before it is printed,<br/>a VIOLATED modelled constraint exits 3"]
    CORE --> RT2["same check, other direction:<br/>verify_all on the plan as given,<br/>no VIOLATED modelled constraint exits 3"]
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

The solver never reads a verdict: `repair.model` restates
`temporal_consistency` and `budget_total` as CP-SAT expressions, so the two
statements of each rule are independent. Whichever of its two answers the
command gives, it checks that answer with `verify_all` before printing it, so
the independence is tested on *your* plan and not only on the plans the
round-trip tests thought of:

```
re-verification (the kernel, run again on the repaired plan):
  [SATISFIED]       temporal_consistency     modelled by the solver
  [NOT_APPLICABLE]  budget_total             modelled by the solver
  [UNDECIDABLE]     opening_hours            not modelled -- the repair made no claim about it
```

Both directions are checked, because both are claims:

- **"here is a repaired plan"** — nothing the solver models may still be
  `VIOLATED` on the plan that comes back.
- **"no set of edits fixes this plan"** — at least one constraint the solver
  models must be `VIOLATED` on the plan *as given*. Otherwise the command is
  about to print a conflict core and exit `1`, a finding against your
  itinerary, for something the checker will not stand behind.

Only `VIOLATED` counts, in either direction. `UNDECIDABLE` is reported and
never punished: `opening_hours` and `transit_feasibility` have no provider on
this path, and failing on them would make the strict convention this command's
implicit default. `ERROR` does not count either — it means no judgement could
be computed, which is weaker than "this is wrong", and that distinction is not
pedantry. It is the one divergence this project has had: a negative cost made
the kernel answer `ERROR` on the budget while the solver called the plan
unrepairable, so a user would have been told their budget requirement could not
be met when the checker's answer was that it could not judge the budget at all.

A failed check exits `3` and says, in the output, that the defect is in
tripverify and not in your plan. The checker is the specification — when a
round trip fails, the CP-SAT side is what changes.

Exit codes: `0` repaired and proven minimal, or already clean; `1` infeasible,
so a conflict core is printed instead of a repair; `2` the run proves nothing —
the repair is not proven minimal, or nothing was decided in time; `3` the
kernel does not back up the answer, in either direction; `64` usage; `70` an
internal error in the repair model.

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

`opening_hours` exists because we were caught without it: twelve
model-generated Xiamen itineraries all verified clean, and three of them put
an island visit after the last ferry. Nothing in the output hinted that
opening hours had never been looked at. The claimed 12/12 was really 9/12.

It is now a registered constraint, with one caveat worth stating as plainly:
**it needs a `poi` provider to say anything.** With no provider configured it
reports `UNDECIDABLE` for every visit, which is honest but is not a check.
Point it at a POI table — `TableProvider.from_jsonl(...)` under the key
`poi` — and it judges. The Xiamen fixture that would ship such a table is
still outstanding.

Issues and PRs welcome — especially disagreements about where a verdict
boundary should sit. Those are the interesting bugs.

## License

Apache-2.0
