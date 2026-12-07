# Changelog

## 0.3.0 — 2026-12-07

Semantics move from `semantics-v1` to `semantics-v1.1`. It is a strict
extension: every plan-level verdict (state, `elements`, `source_values`,
`rationale`) is what 0.2.1 produced for the same input, which the unchanged
pre-existing test suite confirms. What is new is an element-level breakdown
beside it.

### Added

- **Element-level counting, declared by the checker rather than guessed by
  the harness.** Constraint-level scores cannot tell a plan that visits one
  POI after closing from one that does it eight times out of fifteen: both
  are a single `VIOLATED`. Each constraint now declares
  `scope = "plan"` or `scope = "activity"`, and an activity-scope verdict
  carries `Evidence.element_states`: every activity it judged, with that
  activity's own state. `aggregate_elements()` counts those, and the CLI
  prints an `element level` block (text) and an `element_aggregation` object
  (JSON) beside the three conventions.

  `opening_hours`, `logical_consistency`, `temporal_consistency` and
  `transit_feasibility` are `activity`; `budget_total`, `budget_conformance`
  and `required_poi` are `plan`. The default is `plan`, so a new checker that
  never thought about granularity cannot be counted element by element on
  evidence never built for it.

  The contract is enforced where every verdict passes, in `run_constraint`:
  an activity-scope verdict whose `element_states` are missing, out of range,
  or do not fold back to its own state, and a plan-scope verdict that sets
  them at all, are replaced by `ERROR`. The unit is always the activity:
  three mutually overlapping visits count three, not three pairs, and a
  transit leg marks both of its ends. Verdicts that cannot be counted per
  activity are named under `not_counted` rather than leaving the denominator
  in silence. Rationale: research note 23 in the thesis repository.

- **`opening_hours`** (registered). Every visit must fall inside the POI's
  published window, read from a `poi` provider. A published `00:00-00:00` is
  `UNDECIDABLE` -- it means either "around the clock" or "never recorded",
  and the data does not say which. With no `poi` provider configured it
  reports `UNDECIDABLE` for every visit: honest, but not a check.
- **`budget_conformance`** (registered). Total spending against a limit the
  *query* imposed. The plan's own `budget` field is never consulted: a plan
  that declares its own budget of 5000 must not satisfy a query that asked
  for 1200.
- **`TableProvider`**. Facts from a dataset snapshot read once from disk and
  served from memory, tagged with source and revision. A `None` cell is
  absent (`NoData`); a `0` cell is knowledge ("free admission"). A name that
  appears twice with disagreeing cells is refused at load rather than
  resolved by row order.
- `README.zh-CN.md`, and four diagrams of the verdict, pipeline, runner and
  repair state machines.

### Fixed

- **The budget checks asserted a premise they never checked.** Both justify
  their partial-evidence ruling with "costs are non-negative, so the known
  subtotal is a lower bound". `Money.amount` has no floor, so `[1500,
  unknown]` against 1200 was reported `VIOLATED`, which is wrong if the
  unknown item is a -400 refund. A negative cost is now `ERROR`. A negative
  *limit* stays `VIOLATED`: it breaks no premise, and every completion
  exceeds it. (Not fixed with `ge=0` on `Money`: `scaffold-v1` never told a
  model costs must be non-negative, and a parse failure would charge it for
  a rule it was never given.)
- **`tripverify repair` printed a "repaired" plan without checking it.** Every
  repair is now run back through the kernel; if a modelled constraint is
  still `VIOLATED`, the solver's statement of the rule and the checker's
  disagree, which is our defect, reported above everything else with the new
  `EXIT_DIVERGENCE = 3`.
- **...and called plans unrepairable that the checker would not condemn.** An
  infeasible result must now be confirmed by at least one modelled
  constraint `VIOLATED` on the plan as given. A negative cost made the
  kernel answer `ERROR` while CP-SAT still summed it into the budget and
  reported a conflict core; the solver now excludes it exactly as the kernel
  does. The two kinds of divergence are named separately in the JSON
  (`repair_not_verified`, `infeasibility_not_confirmed`).
- An `ERROR` in the re-verification after a repair is now explained in the
  report rather than sitting next to `exit code: 0` without comment.

## 0.2.1 — 2026-12-06

### Fixed

- **The package told callers the wrong version.** `__init__.py` hard-coded
  `__version__ = "0.1.0"` while `pyproject.toml` said `0.2.0`, so the
  published 0.2.0 reported itself as 0.1.0 to every library caller, while
  `tripverify --version` — which already read installed metadata — said
  0.2.0. One package, two answers.

  Not cosmetic: `ruleset_sha256` takes a `code_version` component precisely
  so a result can be traced to the code that produced it, and the README
  asks anyone reporting results to record the version. `__version__` is now
  derived from package metadata, and a test forbids a release-shaped literal
  from coming back.

  Found by installing the published wheel into a clean environment and
  asking it what it was — the same check that caught `--version` being
  unreachable before 0.1.0.

## 0.2.0 — 2026-12-06

Two layers on top of the verdict kernel, each behind its own extra so that
`pip install tripverify` still gets you a verifier that touches no network and
loads no solver. A test enforces that rather than a convention
(`tests/test_kernel_isolation.py`).

### Added

**Batch runner** (`pip install "tripverify[runner]"`, `tripverify run`)

- Resumable generation against any OpenAI-compatible gateway, keyed on
  `(scaffold_version, task_id, model_id, prompt_hash, k_index)` and appended to
  a JSONL ledger. A ledger whose last line a crash cut in half loses that line
  and nothing else.
- Outcomes are `OK` / `PARSE_FAIL` / `REFUSED` / `TRANSPORT_FAIL`. The last is
  **not** treated as done on resume: a gateway 503 is the harness's failure, and
  counting it as complete would drop the item from the experiment while the
  denominator still counted it.
- `scaffold-v1` frozen and shipped: single turn, no tools, forced JSON,
  temperature 0.7, one parse retry, 8192 output tokens, extended thinking off.
- API keys are read from the environment only and redacted where a
  `TransportError` is constructed, not where it is printed — the text is
  written to the ledger.

**Repair layer** (`pip install "tripverify[repair]"`, `tripverify repair`)

- The smallest set of edits that makes a broken plan verify, as a minimum
  weighted correction set over "keep this as written" constraints. It shifts
  times, moves days and drops stops; it never renames or adds one.
- When no repair exists, a conflict core naming the requirements that cannot
  hold together, with whether that core is proven minimal.
- Unknown input is excluded and reported, never defaulted. An activity with no
  start cannot be placed; an unknown price makes a total unknowable. The result
  says so rather than assuming zero.
- `proven_minimal` is true only on a proved optimum. A repair found before a
  timeout works but is not the smallest, and says which it is.

### Changed

- `verify_all` takes `expected=[...]`: a constraint you required and did not get
  now yields an `UNDECIDABLE` verdict saying the checker is not registered,
  distinct from a checker that ran and found no data. Previously such a
  constraint was silently absent — "I did not look" was indistinguishable from
  "I looked and it was fine".

### Fixed

- `tripverify --version` exited 2 with "unrecognized arguments". It now prints
  the package and semantics versions, because neither alone identifies a verdict.
- `summarise` double-counted a generation that a resume had repaired, reporting
  a transport-failure rate of 0.5 where the truth was 0.0.
- A top-level JSON array was `PARSE_FAIL` bare and `OK` with a preamble, so the
  measured parse-failure rate depended on whether the model wrote an opening
  sentence.
- A conflict core inherited the caller's objective and assumptions, returning
  one requirement twice and calling the result minimal.
- Entry point discovery ran on every `registry()` call, costing about 177 ms.

## 0.1.0 — 2026-12-05

First release: five-state verdict semantics, the constraint kernel, three
aggregation conventions reported together, ChinaTravel and TravelPlanner
adapters, and the `verify` CLI.
