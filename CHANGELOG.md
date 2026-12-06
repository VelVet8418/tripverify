# Changelog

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
