"""The frozen ``scaffold-v1`` protocol: prompt text, constants, cache key.

Spec section 6.3 defines the standard scaffold used to measure model
capability: single turn, no tools, JSON output with the schema supplied in the
prompt, one parse retry, temperature 0.7, 8192 output tokens, and a fixed
system prompt.

.. warning::

   **Frozen artifact.** :data:`SYSTEM_PROMPT` and :data:`PLAN_SCHEMA_TEXT` are
   the scaffold. Editing either one -- even a single word or a whitespace
   change -- invalidates every result ever produced under ``scaffold-v1``:
   the old and new generations were obtained under different protocols yet
   would carry the same version string. Any change must ship as
   ``scaffold-v2`` (with a new :data:`SCAFFOLD_VERSION`) and a full rerun,
   never as an in-place edit. The same holds for :data:`TEMPERATURE`,
   :data:`MAX_OUTPUT_TOKENS` and :data:`PARSE_RETRIES`.

**Why the prompt hash is part of the cache key.** A generation is identified
by ``(scaffold_version, model_id, prompt_sha256, k_index)``. The task id is
deliberately *not* in the key: editing a task's candidate POI list changes
what was asked while ``(task_id, model_id, k_index)`` stays identical, and
reusing the old record would silently mix two experiments in one results
file. Keying on the rendered prompt's content makes a changed task a cache
miss by construction.

**Why the key is not plain concatenation.** ``"ab" + "c"`` and ``"a" + "bc"``
are the same string, so naive joining lets two different generations share an
identity. Components are joined with a newline, which cannot occur in a
sha256 hex digest or a model id; a component that contains one is rejected
rather than allowed to break injectivity. (Compare the length-prefixed framing
in :mod:`tripverify.hashing`; a separator suffices here because every
component is a short token whose alphabet we control.)
"""

from __future__ import annotations

import hashlib
from typing import Final

from pydantic import BaseModel, ConfigDict

__all__ = [
    "MAX_OUTPUT_TOKENS",
    "PARSE_RETRIES",
    "PLAN_SCHEMA_TEXT",
    "SCAFFOLD_VERSION",
    "SYSTEM_PROMPT",
    "TEMPERATURE",
    "THINKING",
    "Task",
    "cache_key",
    "prompt_sha256",
    "render_prompt",
]

#: Version string stamped into every cache key and ledger record.
SCAFFOLD_VERSION: Final[str] = "scaffold-v1"

#: Sampling temperature. Non-zero because K-fold resampling needs variation.
TEMPERATURE: Final[float] = 0.7

#: Maximum completion tokens requested per call.
MAX_OUTPUT_TOKENS: Final[int] = 8192

#: Extra attempts after an unparseable response (same prompt, same temperature).
PARSE_RETRIES: Final[int] = 1

#: Extended thinking, fixed **off**.
#:
#: A model left to think and a model told not to are two different objects of
#: measurement, so leaving this unspecified would make results from the same
#: model incomparable with each other. Measured on GLM-4.6: reasoning consumed
#: 3033 of 3405 output tokens, 89% of a budget :data:`MAX_OUTPUT_TOKENS` caps
#: at 8192. An item that reasons at length can therefore exhaust the cap and
#: have its answer truncated, which surfaces as ``PARSE_FAIL`` — a harness
#: artefact read as the model failing to emit valid JSON.
#:
#: The wire form is the one GLM-family gateways accept, verified against
#: ``open.bigmodel.cn`` on 2026-12-06 (reasoning tokens 121/84 with the
#: parameter absent, 17/11 with it present, on a prompt that needs
#: arithmetic). Gateways that reject it are declared with
#: ``ModelSpec(supports_thinking_control=False)`` and reported separately.
THINKING: Final[dict[str, str]] = {"type": "disabled"}

#: Fixed system prompt. FROZEN -- see the module docstring.
SYSTEM_PROMPT: Final[str] = (
    "You are a travel-planning assistant. You will be given a traveller's "
    "request together with the complete list of candidate points of interest, "
    "prices and transport options you may use. Plan the trip using only that "
    "information. You cannot ask questions or look anything up: respond in a "
    "single message. Reply with exactly one JSON object that follows the "
    "schema you are given, and nothing else."
)

#: Output schema shown to the model. FROZEN -- see the module docstring.
#: Field names are exactly those of ``tripverify.models.Plan`` / ``Activity`` /
#: ``Money`` so that a well-formed response validates without an adapter.
PLAN_SCHEMA_TEXT: Final[str] = (
    "Output format: a single JSON object with exactly these keys and no others.\n"
    "\n"
    '- "days": integer >= 1, the number of days in the trip.\n'
    '- "activities": array of visits, in chronological order. May be empty. '
    "Each visit is an object with exactly these keys:\n"
    '  - "poi_name": non-empty string, the name of the point of interest as it '
    "appears in the candidate list.\n"
    '  - "day": integer >= 1, which day of the trip the visit is on.\n'
    '  - "start": "HH:MM" (24-hour) arrival time, or null if not decided.\n'
    '  - "end": "HH:MM" (24-hour) departure time, or null if not decided.\n'
    '  - "cost": object {"amount": number or null, "currency": string} for the '
    "cost of this visit, or null if not known.\n"
    '  - "transport_mode": how you travel to this visit, one of "walk", '
    '"metro", "taxi", "drive", or null if not decided.\n'
    '  - "transport_minutes": integer >= 0, travel time in minutes to reach '
    "this visit, or null if not known.\n"
    '- "budget": object {"amount": number or null, "currency": string} for the '
    "total cost of the trip, or null if not known.\n"
    "\n"
    "Use null for anything you do not know; do not invent values and do not "
    "use empty strings.\n"
    "\n"
    "Example:\n"
    "{\n"
    '  "days": 1,\n'
    '  "activities": [\n'
    "    {\n"
    '      "poi_name": "Example Park",\n'
    '      "day": 1,\n'
    '      "start": "09:00",\n'
    '      "end": "11:30",\n'
    '      "cost": {"amount": 40, "currency": "CNY"},\n'
    '      "transport_mode": "metro",\n'
    '      "transport_minutes": 25\n'
    "    }\n"
    "  ],\n"
    '  "budget": {"amount": 40, "currency": "CNY"}\n'
    "}"
)


class Task(BaseModel):
    """One benchmark item: a request plus everything needed to answer it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    task_id: str
    query: str
    #: Candidate POIs, prices and transport options, pre-rendered as text.
    candidates: str
    #: Provenance only; never shown to the model.
    source_benchmark: str


def render_prompt(task: Task) -> str:
    """Render the user message for ``task``.

    Single turn, no tool declarations: the query, the full candidate
    information and the output schema are all in this one string, so the
    model has nothing left to look up. The rendering is a pure function of
    ``task.query``, ``task.candidates`` and :data:`PLAN_SCHEMA_TEXT`;
    ``task_id`` and ``source_benchmark`` are deliberately excluded so that
    provenance cannot influence the model.
    """
    return (
        "Traveller request:\n"
        f"{task.query}\n"
        "\n"
        "Candidate points of interest, prices and transport options:\n"
        f"{task.candidates}\n"
        "\n"
        f"{PLAN_SCHEMA_TEXT}\n"
    )


def prompt_sha256(rendered: str) -> str:
    """Return the sha256 hex digest of a rendered prompt (UTF-8)."""
    return hashlib.sha256(rendered.encode("utf-8")).hexdigest()


def cache_key(task: Task, model_id: str, k_index: int) -> str:
    """Return the idempotency key of one generation.

    sha256 over ``SCAFFOLD_VERSION``, ``task.task_id``, ``model_id``, the
    rendered prompt's hash and ``k_index``, newline-joined. Raises
    :class:`ValueError` if any component contains the separator, since that
    would make two distinct tuples encode identically.

    **Both the task id and the prompt hash are components, and each catches a
    failure the other misses.**

    Without the prompt hash, editing a task's candidate list would leave the
    key unchanged, and a stale generation answering a question no longer
    asked would be reused -- two experiments mixed in one results file.

    Without the task id, two sampled items whose query and candidate list
    happen to read identically would collapse into one generation. The second
    would never get a record while the denominator still counted it: a
    silently shrunk sample, which is the same class of error as treating a
    gateway failure as a completed generation. Identical items are rare and
    cost one extra call; a missing item is undetectable in the results table.

    ``render_prompt`` still excludes the task id deliberately -- provenance
    must not reach the model. It belongs in the key, not in the prompt.
    """
    prompt_hash = prompt_sha256(render_prompt(task))
    components = (
        ("task_id", task.task_id),
        ("model_id", model_id),
        ("prompt_hash", prompt_hash),
    )
    for name, value in components:
        if "\n" in value:
            raise ValueError(f"{name} must not contain a newline")
    joined = "\n".join(
        (SCAFFOLD_VERSION, task.task_id, model_id, prompt_hash, str(k_index))
    )
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()
