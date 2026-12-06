"""Model client: an async, OpenAI-compatible chat-completions caller.

The runner talks to every model through one narrow seam,
:class:`ModelClient`: ``complete(system, user) -> Completion``. The only
concrete client is :class:`OpenAICompatibleClient`, which speaks the
``/chat/completions`` wire format that most gateways accept.

This module is the only one in the package that needs ``httpx``, which is why
``httpx`` lives in the ``runner`` extra and never in the base dependencies.

Credentials
===========

API keys are read from ``os.environ[spec.api_key_env]`` and from nowhere
else: never a constructor argument, never a file, never a default. No key, and
no substring of one, may reach a ledger record, a log line, stdout or an
exception message.

The last of those is the one that bites. A gateway answering ``400`` will
often echo the request back, ``Authorization`` header included. That text
becomes a ``TRANSPORT_FAIL`` record's ``error`` field and is written to disk.
So redaction happens **where** :class:`TransportError` **is constructed**, not
where it is printed: a redact-on-display design would already have leaked into
the ledger. Every error this module raises passes through that constructor.

The scaffold's constants (temperature, token cap) are imported from
:mod:`tripverify.runner.scaffold` rather than restated here, so the wire form
cannot drift from the frozen protocol.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Final, Protocol

import httpx
from pydantic import BaseModel, ConfigDict

from tripverify.runner.outcome import redact
from tripverify.runner.scaffold import MAX_OUTPUT_TOKENS, TEMPERATURE, THINKING

__all__ = [
    "Completion",
    "ModelClient",
    "ModelSpec",
    "OpenAICompatibleClient",
    "TransportError",
    "is_retryable_status",
    "secrets_in_env",
]

#: Upper bound on response-body text copied into an error message. The ledger
#: is append-only, so an unbounded gateway error page would bloat it for good.
_MAX_ERROR_BODY_CHARS: Final[int] = 500


class ModelSpec(BaseModel):
    """Where and how to reach one model under test."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str
    """Stable identifier used in cache keys and ledger records."""

    endpoint: str
    """Full URL the request is POSTed to (e.g. ``.../v1/chat/completions``)."""

    api_key_env: str
    """Name of the environment variable holding the API key. The key itself
    is never part of a spec, so a spec is safe to log and to commit."""

    wire_model: str
    """The ``model`` string the gateway expects; may differ from ``model_id``."""

    label: str | None = None
    """Optional human-readable name for reports."""

    supports_thinking_control: bool = True
    """Whether the gateway accepts ``scaffold-v1``'s ``thinking`` parameter.

    ``scaffold-v1`` fixes extended thinking **off**, because a model left to
    think and a model told not to are two different objects of measurement.
    Measured on GLM-4.6, reasoning consumed 3033 of 3405 output tokens — 89%
    of a budget the scaffold caps at 8192 — so an item that reasons at length
    can exhaust the cap, truncate its answer, and be recorded as
    ``PARSE_FAIL``: a harness artefact read as the model failing to emit
    valid JSON.

    Set this to ``False`` for a gateway that rejects the parameter. Results
    from such a model belong in a column of their own: thinking was left on,
    and saying so is the only honest option. Defaulting to ``True`` means a
    spec that simply omitted the field cannot pass itself off as one where
    thinking was deliberately controlled.
    """


@dataclass(frozen=True, slots=True)
class Completion:
    """One successful model reply."""

    text: str
    prompt_tokens: int | None
    completion_tokens: int | None


class TransportError(Exception):
    """The request did not produce a usable reply: the harness's failure.

    ``str(error)`` is **already redacted**. Pass every secret that could
    appear in ``message`` as ``secrets``; they are removed here, at
    construction, and are not kept on the instance. ``status`` is the HTTP
    status when there was one; ``retryable`` says whether trying again could
    plausibly help.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        retryable: bool = False,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(redact(message, secrets))
        self.status = status
        self.retryable = retryable


def is_retryable_status(status: int) -> bool:
    """Return whether an HTTP error status is worth retrying.

    ``429`` (rate limited) and every ``5xx`` are transient by nature. All other
    statuses, ``400``/``401``/``403``/``404``/``422`` and so on, mean the
    request itself is wrong and sending it again changes nothing.
    """
    return status == 429 or status >= 500


class ModelClient(Protocol):
    """A source of single-turn, tool-free completions."""

    async def complete(self, system: str, user: str) -> Completion:
        """Send one system message and one user message; return the reply.

        Raises :class:`TransportError` on any failure to obtain one.
        """
        ...


def secrets_in_env(specs: Iterable[ModelSpec]) -> list[str]:
    """Return the live API-key values for ``specs``, for use with ``redact``.

    Unset and empty variables are skipped. Duplicates are removed, order is
    preserved. The result is secret: hand it to a redactor and nothing else.
    """
    found: list[str] = []
    for spec in specs:
        value = os.environ.get(spec.api_key_env, "")
        if value and value not in found:
            found.append(value)
    return found


class OpenAICompatibleClient(ModelClient):
    """Calls an OpenAI-style ``chat/completions`` endpoint.

    The request is exactly the ``scaffold-v1`` shape: two messages (system,
    user), ``temperature`` and ``max_tokens`` from the scaffold constants, and
    no ``tools`` key. ``max_tokens`` is used rather than the newer
    ``max_completion_tokens`` because it is the field most compatible
    gateways accept.

    The ``httpx.AsyncClient`` is injected so the caller owns connection
    pooling, timeouts and shutdown (and so tests can supply a mock transport).
    The key is read once, here, from the environment.
    """

    def __init__(self, spec: ModelSpec, http: httpx.AsyncClient) -> None:
        key = os.environ.get(spec.api_key_env, "")
        if not key:
            # Names the variable, which is not secret, and nothing else.
            raise TransportError(
                f"environment variable {spec.api_key_env} is not set or empty",
                retryable=False,
            )
        self._spec = spec
        self._http = http
        self._key = key

    def __repr__(self) -> str:
        return f"OpenAICompatibleClient(model_id={self._spec.model_id!r})"

    def _fail(
        self, message: str, *, status: int | None, retryable: bool
    ) -> TransportError:
        """Build a ``TransportError`` with this client's key redacted.

        The text is redacted *before* it is cut to length: truncating first
        could split the key across the boundary and leave a fragment that no
        longer matches.
        """
        secrets = [self._key]
        clean = redact(message, secrets)
        if len(clean) > _MAX_ERROR_BODY_CHARS:
            clean = clean[:_MAX_ERROR_BODY_CHARS] + "...[truncated]"
        return TransportError(
            clean, status=status, retryable=retryable, secrets=secrets
        )

    async def complete(self, system: str, user: str) -> Completion:
        payload: dict[str, Any] = {
            "model": self._spec.wire_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": TEMPERATURE,
            "max_tokens": MAX_OUTPUT_TOKENS,
        }
        if self._spec.supports_thinking_control:
            payload["thinking"] = THINKING
        headers = {"Authorization": f"Bearer {self._key}"}

        # Failures are recorded in ``problem`` and raised after the ``try`` so
        # the raised error carries no ``__context__`` chain: the original
        # httpx exception's text has not been through redaction.
        problem: TransportError | None = None
        response: httpx.Response | None = None
        try:
            response = await self._http.post(
                self._spec.endpoint, json=payload, headers=headers
            )
        except httpx.RequestError as exc:
            problem = self._fail(
                f"{type(exc).__name__}: {exc}", status=None, retryable=True
            )
        if problem is not None:
            raise problem
        assert response is not None

        if response.status_code != 200:
            raise self._fail(
                f"HTTP {response.status_code}: {response.text}",
                status=response.status_code,
                retryable=is_retryable_status(response.status_code),
            )
        return self._parse_success(response)

    def _parse_success(self, response: httpx.Response) -> Completion:
        completion = _extract_completion(response)
        if completion is None:
            raise self._fail(
                f"HTTP {response.status_code}: unexpected response body: "
                f"{response.text}",
                status=response.status_code,
                retryable=True,
            )
        return completion


def _extract_completion(response: httpx.Response) -> Completion | None:
    """Pull the reply out of a 200 body, or ``None`` if it is not one.

    Returning ``None`` instead of raising keeps the parse exception (a
    ``JSONDecodeError`` carries the whole document in ``.doc``) out of the
    ``__context__`` of the error the caller then raises.
    """
    try:
        data = response.json()
        message = data["choices"][0]["message"]
        content = message.get("content")
        usage = data.get("usage")
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    return Completion(
        text=content if isinstance(content, str) else "",
        prompt_tokens=_token_count(usage, "prompt_tokens"),
        completion_tokens=_token_count(usage, "completion_tokens"),
    )


def _token_count(usage: Any, field: str) -> int | None:
    """Return ``usage[field]`` if it is a real integer, else ``None``."""
    if not isinstance(usage, dict):
        return None
    value = usage.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value
