"""Tests for the OpenAI-compatible model client.

Every HTTP test uses ``httpx.MockTransport``; no network is touched. Keys in
this file are obviously fake. The one security property that matters most is
checked from several angles: no key, or part of one, may appear in an
exception message, because that message is written to the ledger on disk.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from tripverify.runner.clients import (
    Completion,
    ModelClient,
    ModelSpec,
    OpenAICompatibleClient,
    TransportError,
    is_retryable_status,
    secrets_in_env,
)

KEY_ENV = "TV_TEST_KEY"
FAKE_KEY = "sk-supersecret"

Handler = Callable[[httpx.Request], httpx.Response]


def _spec(**overrides: Any) -> ModelSpec:
    fields: dict[str, Any] = {
        "model_id": "test-model",
        "endpoint": "https://gateway.invalid/v1/chat/completions",
        "api_key_env": KEY_ENV,
        "wire_model": "vendor/test-model-001",
        "label": None,
    }
    fields.update(overrides)
    return ModelSpec(**fields)


def _http(handler: Handler | None = None) -> httpx.AsyncClient:
    if handler is None:

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=_ok_body())

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _ok_body(text: str = "hello") -> dict[str, Any]:
    return {
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7},
    }


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, FAKE_KEY)


def _client(handler: Handler) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(_spec(), _http(handler))


def _client_returning(status: int, body: str) -> OpenAICompatibleClient:
    return _client(lambda request: httpx.Response(status, text=body))


# --- happy path ------------------------------------------------------------


async def test_complete_returns_text_and_token_counts() -> None:
    client = _client(lambda request: httpx.Response(200, json=_ok_body("plan!")))
    result = await client.complete("sys", "usr")
    assert result == Completion(
        text="plan!", prompt_tokens=11, completion_tokens=7
    )


async def test_missing_usage_yields_none_token_counts() -> None:
    body = {"choices": [{"message": {"content": "x"}}]}
    client = _client(lambda request: httpx.Response(200, json=body))
    result = await client.complete("s", "u")
    assert result.text == "x"
    assert result.prompt_tokens is None
    assert result.completion_tokens is None


async def test_null_content_becomes_empty_text() -> None:
    # Some gateways return content=null alongside a refusal field; that is an
    # answer for the parser to classify, not a transport failure.
    body = {"choices": [{"message": {"content": None, "refusal": "no"}}]}
    client = _client(lambda request: httpx.Response(200, json=body))
    assert (await client.complete("s", "u")).text == ""


def test_completion_is_frozen() -> None:
    c = Completion(text="a", prompt_tokens=None, completion_tokens=None)
    with pytest.raises(AttributeError):
        c.text = "b"  # type: ignore[misc]


def test_model_spec_is_frozen() -> None:
    spec = _spec()
    with pytest.raises(Exception):  # noqa: B017 - pydantic ValidationError
        spec.model_id = "other"  # type: ignore[misc]


def test_client_satisfies_protocol() -> None:
    client: ModelClient = OpenAICompatibleClient(_spec(), _http())
    assert hasattr(client, "complete")


# --- credentials -----------------------------------------------------------


def test_missing_key_env_is_non_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV, raising=False)
    with pytest.raises(TransportError) as exc:
        OpenAICompatibleClient(_spec(api_key_env=KEY_ENV), _http())
    assert exc.value.retryable is False
    assert exc.value.status is None
    # The message names the variable (useful) but there is no value to leak.
    assert KEY_ENV in str(exc.value)


def test_empty_key_env_is_treated_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(KEY_ENV, "")
    with pytest.raises(TransportError) as exc:
        OpenAICompatibleClient(_spec(), _http())
    assert exc.value.retryable is False


async def test_authorization_header_is_bearer_from_env() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=_ok_body())

    await _client(handler).complete("s", "u")
    assert seen[0].headers["authorization"] == f"Bearer {FAKE_KEY}"


def test_repr_does_not_leak_key() -> None:
    client = OpenAICompatibleClient(_spec(), _http())
    assert FAKE_KEY not in repr(client)
    assert "supersecret" not in repr(client)


def test_secrets_in_env_returns_live_values_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TV_A", "sk-aaa")
    monkeypatch.setenv("TV_B", "")
    monkeypatch.delenv("TV_C", raising=False)
    specs = [
        _spec(model_id="a", api_key_env="TV_A"),
        _spec(model_id="b", api_key_env="TV_B"),
        _spec(model_id="c", api_key_env="TV_C"),
    ]
    assert secrets_in_env(specs) == ["sk-aaa"]


# --- redaction at construction (Review Focus 4) ----------------------------


async def test_key_never_appears_in_transport_error() -> None:
    # A gateway echoes the request, Authorization header included.
    body = "bad request: Authorization: Bearer sk-supersecret"
    client = _client_returning(400, body)
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert "sk-supersecret" not in str(exc.value)
    assert "***REDACTED***" in str(exc.value)


async def test_key_absent_from_every_exception_surface() -> None:
    body = json.dumps({"echo": {"headers": {"authorization": f"Bearer {FAKE_KEY}"}}})
    client = _client_returning(502, body)
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    err = exc.value
    for surface in (str(err), repr(err), repr(err.args)):
        assert FAKE_KEY not in surface
    assert err.__cause__ is None
    # Nothing on the instance holds the key either.
    assert FAKE_KEY not in repr(vars(err))


async def test_key_in_network_error_message_is_redacted() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot connect, sent Bearer {FAKE_KEY}")

    with pytest.raises(TransportError) as exc:
        await _client(handler).complete("s", "u")
    assert FAKE_KEY not in str(exc.value)
    assert exc.value.retryable is True
    assert exc.value.status is None
    # The raw httpx exception (unredacted text) must not ride along.
    assert exc.value.__context__ is None and exc.value.__cause__ is None


async def test_key_in_malformed_200_body_is_redacted() -> None:
    client = _client_returning(200, f"<html>oops {FAKE_KEY}</html>")
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert FAKE_KEY not in str(exc.value)
    assert exc.value.__context__ is None and exc.value.__cause__ is None


async def test_key_split_by_truncation_cannot_leave_a_fragment() -> None:
    # The error body is truncated for the ledger. Redacting first and
    # truncating second means a key straddling the cut point is never left
    # half-visible.
    filler = "x" * 490
    client = _client_returning(400, filler + FAKE_KEY)
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert "sk-super" not in str(exc.value)
    assert "supersecret" not in str(exc.value)


async def test_error_text_is_bounded() -> None:
    client = _client_returning(500, "z" * 100_000)
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert len(str(exc.value)) < 2_000


async def test_transport_error_carries_status() -> None:
    client = _client_returning(401, "nope")
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert exc.value.status == 401
    assert exc.value.retryable is False


# --- classification --------------------------------------------------------


@pytest.mark.parametrize("status", [429, 500, 502, 503, 504, 599])
def test_retryable_statuses(status: int) -> None:
    assert is_retryable_status(status)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 422])
def test_non_retryable_statuses(status: int) -> None:
    assert not is_retryable_status(status)


@pytest.mark.parametrize(
    ("status", "retryable"),
    [(429, True), (503, True), (400, False), (401, False)],
)
async def test_client_classifies_http_errors(status: int, retryable: bool) -> None:
    client = _client_returning(status, "err")
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert exc.value.retryable is retryable
    assert exc.value.status == status


async def test_timeout_is_retryable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    with pytest.raises(TransportError) as exc:
        await _client(handler).complete("s", "u")
    assert exc.value.retryable is True
    assert exc.value.status is None


async def test_malformed_success_body_is_transport_error() -> None:
    client = _client_returning(200, "not json at all")
    with pytest.raises(TransportError) as exc:
        await client.complete("s", "u")
    assert exc.value.status == 200
    assert exc.value.retryable is True


async def test_missing_choices_is_transport_error() -> None:
    client = _client(lambda request: httpx.Response(200, json={"choices": []}))
    with pytest.raises(TransportError):
        await client.complete("s", "u")


# --- wire format (scaffold-v1) ---------------------------------------------


async def test_request_pins_scaffold_temperature_and_max_tokens() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_ok_body())

    await _client(handler).complete("the system", "the user")
    request = captured[0]
    body = json.loads(request.content)
    assert body["temperature"] == 0.7
    assert body["max_tokens"] == 8192
    assert "tools" not in body
    assert len(body["messages"]) == 2
    assert body["messages"] == [
        {"role": "system", "content": "the system"},
        {"role": "user", "content": "the user"},
    ]
    assert body["model"] == "vendor/test-model-001"
    assert str(request.url) == "https://gateway.invalid/v1/chat/completions"
    assert request.method == "POST"


async def test_wire_constants_come_from_scaffold() -> None:
    from tripverify.runner import scaffold

    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_ok_body())

    await _client(handler).complete("s", "u")
    body = json.loads(captured[0].content)
    assert body["temperature"] == scaffold.TEMPERATURE
    assert body["max_tokens"] == scaffold.MAX_OUTPUT_TOKENS


async def test_request_has_no_tool_related_keys() -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(200, json=_ok_body())

    await _client(handler).complete("s", "u")
    body = json.loads(captured[0].content)
    assert not {"tools", "functions", "tool_choice", "function_call"} & body.keys()


# --- the kernel stays network-free -----------------------------------------


def test_core_package_does_not_import_httpx() -> None:
    # The judgment kernel's no-network claim, enforced mechanically. ``-I``
    # isolates the interpreter from PYTHONPATH and the cwd, so the check
    # reflects the installed package rather than this test run's sys.path.
    code = (
        "import sys; import tripverify.constraints.base; "
        "assert 'httpx' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# thinking mode (scaffold-v1 item 9, decision D36)
# ---------------------------------------------------------------------------


def _capture() -> tuple[list[httpx.Request], httpx.AsyncClient]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"days": 1}'}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1},
            },
        )

    return seen, httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_thinking_is_disabled_on_the_wire_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """scaffold-v1 fixes thinking off, so the request must say so.

    A model left to think and a model told not to are two different objects
    of measurement. Measured on GLM-4.6, reasoning consumed 3033 of 3405
    output tokens -- 89% of a budget the scaffold caps at 8192. Leaving it
    unspecified means a long-reasoning item can exhaust the cap, truncate
    its answer, and be recorded as PARSE_FAIL: a harness artefact read as
    the model failing to emit valid JSON.
    """
    monkeypatch.setenv("TV_TEST_KEY", "sk-not-real")
    seen, http = _capture()
    client = OpenAICompatibleClient(_spec(api_key_env="TV_TEST_KEY"), http)
    await client.complete("sys", "user")
    body = json.loads(seen[0].content)
    assert body["thinking"] == {"type": "disabled"}


async def test_thinking_can_be_left_to_the_gateway_for_models_that_reject_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Not every gateway accepts the parameter, and a 400 is worse than a gap.

    Such models are reported in a column of their own rather than mixed in
    with the ones where thinking was actually off -- the comparison is
    unsound either way, and the spec records which it is.
    """
    monkeypatch.setenv("TV_TEST_KEY", "sk-not-real")
    seen, http = _capture()
    spec = _spec(api_key_env="TV_TEST_KEY").model_copy(
        update={"supports_thinking_control": False}
    )
    await OpenAICompatibleClient(spec, http).complete("sys", "user")
    assert "thinking" not in json.loads(seen[0].content)


def test_spec_records_thinking_support_explicitly() -> None:
    # Defaults to True: the common case is a gateway that accepts it, and a
    # spec that silently omitted the field would be indistinguishable from
    # one where thinking was deliberately left on.
    assert _spec().supports_thinking_control is True
