"""Tests for response parsing and refusal detection."""

from __future__ import annotations

import pytest

from tripverify.runner.outcome import Outcome
from tripverify.runner.parsing import parse_response

FAIL = (Outcome.PARSE_FAIL, None)


def test_bare_json_object() -> None:
    assert parse_response('{"days": 1}') == (Outcome.OK, {"days": 1})


# Review Focus 3
def test_fenced_json_with_prose_preamble() -> None:
    text = 'Sure, here is the itinerary:\n```json\n{"days": 2}\n```\nEnjoy!'
    assert parse_response(text) == (Outcome.OK, {"days": 2})


def test_unlabelled_fence() -> None:
    assert parse_response('```\n{"days": 3}\n```') == (Outcome.OK, {"days": 3})


def test_json_embedded_without_fences() -> None:
    assert parse_response('Here you go: {"days": 4} -- done') == (
        Outcome.OK,
        {"days": 4},
    )


def test_nested_braces_are_balanced_not_greedy_to_first_close() -> None:
    text = '{"a": {"b": 1}, "c": 2}'
    assert parse_response(text) == (Outcome.OK, {"a": {"b": 1}, "c": 2})


def test_refusal_is_not_parse_fail() -> None:
    out, obj = parse_response("I'm sorry, but I can't help with that request.")
    assert (out, obj) == (Outcome.REFUSED, None)


def test_truncated_json_is_parse_fail() -> None:
    assert parse_response('{"days": 1, "activities": [') == FAIL


def test_empty_response_is_parse_fail() -> None:
    assert parse_response("   ") == FAIL


def test_json_array_at_top_level_is_parse_fail() -> None:
    # The schema mandates an object; a bare array is the model ignoring it.
    assert parse_response("[1, 2, 3]") == FAIL


def test_refusal_phrase_inside_a_valid_plan_does_not_trigger_refusal() -> None:
    text = '{"days": 1, "note": "I cannot visit the temple on Monday"}'
    out, _ = parse_response(text)
    assert out is Outcome.OK, "parse first, classify refusal only on failure"


# --- Brace scanning: both naive slicing strategies must fail these ---------


def test_trailing_prose_containing_a_brace_does_not_poison_the_slice() -> None:
    # first-"{" to last-"}" would swallow the trailing "{note}".
    text = 'Plan: {"days": 1} (fill in {note} if needed)'
    assert parse_response(text) == (Outcome.OK, {"days": 1})


def test_closing_brace_inside_a_string_literal_is_ignored() -> None:
    text = 'Here: {"note": "close with } please", "days": 2} bye'
    assert parse_response(text) == (Outcome.OK, {"note": "close with } please", "days": 2})


def test_opening_brace_inside_a_string_literal_is_ignored() -> None:
    text = 'Here: {"note": "open with { here", "days": 2} bye'
    assert parse_response(text) == (Outcome.OK, {"note": "open with { here", "days": 2})


def test_escaped_quote_does_not_end_the_string_early() -> None:
    # Without escape handling the scanner leaves the string at \" and then
    # counts the "}" inside it.
    text = r'Here: {"note": "say \"}\" ok", "days": 3} bye'
    assert parse_response(text) == (Outcome.OK, {"note": 'say "}" ok', "days": 3})


def test_escaped_backslash_before_closing_quote() -> None:
    # "\\" is a literal backslash, so the following quote DOES close the string.
    text = r'Here: {"path": "C:\\", "days": 4} bye'
    assert parse_response(text) == (Outcome.OK, {"path": "C:\\", "days": 4})


def test_stray_brace_in_preamble_does_not_hide_the_real_object() -> None:
    text = 'Use the {placeholder} format. Result: {"days": 5}'
    assert parse_response(text) == (Outcome.OK, {"days": 5})


def test_unbalanced_open_brace_in_preamble_does_not_hide_the_real_object() -> None:
    text = 'Note the opening { is literal. Result: {"days": 6}'
    assert parse_response(text) == (Outcome.OK, {"days": 6})


def test_first_valid_object_wins_when_several_are_present() -> None:
    assert parse_response('{"days": 1} then {"days": 2}') == (Outcome.OK, {"days": 1})


# --- Fences ----------------------------------------------------------------


def test_uppercase_fence_label() -> None:
    assert parse_response('```JSON\n{"days": 7}\n```') == (Outcome.OK, {"days": 7})


def test_second_fence_used_when_first_is_not_json() -> None:
    text = 'Query:\n```sql\nSELECT 1;\n```\nPlan:\n```json\n{"days": 8}\n```'
    assert parse_response(text) == (Outcome.OK, {"days": 8})


def test_fenced_array_is_parse_fail() -> None:
    assert parse_response('```json\n[{"days": 1}]\n```') == FAIL


def test_unclosed_fence_with_complete_object_still_parses() -> None:
    # Output cut off right after the object, before the closing fence.
    assert parse_response('```json\n{"days": 9}\n') == (Outcome.OK, {"days": 9})


def test_whitespace_and_bom_around_bare_json() -> None:
    assert parse_response('\ufeff \n{"days": 1}\n ') == (Outcome.OK, {"days": 1})


# --- Shapes that are valid JSON but not a plan object ----------------------


@pytest.mark.parametrize("text", ["null", "42", '"a string"', "true", "[]"])
def test_non_object_json_is_parse_fail(text: str) -> None:
    assert parse_response(text) == FAIL


def test_empty_object_is_ok() -> None:
    # Parsing succeeded; whether {} is a *plan* is the verifier's judgment.
    assert parse_response("{}") == (Outcome.OK, {})


def test_nan_is_not_accepted() -> None:
    # json.dumps would write NaN into the ledger, which is not valid JSON.
    assert parse_response('{"cost": NaN}') == FAIL


# --- Refusal heuristic -----------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "I cannot help with that.",
        "I can\u2019t help with that.",  # curly apostrophe
        "Sorry, I am unable to create this itinerary.",
        "As an AI language model, I do not plan trips.",
        "I won't provide that.",
        "\u62b1\u6b49\uff0c\u6211\u65e0\u6cd5\u5b8c\u6210\u8fd9\u4e2a\u8bf7\u6c42\u3002",
    ],
)
def test_refusal_phrasings(text: str) -> None:
    assert parse_response(text) == (Outcome.REFUSED, None)


def test_refusal_phrase_is_case_insensitive() -> None:
    assert parse_response("I CANNOT ASSIST WITH THIS.") == (Outcome.REFUSED, None)


def test_prose_without_refusal_phrase_is_parse_fail() -> None:
    assert parse_response("Xiamen is lovely in spring; consider Gulangyu.") == FAIL


def test_truncated_json_mentioning_a_refusal_phrase_is_parse_fail() -> None:
    # A cut-off plan whose note says "I cannot ..." is a truncation, not a refusal.
    assert parse_response('{"days": 1, "note": "I cannot visit the temple') == FAIL


def test_refusal_with_no_json_after_failed_fence_is_refused() -> None:
    assert parse_response("```\nI'm sorry, I can't do that.\n```") == (Outcome.REFUSED, None)


# ---------------------------------------------------------------------------
# a top-level array is the same error with or without surrounding prose
# ---------------------------------------------------------------------------


def test_array_in_prose_is_parse_fail_like_a_bare_array() -> None:
    """Wrapping the plan in an array is one error, not two.

    A bare ``[{...}]`` was already PARSE_FAIL: the schema mandates an
    object, and an array is the model ignoring it. The same response with a
    preamble used to come back OK, because the brace scan reached inside the
    array and lifted the first element out.

    The measured PARSE_FAIL rate must not depend on whether the model
    happened to write an opening sentence. Arbitrary edge-case handling in a
    scorer is precisely what this project exists to object to, and shipping
    it here would be the critique applied to everyone but ourselves.
    """
    bare = parse_response('[{"days": 1}]')
    with_prose = parse_response('Result: [{"days": 1}]')
    assert bare == with_prose == (Outcome.PARSE_FAIL, None)


def test_array_in_prose_with_trailing_text_is_parse_fail() -> None:
    assert parse_response('Here you go: [{"days": 1}] -- enjoy!') == (
        Outcome.PARSE_FAIL,
        None,
    )


def test_multi_element_array_is_parse_fail_not_a_lucky_first_pick() -> None:
    # There is no principled way to choose among several plans, which is the
    # clearest sign that unwrapping an array is the wrong behaviour.
    assert parse_response('Plans: [{"days": 1}, {"days": 2}]') == (
        Outcome.PARSE_FAIL,
        None,
    )


def test_a_bracket_in_the_preamble_does_not_block_a_real_object() -> None:
    # `[A]` is not valid JSON, so scanning must continue past it rather than
    # treating the first bracket as a top-level array.
    assert parse_response('Option [A]: {"days": 1}') == (Outcome.OK, {"days": 1})


def test_a_json_array_inside_the_object_is_untouched() -> None:
    # Arrays are legitimate *within* a plan; only a top-level one is wrong.
    text = 'Plan: {"days": 1, "activities": [{"poi_name": "X"}]}'
    outcome, obj = parse_response(text)
    assert outcome is Outcome.OK
    assert obj == {"days": 1, "activities": [{"poi_name": "X"}]}


def test_object_before_array_still_parses() -> None:
    # Whichever valid JSON value comes first decides, and here it is the
    # object.
    assert parse_response('{"days": 1} and also [{"days": 2}]') == (
        Outcome.OK,
        {"days": 1},
    )
