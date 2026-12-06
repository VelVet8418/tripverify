"""EditWeights: the defaults are a modelling choice and the grid is validated."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tripverify.repair.weights import EditWeights


def test_weights_defaults() -> None:
    w = EditWeights()
    assert (w.shift_per_minute, w.change_day, w.drop_activity, w.grid_minutes) == (
        1,
        120,
        240,
        15,
    )


def test_dropping_costs_more_than_moving_a_whole_day() -> None:
    # A traveller would rather be moved than lose the stop; the defaults must
    # encode that ordering, whatever their exact values.
    w = EditWeights()
    assert w.drop_activity > w.change_day > w.shift_per_minute


def test_grid_must_divide_an_hour() -> None:
    with pytest.raises(ValidationError):
        EditWeights(grid_minutes=7)


@pytest.mark.parametrize("grid", [1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30, 60])
def test_every_divisor_of_an_hour_is_a_valid_grid(grid: int) -> None:
    assert EditWeights(grid_minutes=grid).grid_minutes == grid


@pytest.mark.parametrize("grid", [0, -15, 61, 90, 120])
def test_grid_outside_one_to_sixty_is_rejected(grid: int) -> None:
    with pytest.raises(ValidationError):
        EditWeights(grid_minutes=grid)


@pytest.mark.parametrize("field", ["shift_per_minute", "change_day", "drop_activity"])
def test_negative_weight_is_rejected(field: str) -> None:
    with pytest.raises(ValidationError):
        EditWeights(**{field: -1})


def test_zero_weights_are_legal() -> None:
    # "Moving is free" is a coherent preference, not malformed input.
    w = EditWeights(shift_per_minute=0, change_day=0, drop_activity=0)
    assert w.drop_activity == 0


def test_unknown_field_is_rejected() -> None:
    # A misspelt weight silently falling back to its default would change the
    # repair without any sign that the caller's setting was ignored.
    with pytest.raises(ValidationError):
        EditWeights(shift_per_minutes=2)  # type: ignore[call-arg]


def test_weights_are_frozen() -> None:
    w = EditWeights()
    with pytest.raises(ValidationError):
        w.drop_activity = 0  # type: ignore[misc]


def test_weights_round_trip_through_json() -> None:
    # Published results must report the weights that produced them, so the
    # weights have to survive serialisation exactly.
    w = EditWeights(change_day=90, grid_minutes=30)
    assert EditWeights.model_validate_json(w.model_dump_json()) == w
