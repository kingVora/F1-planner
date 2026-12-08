from datetime import date

import pytest

from gp_trip import trip_window
from gp_trip.errors import ToolInputError

FRIDAY = date(2027, 10, 8)
SUNDAY = date(2027, 10, 10)


def test_docstring_example_odd_spare_day_goes_after():
    window = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=6)
    assert window.outbound_date == date(2027, 10, 7)  # Thursday
    assert window.return_date == date(2027, 10, 12)  # Tuesday
    assert (window.days_before_weekend, window.days_after_weekend) == (1, 2)


def test_even_spare_days_are_split_evenly():
    window = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=7)
    assert window.outbound_date == date(2027, 10, 6)
    assert window.return_date == date(2027, 10, 12)
    assert (window.days_before_weekend, window.days_after_weekend) == (2, 2)


def test_trip_exactly_the_weekend_has_no_spare_days():
    window = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=3)
    assert (window.outbound_date, window.return_date) == (FRIDAY, SUNDAY)
    assert window.nights == 2


@pytest.mark.parametrize("days", [3, 4, 5, 6, 7, 10, 14])
def test_window_always_matches_days_and_nights(days):
    window = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days)
    assert (window.return_date - window.outbound_date).days + 1 == days
    assert window.nights == days - 1 == (window.return_date - window.outbound_date).days
    assert window.outbound_date <= FRIDAY and window.return_date >= SUNDAY


def test_window_crosses_a_month_boundary():
    window = trip_window.suggest_trip_window(date(2027, 5, 29), date(2027, 5, 31), days=6)
    assert window.outbound_date == date(2027, 5, 28)
    assert window.return_date == date(2027, 6, 2)


def test_trip_shorter_than_weekend_is_rejected_with_the_minimum():
    with pytest.raises(ToolInputError, match="at least 3 days"):
        trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=2)


def test_weekend_ending_before_it_starts_is_rejected():
    with pytest.raises(ToolInputError, match="before it starts"):
        trip_window.suggest_trip_window(SUNDAY, FRIDAY, days=5)


def test_zero_days_is_rejected():
    with pytest.raises(ToolInputError, match="at least 1 day"):
        trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=0)


# ---------- the note ----------

def test_note_always_mentions_overnight_flights():
    note = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=7).note
    assert "overnight or long-haul" in note


def test_note_for_spare_days_on_both_sides_is_only_the_general_sentence():
    note = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=7).note
    assert "miss the early sessions" not in note
    assert "race day" not in note


def test_note_warns_when_flying_out_on_the_first_weekend_day():
    # 4 days: 1 spare day, which goes after the race, so none before.
    window = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=4)
    assert window.days_before_weekend == 0
    assert "miss the early sessions" in window.note
    assert "race day" not in window.note


def test_note_warns_about_both_sides_for_a_weekend_only_trip():
    note = trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=3).note
    assert "miss the early sessions" in note
    assert "leaves well after the race ends" in note
    assert "overnight or long-haul" in note


def test_too_many_days_is_rejected():
    with pytest.raises(ToolInputError, match="longer than 60 days"):
        trip_window.suggest_trip_window(FRIDAY, SUNDAY, days=10_000_000)
