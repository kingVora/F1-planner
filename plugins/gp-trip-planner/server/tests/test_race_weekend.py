from datetime import date, datetime, timezone

import httpx
import pytest
import respx

from gp_trip import race_weekend
from gp_trip.errors import ToolInputError, UpstreamError

MEETINGS_URL = f"{race_weekend.OPENF1_URL}/meetings"
SESSIONS_URL = f"{race_weekend.OPENF1_URL}/sessions"

# Real OpenF1 data for Singapore (circuit 61), trimmed to the fields we read.
MEETING_2027 = {
    "meeting_key": 1327, "meeting_name": "Singapore Grand Prix", "year": 2027, "circuit_key": 61, "is_cancelled": False,
    "gmt_offset": "09:00:00",  # placeholder: Singapore is +08:00
    "date_start": "2027-10-08T03:00:00+00:00", "date_end": "2027-10-10T08:00:00+00:00",
}
SESSIONS_2027 = [
    # Deliberately out of order: the tool must sort them.
    {"session_name": "Race", "date_start": "2027-10-10T06:00:00+00:00", "date_end": "2027-10-10T08:00:00+00:00"},
    {"session_name": "Practice 1", "date_start": "2027-10-08T03:00:00+00:00", "date_end": "2027-10-08T04:00:00+00:00"},
]

MEETING_2026 = {
    "meeting_key": 1296, "meeting_name": "Singapore Grand Prix", "year": 2026, "circuit_key": 61, "is_cancelled": False,
    "gmt_offset": "08:00:00",  # correct
    "date_start": "2026-10-09T08:30:00+00:00", "date_end": "2026-10-11T14:00:00+00:00",
}
SESSIONS_2026 = [
    {"session_name": "Race", "date_start": "2026-10-11T12:00:00+00:00", "date_end": "2026-10-11T14:00:00+00:00"},
]

NOT_FOUND = {"detail": "No results found."}  # what OpenF1 really sends for an empty search

NOW = datetime(2026, 12, 8, tzinfo=timezone.utc)  # 2026 season is over


def mock_singapore():
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 61}).respond(json=[MEETING_2027])
    respx.get(MEETINGS_URL, params={"year": 2026, "circuit_key": 61}).respond(json=[MEETING_2026])
    respx.get(SESSIONS_URL, params={"meeting_key": 1327}).respond(json=SESSIONS_2027)
    respx.get(SESSIONS_URL, params={"meeting_key": 1296}).respond(json=SESSIONS_2026)


@respx.mock
def test_next_race_skips_a_finished_season():
    mock_singapore()
    weekend = race_weekend.get_race_weekend("Singapore GP", now=NOW)
    assert weekend.year == 2027
    assert weekend.circuit_key == 61
    assert weekend.timezone == "Asia/Singapore"


@respx.mock
def test_local_times_use_our_timezone_not_openf1_offset():
    mock_singapore()
    weekend = race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)
    race = weekend.sessions[-1]
    assert race.name == "Race"
    # 06:00 UTC is 14:00 in Singapore (+08), not 15:00 as OpenF1's +09 would give.
    assert race.start_local.hour == 14
    assert race.start_local.utcoffset().total_seconds() == 8 * 3600
    assert race.start_utc.hour == 6


@respx.mock
def test_sessions_are_sorted_and_days_are_local():
    mock_singapore()
    weekend = race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)
    assert [s.name for s in weekend.sessions] == ["Practice 1", "Race"]
    assert weekend.first_day_local == date(2027, 10, 8)
    assert weekend.last_day_local == date(2027, 10, 10)


@respx.mock
def test_every_result_carries_the_confirm_note():
    mock_singapore()
    weekend = race_weekend.get_race_weekend("Singapore GP", year=2026, now=datetime(2026, 6, 1, tzinfo=timezone.utc))
    # 2026 data has a correct offset and the season is current: still provisional.
    assert "provisional" in weekend.times_note
    assert "Confirm them on the official F1 site" in weekend.times_note
    assert "placeholders" not in weekend.times_note


@respx.mock
def test_offset_mismatch_adds_placeholder_detail():
    mock_singapore()
    weekend = race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)
    assert "Confirm them on the official F1 site" in weekend.times_note
    assert "disagrees" in weekend.times_note
    assert "placeholders" in weekend.times_note


@respx.mock
def test_matching_offset_in_a_future_year_is_still_provisional():
    # The case from review: a template whose offset happens to be right.
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 61}).respond(
        json=[{**MEETING_2027, "gmt_offset": "08:00:00"}]
    )
    respx.get(SESSIONS_URL, params={"meeting_key": 1327}).respond(json=SESSIONS_2027)
    weekend = race_weekend.get_race_weekend("Singapore GP", year=2027, now=datetime(2027, 3, 1, tzinfo=timezone.utc))
    assert "provisional" in weekend.times_note
    assert "disagrees" not in weekend.times_note


@respx.mock
def test_no_upcoming_race_is_a_clear_error():
    respx.get(MEETINGS_URL).respond(status_code=404, json=NOT_FOUND)
    with pytest.raises(ToolInputError, match="no upcoming Singapore Grand Prix"):
        race_weekend.get_race_weekend("Singapore GP", now=NOW)


@respx.mock
def test_year_without_a_race_is_a_clear_error():
    respx.get(MEETINGS_URL, params={"year": 2030, "circuit_key": 61}).respond(status_code=404, json=NOT_FOUND)
    with pytest.raises(ToolInputError, match="no Singapore Grand Prix in 2030"):
        race_weekend.get_race_weekend("Singapore GP", year=2030, now=NOW)


@respx.mock
def test_cancelled_race_is_reported():
    cancelled = {**MEETING_2027, "is_cancelled": True}
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 61}).respond(json=[cancelled])
    with pytest.raises(ToolInputError, match="cancelled"):
        race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)


def test_unknown_grand_prix_uses_circuit_lookup_error():
    with respx.mock(assert_all_called=False):
        with pytest.raises(ToolInputError, match="Known Grands Prix"):
            race_weekend.get_race_weekend("Atlantis", now=NOW)


@respx.mock
def test_openf1_failure_becomes_upstream_error():
    respx.get(MEETINGS_URL).respond(status_code=500)
    with pytest.raises(UpstreamError):
        race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)


@respx.mock
def test_unexpected_response_shape_is_rejected():
    respx.get(MEETINGS_URL).respond(json={"detail": "oops"})
    with pytest.raises(UpstreamError, match="unexpected response shape"):
        race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)


@respx.mock
def test_results_are_cached():
    mock_singapore()
    race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)
    race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)
    assert respx.calls.call_count == 2  # one meetings call + one sessions call, not four


@pytest.mark.parametrize("offset, hours", [("09:00:00", 9), ("-05:00:00", -5), ("00:00:00", 0), ("05:30:00", 5.5)])
def test_parse_gmt_offset(offset, hours):
    assert race_weekend._parse_gmt_offset(offset).total_seconds() == hours * 3600


# ---------- cases found in review ----------

BAHRAIN_TESTING = {
    "meeting_key": 1309, "meeting_name": "Pre-Season Testing", "year": 2027, "circuit_key": 63,
    "is_cancelled": False, "gmt_offset": "03:00:00",
    "date_start": "2027-02-24T07:00:00+00:00", "date_end": "2027-02-26T15:00:00+00:00",
}
BAHRAIN_RACE = {
    "meeting_key": 1310, "meeting_name": "Bahrain Grand Prix", "year": 2027, "circuit_key": 63,
    "is_cancelled": False, "gmt_offset": "03:00:00",
    "date_start": "2027-03-12T10:00:00+00:00", "date_end": "2027-03-14T15:00:00+00:00",
}
BAHRAIN_SESSION = {"session_name": "Race", "date_start": "2027-03-14T15:00:00+00:00", "date_end": "2027-03-14T17:00:00+00:00"}


@respx.mock
def test_testing_meeting_is_ignored_even_when_listed_first():
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 63}).respond(
        json=[BAHRAIN_TESTING, BAHRAIN_RACE]
    )
    respx.get(SESSIONS_URL, params={"meeting_key": 1310}).respond(json=[BAHRAIN_SESSION])
    weekend = race_weekend.get_race_weekend("Bahrain GP", year=2027, now=NOW)
    assert weekend.first_day_local == date(2027, 3, 12)


@respx.mock
def test_only_testing_listed_means_no_race():
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 63}).respond(json=[BAHRAIN_TESTING])
    with pytest.raises(ToolInputError, match="no Bahrain Grand Prix in 2027"):
        race_weekend.get_race_weekend("Bahrain GP", year=2027, now=NOW)


@respx.mock
def test_no_race_this_year_falls_through_to_next_year():
    # Portugal: not on the 2026 calendar (OpenF1 answers 404), back in 2027.
    portugal = {**MEETING_2027, "meeting_key": 1400, "circuit_key": 147, "meeting_name": "Portuguese Grand Prix",
                "gmt_offset": "01:00:00"}
    respx.get(MEETINGS_URL, params={"year": 2026, "circuit_key": 147}).respond(status_code=404, json=NOT_FOUND)
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 147}).respond(json=[portugal])
    respx.get(SESSIONS_URL, params={"meeting_key": 1400}).respond(json=SESSIONS_2027)
    weekend = race_weekend.get_race_weekend("Portuguese GP", now=NOW)
    assert weekend.year == 2027


@respx.mock
def test_cancelled_upcoming_race_is_skipped_for_next_year():
    cancelled_2026 = {**MEETING_2026, "is_cancelled": True,
                      "date_end": "2027-01-01T00:00:00+00:00"}  # still "upcoming" at NOW
    respx.get(MEETINGS_URL, params={"year": 2026, "circuit_key": 61}).respond(json=[cancelled_2026])
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 61}).respond(json=[MEETING_2027])
    respx.get(SESSIONS_URL, params={"meeting_key": 1327}).respond(json=SESSIONS_2027)
    weekend = race_weekend.get_race_weekend("Singapore GP", now=datetime(2026, 12, 1, tzinfo=timezone.utc))
    assert weekend.year == 2027


@respx.mock
def test_other_http_errors_are_not_treated_as_empty():
    respx.get(MEETINGS_URL).respond(status_code=403, json={"detail": "forbidden"})
    with pytest.raises(UpstreamError):
        race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)


@respx.mock
def test_meeting_without_sessions_is_flagged():
    respx.get(MEETINGS_URL, params={"year": 2027, "circuit_key": 61}).respond(json=[MEETING_2027])
    respx.get(SESSIONS_URL, params={"meeting_key": 1327}).respond(status_code=404, json=NOT_FOUND)
    weekend = race_weekend.get_race_weekend("Singapore GP", year=2027, now=NOW)
    assert weekend.sessions == []
    assert "lists no sessions" in weekend.times_note
