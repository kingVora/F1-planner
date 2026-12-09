from datetime import date, datetime, timezone

import pytest
import respx

from gp_trip import openf1, weather
from gp_trip.errors import ToolInputError, UpstreamError

MEETINGS_URL = f"{openf1.OPENF1_URL}/meetings"
SESSIONS_URL = f"{openf1.OPENF1_URL}/sessions"
WEATHER_URL = f"{openf1.OPENF1_URL}/weather"

NOT_FOUND = {"detail": "No results found."}
NOW = datetime(2026, 12, 9, tzinfo=timezone.utc)


def meeting(year, meeting_key, **changes):
    base = {
        "meeting_key": meeting_key, "meeting_name": "Singapore Grand Prix", "year": year,
        "circuit_key": 61, "is_cancelled": False,
        "date_start": f"{year}-10-09T08:00:00+00:00", "date_end": f"{year}-10-11T14:00:00+00:00",
    }
    return {**base, **changes}


def reading(session_key, air=30.0, track=40.0, humidity=70.0, wind=1.0, rain=0):
    return {
        "session_key": session_key, "air_temperature": air, "track_temperature": track,
        "humidity": humidity, "wind_speed": wind, "rainfall": rain,
    }


# Practice (session 1) and Race (session 2) readings.
READINGS_2026 = [
    reading(1, air=32.0, track=50.0, humidity=60.0, wind=2.0),
    reading(1, air=30.0, track=0.0, humidity=80.0, wind=4.0),  # track sensor dropout
    reading(2, air=28.0, track=40.0, humidity=90.0, wind=0.0, rain=1),
    reading(2, air=28.0, track=42.0, humidity=90.0, wind=0.0),
]
SESSIONS_2026 = [
    {"session_key": 1, "session_name": "Sprint"},
    {"session_key": 2, "session_name": "Race"},
]


def mock_year(year, meeting_key, readings=None, sessions=None, **meeting_changes):
    respx.get(MEETINGS_URL, params={"year": year, "circuit_key": 61}).respond(
        json=[meeting(year, meeting_key, **meeting_changes)]
    )
    if readings is None:
        respx.get(WEATHER_URL, params={"meeting_key": meeting_key}).respond(status_code=404, json=NOT_FOUND)
    else:
        respx.get(WEATHER_URL, params={"meeting_key": meeting_key}).respond(json=readings)
    respx.get(SESSIONS_URL, params={"meeting_key": meeting_key}).respond(json=sessions or [])


def mock_no_meeting(year):
    respx.get(MEETINGS_URL, params={"year": year, "circuit_key": 61}).respond(status_code=404, json=NOT_FOUND)


# ---------- summarising ----------

def test_summary_has_min_max_avg_and_rain_share():
    stats = weather._summarise(READINGS_2026)
    assert stats.readings == 4
    assert (stats.air_temp_c.min, stats.air_temp_c.max, stats.air_temp_c.avg) == (28.0, 32.0, 29.5)
    assert (stats.humidity_pct.min, stats.humidity_pct.max) == (60.0, 90.0)
    assert stats.wind_speed_ms.max == 4.0
    assert stats.rain_share_pct == 25.0  # 1 of 4 readings


def test_zero_track_temperature_is_dropped():
    stats = weather._summarise(READINGS_2026)
    assert stats.track_temp_c.min == 40.0  # not 0.0
    assert stats.track_temp_c.avg == 44.0  # (50 + 40 + 42) / 3


def test_summary_of_no_readings_is_none():
    assert weather._summarise([]) is None


def test_missing_fields_are_skipped_not_crashed_on():
    stats = weather._summarise([{"session_key": 1, "air_temperature": 30.0}])
    assert stats.air_temp_c.avg == 30.0
    assert stats.track_temp_c is None
    assert stats.rain_share_pct == 0.0


# ---------- the tool ----------

@respx.mock
def test_weekend_and_race_summaries():
    mock_year(2026, 1296, READINGS_2026, SESSIONS_2026)
    result = weather.get_race_weekend_weather("Singapore GP", now=NOW)
    assert result.observed_year == 2026
    assert result.weekend.readings == 4
    # Race session only: the two readings with session_key 2, and the Sprint is ignored.
    assert result.race.readings == 2
    assert result.race.rain_share_pct == 50.0
    assert "not a forecast" in result.note


@respx.mock
def test_unfinished_meeting_is_skipped_for_the_year_before():
    mock_year(2026, 1296, READINGS_2026, SESSIONS_2026, date_end="2026-12-20T14:00:00+00:00")  # after NOW
    mock_year(2025, 1200, READINGS_2026, SESSIONS_2026)
    result = weather.get_race_weekend_weather("Singapore GP", now=NOW)
    assert result.observed_year == 2025


@respx.mock
def test_year_without_weather_falls_back_to_earlier_year():
    mock_year(2026, 1296, readings=None)  # meeting exists, weather 404
    mock_year(2025, 1200, READINGS_2026, SESSIONS_2026)
    assert weather.get_race_weekend_weather("Singapore GP", now=NOW).observed_year == 2025


@respx.mock
def test_cancelled_race_is_skipped():
    mock_year(2026, 1296, READINGS_2026, SESSIONS_2026, is_cancelled=True)
    mock_year(2025, 1200, READINGS_2026, SESSIONS_2026)
    assert weather.get_race_weekend_weather("Singapore GP", now=NOW).observed_year == 2025


@respx.mock
def test_nothing_in_three_seasons_points_to_web_search():
    for year in (2026, 2025, 2024):
        mock_no_meeting(year)
    result = weather.get_race_weekend_weather("Singapore GP", now=NOW)
    assert result.observed_year is None
    assert result.weekend is None and result.race is None
    assert "last 3 seasons" in result.note
    assert "Search the web" in result.note
    assert "general estimate" in result.note


@respx.mock
def test_search_stops_after_three_seasons():
    for year in (2026, 2025, 2024):
        mock_no_meeting(year)
    # 2023 is deliberately not mocked: respx would fail the test if it were requested.
    weather.get_race_weekend_weather("Singapore GP", now=NOW)


@respx.mock
def test_race_summary_is_none_without_a_race_session():
    mock_year(2026, 1296, READINGS_2026, sessions=[{"session_key": 1, "session_name": "Sprint"}])
    result = weather.get_race_weekend_weather("Singapore GP", now=NOW)
    assert result.weekend is not None
    assert result.race is None


@respx.mock
def test_results_are_cached():
    mock_year(2026, 1296, READINGS_2026, SESSIONS_2026)
    weather.get_race_weekend_weather("Singapore GP", now=NOW)
    weather.get_race_weekend_weather("Singapore GP", now=NOW)
    assert respx.calls.call_count == 3  # meetings + weather + sessions, once each


@respx.mock
def test_openf1_failure_becomes_upstream_error():
    respx.get(MEETINGS_URL).respond(status_code=500)
    with pytest.raises(UpstreamError):
        weather.get_race_weekend_weather("Singapore GP", now=NOW)


def test_unknown_grand_prix_uses_circuit_lookup_error():
    with respx.mock(assert_all_called=False):
        with pytest.raises(ToolInputError, match="Known Grands Prix"):
            weather.get_race_weekend_weather("Atlantis", now=NOW)


@respx.mock
def test_result_names_the_dates_it_observed():
    mock_year(2026, 1296, READINGS_2026, SESSIONS_2026)
    result = weather.get_race_weekend_weather("Singapore GP", now=NOW)
    # The meeting runs 2026-10-09 08:00 UTC to 2026-10-11 14:00 UTC; Singapore is UTC+8.
    assert result.observed_first_day == date(2026, 10, 9)
    assert result.observed_last_day == date(2026, 10, 11)
    assert "2026-10-09 to 2026-10-11" in result.note
    assert "different month" in result.note


@respx.mock
def test_local_dates_can_differ_from_utc_dates():
    mock_year(2026, 1296, READINGS_2026, SESSIONS_2026,
              date_start="2026-10-09T20:00:00+00:00", date_end="2026-10-11T18:00:00+00:00")
    result = weather.get_race_weekend_weather("Singapore GP", now=NOW)
    assert result.observed_first_day == date(2026, 10, 10)  # 20:00 UTC is 04:00 next day in Singapore
    assert result.observed_last_day == date(2026, 10, 12)


def test_empty_results_are_cached_for_less_time_than_data(monkeypatch):
    stored_ttls = {}
    monkeypatch.setattr(openf1.cache, "get", lambda namespace, params: None)
    monkeypatch.setattr(
        openf1.cache, "put", lambda namespace, params, value, ttl: stored_ttls.update({bool(value): ttl})
    )
    with respx.mock:
        respx.get(WEATHER_URL, params={"meeting_key": 1}).respond(status_code=404, json=NOT_FOUND)
        respx.get(WEATHER_URL, params={"meeting_key": 2}).respond(json=READINGS_2026)
        openf1.fetch_list("weather", {"meeting_key": 1}, weather.PAST_WEATHER_TTL_SECONDS)
        openf1.fetch_list("weather", {"meeting_key": 2}, weather.PAST_WEATHER_TTL_SECONDS)
    assert stored_ttls[False] == openf1.EMPTY_RESULT_TTL_SECONDS
    assert stored_ttls[True] == weather.PAST_WEATHER_TTL_SECONDS
