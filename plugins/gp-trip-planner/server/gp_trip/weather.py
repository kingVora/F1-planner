"""What the weather was like at a circuit's most recent race weekend (OpenF1 /weather).

This is observed weather from a past race, not a forecast. OpenF1 records
roughly one reading a minute, but only while a session is running, so the
numbers describe session hours (for a night race, the evening).

The tool returns summaries (min / max / average), never the raw readings.
"""

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from gp_trip import circuits
from gp_trip.openf1 import fetch_list, fetch_meeting, parse_time

LOOKBACK_YEARS = 3  # this year and the two before it
PAST_WEATHER_TTL_SECONDS = 7 * 24 * 60 * 60  # a finished weekend's readings never change


# ---------- output models ----------

class Range(BaseModel):
    min: float
    max: float
    avg: float


class WeatherStats(BaseModel):
    readings: int = Field(description="How many one-minute readings this summary is based on")
    air_temp_c: Range | None
    track_temp_c: Range | None
    humidity_pct: Range | None
    wind_speed_ms: Range | None
    rain_share_pct: float = Field(description="Share of readings during which it was raining")


class WeekendWeather(BaseModel):
    grand_prix_name: str
    circuit_key: int
    observed_year: int | None = Field(description="Season the readings come from; null if none was found")
    observed_first_day: date | None = Field(description="First day of the weekend the readings come from, local date")
    observed_last_day: date | None = Field(description="Last day of that weekend, local date")
    weekend: WeatherStats | None = Field(description="All sessions of that weekend together")
    race: WeatherStats | None = Field(description="The Race session alone (not the Sprint)")
    note: str = Field(description="Always tell the user this: where the numbers come from and what to do next")
    source: str = "OpenF1 (api.openf1.org)"


# ---------- summarising ----------

def _range(values: list[float]) -> Range | None:
    if not values:
        return None
    return Range(
        min=round(min(values), 1),
        max=round(max(values), 1),
        avg=round(sum(values) / len(values), 1),
    )


def _summarise(rows: list[dict]) -> WeatherStats | None:
    """Reduce raw readings to min / max / average per measurement."""
    if not rows:
        return None

    air = [row["air_temperature"] for row in rows if "air_temperature" in row]
    humidity = [row["humidity"] for row in rows if "humidity" in row]
    wind = [row["wind_speed"] for row in rows if "wind_speed" in row]

    # OpenF1 sometimes reports a track temperature of exactly 0.0 when the
    # sensor drops out (seen at a 30 degree Singapore race). Leave those out.
    track = [row["track_temperature"] for row in rows if row.get("track_temperature", 0) != 0]

    raining = [row for row in rows if row.get("rainfall", 0) > 0]

    return WeatherStats(
        readings=len(rows),
        air_temp_c=_range(air),
        track_temp_c=_range(track),
        humidity_pct=_range(humidity),
        wind_speed_ms=_range(wind),
        rain_share_pct=round(100 * len(raining) / len(rows), 1),
    )


# ---------- finding the weekend ----------

def _latest_finished_weekend(circuit: circuits.Circuit, now: datetime) -> tuple[dict, list[dict]] | None:
    """The circuit's most recent finished race that has weather readings, newest first.

    Returns (meeting, weather rows), or None if none of the last LOOKBACK_YEARS
    seasons has any (no race there, a new venue, a cancelled race).
    """
    for year in range(now.year, now.year - LOOKBACK_YEARS, -1):
        meeting = fetch_meeting(circuit.circuit_key, year)
        if meeting is None or meeting.get("is_cancelled"):
            continue
        if parse_time(meeting["date_end"]) >= now:
            continue  # not finished yet, so no complete record

        rows = fetch_list("weather", {"meeting_key": meeting["meeting_key"]}, PAST_WEATHER_TTL_SECONDS)
        if rows:
            return meeting, rows
    return None


def _race_rows(meeting: dict, rows: list[dict]) -> list[dict]:
    """The readings taken during the Race session (not the Sprint)."""
    sessions = fetch_list("sessions", {"meeting_key": meeting["meeting_key"]})
    for session in sessions:
        if session["session_name"] == "Race":
            return [row for row in rows if row["session_key"] == session["session_key"]]
    return []


# ---------- the tool ----------

def get_race_weekend_weather(grand_prix: str, now: datetime | None = None) -> WeekendWeather:
    """Observed weather at the circuit's most recent race weekend.

    `now` exists so tests can fix the date.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    circuit = circuits.find_circuit(grand_prix)
    found = _latest_finished_weekend(circuit, now)

    if found is None:
        return WeekendWeather(
            grand_prix_name=circuit.grand_prix_name,
            circuit_key=circuit.circuit_key,
            observed_year=None,
            observed_first_day=None,
            observed_last_day=None,
            weekend=None,
            race=None,
            note=(
                f"OpenF1 has no weather record for {circuit.grand_prix_name} in the last "
                f"{LOOKBACK_YEARS} seasons. Search the web for the typical weather at the circuit "
                "in the race month, and tell the user it is a general estimate, not measured data."
            ),
        )

    meeting, rows = found
    zone = ZoneInfo(circuit.timezone)
    first_day = parse_time(meeting["date_start"]).astimezone(zone).date()
    last_day = parse_time(meeting["date_end"]).astimezone(zone).date()

    return WeekendWeather(
        grand_prix_name=circuit.grand_prix_name,
        circuit_key=circuit.circuit_key,
        observed_year=meeting["year"],
        observed_first_day=first_day,
        observed_last_day=last_day,
        weekend=_summarise(rows),
        race=_summarise(_race_rows(meeting, rows)),
        note=(
            f"Observed during the sessions of the race weekend of {first_day} to {last_day}, "
            "not a forecast. Readings are taken only while sessions run, so they cover session "
            "hours (evening for a night race). Races move within the calendar: if the planned "
            "race falls in a different month, conditions may differ noticeably."
        ),
    )
