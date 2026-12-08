"""Race weekend dates and session times, from OpenF1 (free, no key).

circuits.json deliberately holds no dates, because they change every season.
This module is the live side: it finds the circuit in circuits.json, asks
OpenF1 for that circuit's meeting and sessions, and converts the times to the
circuit's local time using the timezone from circuits.json.

Why not use OpenF1's own local times? Its gmt_offset is a placeholder for
future seasons (e.g. 2027 Singapore says +09:00, the real offset is +08:00),
so we compute local time ourselves, and every result carries a
reminder to confirm the times.
"""

from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from gp_trip import cache, circuits
from gp_trip.errors import ToolInputError, UpstreamError
from gp_trip.http import get_json

OPENF1_URL = "https://api.openf1.org/v1"
SCHEDULE_TTL_SECONDS = 6 * 60 * 60  # schedules change rarely, but they do change


# ---------- output models ----------

class Session(BaseModel):
    name: str = Field(description="e.g. 'Practice 1', 'Qualifying', 'Sprint', 'Race'")
    start_local: datetime = Field(description="Start in the circuit's local time")
    end_local: datetime = Field(description="End in the circuit's local time")
    start_utc: datetime


class RaceWeekend(BaseModel):
    grand_prix_name: str
    circuit_key: int
    year: int
    timezone: str = Field(description="IANA timezone of the circuit; all *_local fields use it")
    first_day_local: date = Field(description="First day of the race weekend, local date")
    last_day_local: date = Field(description="Last day of the race weekend, local date")
    sessions: list[Session] = Field(description="In chronological order")
    times_note: str = Field(
        description="Always tell the user this: the times are provisional and must be confirmed"
    )
    source: str = "OpenF1 (api.openf1.org)"


# ---------- OpenF1 requests ----------

def _fetch_list(endpoint: str, params: dict[str, Any]) -> list[dict]:
    """GET one OpenF1 endpoint (cached). OpenF1 returns a JSON list of objects.

    A search with no results is not an empty list: OpenF1 answers HTTP 404
    {"detail": "No results found."}. We turn that back into [] so callers can
    treat "nothing found" as an ordinary answer (and cache it).
    """
    namespace = f"openf1_{endpoint}"
    rows = cache.get(namespace, params)
    if rows is None:
        try:
            rows = get_json(f"{OPENF1_URL}/{endpoint}", params)
        except UpstreamError as error:
            if error.status_code != 404:
                raise
            rows = []
        if not isinstance(rows, list):
            raise UpstreamError(f"OpenF1 /{endpoint} returned an unexpected response shape")
        cache.put(namespace, params, rows, SCHEDULE_TTL_SECONDS)
    return rows


def _fetch_meeting(circuit_key: int, year: int) -> dict | None:
    """The circuit's race meeting in that year, or None if it isn't on that calendar.

    OpenF1 also lists pre-season testing as a "meeting" at the same circuit
    (Bahrain hosts both), so testing is filtered out here.
    """
    meetings = _fetch_list("meetings", {"year": year, "circuit_key": circuit_key})
    for meeting in meetings:
        if "testing" not in meeting["meeting_name"].lower():
            return meeting
    return None


def _parse_time(text: str) -> datetime:
    """OpenF1 times look like '2027-10-08T03:00:00+00:00'."""
    return datetime.fromisoformat(text)


def _meeting_end(meeting: dict) -> datetime:
    return _parse_time(meeting["date_end"])


def _pick_next_meeting(circuit: circuits.Circuit, now: datetime) -> dict:
    """The circuit's next race that hasn't finished yet: this year's, else next year's.
    A cancelled race is skipped, so we move on to the following year."""
    for year in (now.year, now.year + 1):
        meeting = _fetch_meeting(circuit.circuit_key, year)
        if meeting is None or meeting.get("is_cancelled"):
            continue
        if _meeting_end(meeting) >= now:
            return meeting
    raise ToolInputError(
        f"OpenF1 has no upcoming {circuit.grand_prix_name} in {now.year} or {now.year + 1} yet. "
        "Pass a year to look at a specific season."
    )


# ---------- time handling ----------

def _parse_gmt_offset(text: str) -> timedelta:
    """OpenF1 writes offsets like '09:00:00' or '-05:00:00'."""
    sign = -1 if text.startswith("-") else 1
    hours, minutes, seconds = text.lstrip("+-").split(":")
    return sign * timedelta(hours=int(hours), minutes=int(minutes), seconds=int(seconds))


def _times_note(meeting: dict, zone: ZoneInfo, has_sessions: bool) -> str:
    """The warning that goes with every result.

    OpenF1 fills in session times long before the organisers publish the real
    timetable, and nothing in its data says which times are real. So every
    result is treated as provisional. We add detail when OpenF1 shows signs of
    placeholders: no sessions at all, or a UTC offset that disagrees with the
    circuit's real timezone (the clearest giveaway).
    """
    note = (
        "Session times from OpenF1 are provisional until the organisers publish the official "
        "timetable. Confirm them on the official F1 site before booking."
    )

    if not has_sessions:
        note += " OpenF1 lists no sessions for this race yet, so only the weekend dates are known."
        return note

    weekend_start = _parse_time(meeting["date_start"])
    real_offset = weekend_start.astimezone(zone).utcoffset()
    openf1_offset = _parse_gmt_offset(meeting["gmt_offset"])
    if real_offset != openf1_offset:
        note += " OpenF1's UTC offset for this race disagrees with the circuit's real timezone, so these times are placeholders."

    return note


def _build_session(row: dict, zone: ZoneInfo) -> Session:
    start = _parse_time(row["date_start"])
    end = _parse_time(row["date_end"])
    return Session(
        name=row["session_name"],
        start_local=start.astimezone(zone),
        end_local=end.astimezone(zone),
        start_utc=start,
    )


# ---------- the tool ----------

def get_race_weekend(grand_prix: str, year: int | None = None, now: datetime | None = None) -> RaceWeekend:
    """Dates and session times for a Grand Prix.

    With no year, returns the circuit's next race that hasn't finished.
    `now` exists so tests can fix the date.
    """
    if now is None:
        now = datetime.now(timezone.utc)

    circuit = circuits.find_circuit(grand_prix)
    zone = ZoneInfo(circuit.timezone)

    if year is None:
        meeting = _pick_next_meeting(circuit, now)
    else:
        meeting = _fetch_meeting(circuit.circuit_key, year)
        if meeting is None:
            raise ToolInputError(f"OpenF1 has no {circuit.grand_prix_name} in {year}.")

    if meeting.get("is_cancelled"):
        raise ToolInputError(f"OpenF1 marks the {meeting['year']} {circuit.grand_prix_name} as cancelled.")

    session_rows = _fetch_list("sessions", {"meeting_key": meeting["meeting_key"]})
    sessions = [_build_session(row, zone) for row in session_rows]
    sessions.sort(key=lambda session: session.start_utc)

    first_day = _parse_time(meeting["date_start"]).astimezone(zone).date()
    last_day = _parse_time(meeting["date_end"]).astimezone(zone).date()

    return RaceWeekend(
        grand_prix_name=circuit.grand_prix_name,
        circuit_key=circuit.circuit_key,
        year=meeting["year"],
        timezone=circuit.timezone,
        first_day_local=first_day,
        last_day_local=last_day,
        sessions=sessions,
        times_note=_times_note(meeting, zone, has_sessions=bool(sessions)),
    )
