"""Shared OpenF1 access (free, no key): cached requests and meeting lookup.

Used by race_weekend.py (schedules) and weather.py (past weather).
"""

from datetime import datetime
from typing import Any

from gp_trip import cache
from gp_trip.errors import UpstreamError
from gp_trip.http import get_json

OPENF1_URL = "https://api.openf1.org/v1"
SCHEDULE_TTL_SECONDS = 6 * 60 * 60  # schedules change rarely, but they do change
# "No results" can simply mean OpenF1 hasn't loaded something yet (e.g. a race that
# just finished), so an empty answer is remembered for much less time.
EMPTY_RESULT_TTL_SECONDS = 3 * 60 * 60


def fetch_list(endpoint: str, params: dict[str, Any], ttl_seconds: int = SCHEDULE_TTL_SECONDS) -> list[dict]:
    """GET one OpenF1 endpoint (cached). OpenF1 returns a JSON list of objects.

    A search with no results is not an empty list: OpenF1 answers HTTP 404
    {"detail": "No results found."}. We turn that back into [] so callers can
    treat "nothing found" as an ordinary answer. Empty answers are cached too,
    but only for EMPTY_RESULT_TTL_SECONDS.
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
        if not rows:
            ttl_seconds = min(ttl_seconds, EMPTY_RESULT_TTL_SECONDS)
        cache.put(namespace, params, rows, ttl_seconds)
    return rows


def fetch_meeting(circuit_key: int, year: int) -> dict | None:
    """The circuit's race meeting in that year, or None if it isn't on that calendar.

    OpenF1 also lists pre-season testing as a "meeting" at the same circuit
    (Bahrain hosts both), so testing is filtered out here.
    """
    meetings = fetch_list("meetings", {"year": year, "circuit_key": circuit_key})
    for meeting in meetings:
        if "testing" not in meeting["meeting_name"].lower():
            return meeting
    return None


def parse_time(text: str) -> datetime:
    """OpenF1 times look like '2027-10-08T03:00:00+00:00'."""
    return datetime.fromisoformat(text)
