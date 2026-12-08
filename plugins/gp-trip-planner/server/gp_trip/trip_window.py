"""Pick outbound and return dates around a race weekend. Pure date arithmetic."""

from datetime import date, timedelta

from pydantic import BaseModel, Field

from gp_trip.errors import ToolInputError


# Also the upper limit on the tool's `days`; stops absurd values from overflowing date arithmetic.
MAX_TRIP_DAYS = 60


class TripWindow(BaseModel):
    outbound_date: date = Field(description=(
        "Day you fly out from home: pass to search_flights. Also the hotel check-in day, "
        "or the next day if the flight lands then."
    ))
    return_date: date = Field(description="Day you fly home: pass to search_flights; hotel check-out")
    days: int = Field(description="Calendar days, counting the days you fly out and fly home")
    nights: int = Field(description="Hotel nights, for plan_budget (days - 1)")
    days_before_weekend: int = Field(description="Spare days before the first race-weekend day")
    days_after_weekend: int = Field(description="Spare days after the last race-weekend day")
    note: str = Field(description="Always tell the user this: risks of these dates and what to check")


def _build_note(days_before: int, days_after: int) -> str:
    """Warnings for tight trips. Dates assume you land the day you fly out, which
    overnight and long-haul flights break, so that sentence is always included."""
    parts = []
    if days_before == 0:
        parts.append(
            "You travel out on the first day of the race weekend, so you may miss the early sessions."
        )
    if days_after == 0:
        parts.append(
            "You return on race day; check that your flight leaves well after the race ends."
        )
    parts.append(
        "These dates assume you arrive the day you fly out. For an overnight or long-haul flight, "
        "check the arrival time and fly out a day earlier if needed."
    )
    return " ".join(parts)


def suggest_trip_window(first_day: date, last_day: date, days: int) -> TripWindow:
    """Centre a trip of `days` calendar days on the race weekend.

    The trip must at least cover the weekend: be there on its first day and
    leave on its last. Any spare days are split before and after; when they can't be
    split evenly, the extra day goes after the race (rest and sightseeing).

    Example: weekend Fri 8 Oct - Sun 10 Oct (3 days), trip of 6 days.
    Spare = 3, so 1 day before and 2 after: fly out Thu 7 Oct, fly home Tue 12 Oct.
    """
    if last_day < first_day:
        raise ToolInputError(f"The weekend ends ({last_day}) before it starts ({first_day}).")
    if days < 1:
        raise ToolInputError("A trip needs at least 1 day.")
    if days > MAX_TRIP_DAYS:
        raise ToolInputError(f"Trips longer than {MAX_TRIP_DAYS} days aren't supported.")

    weekend_days = (last_day - first_day).days + 1
    if days < weekend_days:
        raise ToolInputError(
            f"The race weekend alone spans {weekend_days} days ({first_day} to {last_day}), "
            f"so a {days}-day trip can't cover it. Use at least {weekend_days} days."
        )

    spare_days = days - weekend_days
    days_before = spare_days // 2  # whole-number division: the odd day is left for "after"
    days_after = spare_days - days_before

    return TripWindow(
        outbound_date=first_day - timedelta(days=days_before),
        return_date=last_day + timedelta(days=days_after),
        days=days,
        nights=days - 1,
        days_before_weekend=days_before,
        days_after_weekend=days_after,
        note=_build_note(days_before, days_after),
    )
