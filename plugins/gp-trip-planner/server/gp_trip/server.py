"""MCP tool registrations. Logic lives in the other modules; keep this file thin."""

import logging
import sys
from datetime import date
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from gp_trip import circuits, fx, race_weekend, travel, trip_window, weather
from gp_trip.budget import plan_budget as run_budget_engine
from gp_trip.budget_models import BudgetInput, BudgetPlan, HotelTier, Money

# stdout carries the MCP protocol; logs must go to stderr.
logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

mcp = MCPServer("gp-trip-planner", version="0.1.0")

Currency = Annotated[str, Field(description="ISO 4217 code, e.g. 'USD', 'EUR', 'INR'")]


@mcp.tool()
def get_fx_rate(from_currency: Currency, to_currency: Currency) -> fx.FxRate:
    """Live exchange rate between two currencies. Works without any API key.
    Use this for every currency conversion instead of estimating rates."""
    return fx.get_fx_rate(from_currency, to_currency)


@mcp.tool()
def get_circuit_info(
    grand_prix: Annotated[
        str,
        Field(description="Grand Prix, circuit, city or country, e.g. 'Singapore GP', 'Silverstone', 'Abu Dhabi'"),
    ],
) -> circuits.Circuit:
    """Curated facts about a circuit on the 2027 calendar: coordinates, timezone, airports,
    hotel search areas per tier (trackside, hub, value) and transit options.
    Use airports[0].iata for search_flights, lat/lon for search_hotels, and search each
    hotel area for the matching tier. Holds only stable facts: dates, grandstands and
    ticket prices are not here, look them up live. last_verified is the date a person last
    checked the entry (null if never). Works without any API key."""
    return circuits.find_circuit(grand_prix)


@mcp.tool()
def get_race_weekend(
    grand_prix: Annotated[str, Field(description="Grand Prix, circuit, city or country, e.g. 'Singapore GP'")],
    year: Annotated[
        int | None,
        Field(ge=2023, description="Season. Omit for the next race that hasn't finished."),
    ] = None,
) -> race_weekend.RaceWeekend:
    """Race weekend dates and every session's start time, in UTC and in the circuit's local
    time (OpenF1). Use first_day_local and last_day_local to pick flight and hotel dates.
    Always pass times_note on to the user: the times are provisional and must be confirmed
    on the official site before booking. No API key needed."""
    return race_weekend.get_race_weekend(grand_prix, year)


@mcp.tool()
def suggest_trip_window(
    first_day_local: Annotated[date, Field(description="first_day_local from get_race_weekend")],
    last_day_local: Annotated[date, Field(description="last_day_local from get_race_weekend")],
    days: Annotated[
        int,
        Field(ge=1, le=trip_window.MAX_TRIP_DAYS, description="Trip length in calendar days, counting the days you fly out and home"),
    ],
) -> trip_window.TripWindow:
    """Dates to fly out and home for a trip centred on the race weekend. Pass outbound_date
    and return_date to search_flights. outbound_date is also the hotel check-in (the next day
    if the flight lands then) and return_date the check-out; pass nights to plan_budget. Spare days are split around
    the weekend, the odd one after the race. The trip must be at least as long as the weekend.
    Always pass note on to the user: it warns about tight dates and overnight flights.
    Works without any API key."""
    return trip_window.suggest_trip_window(first_day_local, last_day_local, days)


@mcp.tool()
def get_race_weekend_weather(
    grand_prix: Annotated[str, Field(description="Grand Prix, circuit, city or country, e.g. 'Singapore GP'")],
) -> weather.WeekendWeather:
    """What the weather was like at this circuit's most recent race weekend (OpenF1): air and
    track temperature, humidity, wind and the share of readings with rain, for the whole
    weekend and for the race alone. This is last year's observed weather, not a forecast.
    Always pass note on to the user. If observed_year is null there is no record: follow the
    note and search the web instead, saying it is a general estimate. No API key needed."""
    return weather.get_race_weekend_weather(grand_prix)


@mcp.tool()
def search_flights(
    origin_iata: Annotated[str, Field(description="Departure airport IATA code, e.g. 'BOM'")],
    dest_iata: Annotated[str, Field(description="Arrival airport IATA code, e.g. 'SIN'")],
    outbound_date: date,
    return_date: date,
    currency: Currency = "USD",
) -> travel.FlightSearchResult:
    """Round-trip flight options (Google Flights via SerpApi) with prices and a booking link.
    Requires the SerpApi key. Each uncached call uses one SerpApi search."""
    return travel.search_flights(origin_iata, dest_iata, outbound_date, return_date, currency)


@mcp.tool()
def search_hotels(
    query: Annotated[str, Field(description="Search text, e.g. 'hotels near Marina Bay Street Circuit'")],
    check_in: date,
    check_out: date,
    currency: Currency = "USD",
    sort_by: travel.HotelSort = "relevance",
    adults: Annotated[int, Field(ge=1, le=10)] = 1,
    hotel_class: Annotated[
        list[int] | None, Field(description="Restrict to star ratings, e.g. [4, 5]")
    ] = None,
    circuit_lat: Annotated[float | None, Field(ge=-90, le=90)] = None,
    circuit_lon: Annotated[float | None, Field(ge=-180, le=180)] = None,
) -> travel.HotelSearchResult:
    """Hotel options (Google Hotels via SerpApi) with nightly and total rates.
    Pass the circuit's coordinates to get distance_to_circuit_km for each hotel.
    Requires the SerpApi key. Each uncached call uses one SerpApi search."""
    return travel.search_hotels(
        query, check_in, check_out, currency, sort_by, adults, hotel_class, circuit_lat, circuit_lon
    )


@mcp.tool()
def plan_budget(
    total_budget: Annotated[Money, Field(description="Whole-trip budget: flights, hotel, tickets and daily spending")],
    days: Annotated[int, Field(ge=1, description="Trip length in days")],
    nights: Annotated[int, Field(ge=0, description="Hotel nights; at most `days`")],
    flight_cost: Annotated[Money, Field(description="Round-trip flight price, from search_flights")],
    ticket_cost: Annotated[Money, Field(description="Race ticket price. Never lower it to make the budget fit.")],
    tiers: Annotated[
        list[HotelTier],
        Field(
            min_length=1,
            description=(
                "Hotel tiers ordered most to least expensive (e.g. Trackside, Hub, Value), "
                "nightly rates from search_hotels"
            ),
        ),
    ],
    avg_daily_spend: Annotated[
        Money | None,
        Field(description="Average daily tourist spend at the destination, from a cited source. Optional."),
    ] = None,
) -> BudgetPlan:
    """Deterministic budget plan: picks the best hotel tier that keeps fixed costs within 70% of
    the budget, then gives the daily allowance, a CRITICAL/BUDGET/COMFORTABLE/LUXURY
    classification, a per-day spending split and warnings. Works without any API key.
    Every amount must already be in total_budget's currency (convert with get_fx_rate first).
    Never do this arithmetic yourself; use this tool and report its numbers and warnings."""
    budget_input = BudgetInput(
        total_budget=total_budget,
        days=days,
        nights=nights,
        flight_cost=flight_cost,
        ticket_cost=ticket_cost,
        tiers=tiers,
        avg_daily_spend=avg_daily_spend,
    )
    return run_budget_engine(budget_input)


def main() -> None:
    # Validate circuits.json now, so a broken file stops the server at startup
    # instead of failing on the first circuit tool call.
    circuits.load_circuits()
    mcp.run()


if __name__ == "__main__":
    main()
