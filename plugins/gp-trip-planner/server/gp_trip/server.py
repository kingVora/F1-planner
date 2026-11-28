"""MCP tool registrations. Logic lives in the other modules; keep this file thin."""

import logging
import sys
from datetime import date
from typing import Annotated

from mcp.server.mcpserver import MCPServer
from pydantic import Field

from gp_trip import fx, travel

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


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
