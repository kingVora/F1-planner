"""Flight and hotel search via SerpApi (Google Flights / Google Hotels)."""

import os
import re
from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field

from gp_trip import cache
from gp_trip.errors import MissingApiKeyError, ToolInputError, UpstreamError
from gp_trip.geo import haversine_km
from gp_trip.http import get_json
from gp_trip.validate import currency_code, iata_code

SERPAPI_URL = "https://serpapi.com/search.json"
SERPAPI_TTL_SECONDS = 6 * 60 * 60
MAX_FLIGHT_OPTIONS = 5
MAX_HOTELS = 10

# SerpApi returns HTTP 200 with this kind of message when a search simply has no results.
_NO_RESULTS = re.compile(r"hasn't returned any results", re.IGNORECASE)
# SerpApi signals an exhausted plan with HTTP 429 and/or this message.
_QUOTA = re.compile(r"run out of searches", re.IGNORECASE)
_QUOTA_MESSAGE = (
    "SerpApi search quota exhausted (or hourly rate limit hit). Check usage at "
    "https://serpapi.com/dashboard. Cached searches and non-SerpApi tools still work."
)

HotelSort = Literal["relevance", "lowest_price", "highest_rating", "most_reviewed"]
_SERPAPI_SORT = {"lowest_price": "3", "highest_rating": "8", "most_reviewed": "13"}


# ---------- models ----------

class FlightSegment(BaseModel):
    airline: str | None
    flight_number: str | None
    departure_airport: str | None
    departure_time: str | None = Field(description="Local time at departure airport")
    arrival_airport: str | None
    arrival_time: str | None = Field(description="Local time at arrival airport")
    duration_min: int | None
    travel_class: str | None


class Layover(BaseModel):
    airport: str | None
    duration_min: int | None
    overnight: bool = False


class FlightOption(BaseModel):
    price: float | None = Field(description="Round-trip price for one adult, in the requested currency")
    total_duration_min: int | None = Field(description="Outbound journey duration")
    stops: int
    segments: list[FlightSegment]
    layovers: list[Layover]
    is_best: bool = Field(description="Google marked this as a 'best' flight")


class FlightSearchResult(BaseModel):
    origin: str
    destination: str
    outbound_date: date
    return_date: date
    currency: str
    options: list[FlightOption] = Field(description="Outbound legs; price covers the round trip")
    lowest_price: float | None = Field(description="Google price insight: lowest price seen")
    typical_price_range: list[float] | None
    price_level: str | None = Field(description="Google's 'low' / 'typical' / 'high' assessment")
    booking_url: str | None = Field(description="Google Flights page for this search")
    from_cache: bool


class Hotel(BaseModel):
    name: str
    type: str | None
    hotel_class: int | None = Field(description="Star rating, if known")
    rating: float | None = Field(description="Guest rating out of 5")
    reviews: int | None
    nightly_rate: float | None = Field(description="Lowest nightly rate incl. taxes/fees where provided")
    total_rate: float | None = Field(description="Lowest total for the stay")
    latitude: float | None
    longitude: float | None
    distance_to_circuit_km: float | None = Field(
        description="Straight-line distance to the circuit; null if circuit coords weren't given"
    )
    link: str | None
    check_in_time: str | None
    check_out_time: str | None


class HotelSearchResult(BaseModel):
    query: str
    check_in: date
    check_out: date
    nights: int
    currency: str
    sort_by: HotelSort
    hotels: list[Hotel]
    from_cache: bool


# ---------- helpers ----------

def _api_key() -> str:
    key = os.environ.get("SERPAPI_API_KEY", "").strip()
    # An unexpanded "${user_config...}" placeholder means the user never set it.
    if not key or key.startswith("${"):
        raise MissingApiKeyError()
    return key


def _check_dates(start: date, end: date, what: str) -> None:
    if end <= start:
        raise ToolInputError(f"{what}: end date {end} must be after start date {start}")
    if start < date.today():
        raise ToolInputError(f"{what}: start date {start} is in the past")


def _serpapi(params: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Call SerpApi with caching. Returns (raw_result, from_cache)."""
    api_key = _api_key()  # fail fast, before touching the cache

    cached = cache.get("serpapi", params)
    if cached is not None:
        return cached, True

    try:
        result = get_json(SERPAPI_URL, {**params, "api_key": api_key}, retry_rate_limited=False)
    except UpstreamError as e:
        if e.status_code == 429:
            raise UpstreamError(_QUOTA_MESSAGE, status_code=429) from e
        raise
    if not isinstance(result, dict):
        raise UpstreamError("SerpApi returned an unexpected response shape")
    error = result.get("error")
    if error and _QUOTA.search(str(error)):
        raise UpstreamError(_QUOTA_MESSAGE)
    if error and not _NO_RESULTS.search(str(error)):
        raise UpstreamError(f"SerpApi error: {error}")

    # "No results" is cached too, on purpose: an identical search within the TTL
    # almost never changes, and the SerpApi free tier is ~100 searches/month.
    cache.put("serpapi", params, result, SERPAPI_TTL_SECONDS)
    return result, False


# SerpApi output is external data: coerce anything unexpected to None rather than
# letting a pydantic ValidationError surface as an opaque tool crash.

def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _int(value: Any) -> int | None:
    n = _num(value)
    return round(n) if n is not None else None


def _str(value: Any) -> str | None:
    return value if isinstance(value, str) and value.strip() else None


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


# ---------- flights ----------

def _parse_flight(option: dict[str, Any], is_best: bool) -> FlightOption:
    segments = []
    for s in _list(option.get("flights")):
        if not isinstance(s, dict):
            continue  # don't let junk entries inflate the stop count
        dep, arr = _dict(s.get("departure_airport")), _dict(s.get("arrival_airport"))
        segments.append(
            FlightSegment(
                airline=_str(s.get("airline")),
                flight_number=_str(s.get("flight_number")),
                departure_airport=_str(dep.get("id")),
                departure_time=_str(dep.get("time")),
                arrival_airport=_str(arr.get("id")),
                arrival_time=_str(arr.get("time")),
                duration_min=_int(s.get("duration")),
                travel_class=_str(s.get("travel_class")),
            )
        )
    layovers = [
        Layover(
            airport=_str(_dict(l).get("id")),
            duration_min=_int(_dict(l).get("duration")),
            overnight=_dict(l).get("overnight") is True,
        )
        for l in _list(option.get("layovers"))
    ]
    return FlightOption(
        price=_num(option.get("price")),
        total_duration_min=_int(option.get("total_duration")),
        stops=max(len(segments) - 1, 0),
        segments=segments,
        layovers=layovers,
        is_best=is_best,
    )


def search_flights(
    origin_iata: str,
    dest_iata: str,
    outbound_date: date,
    return_date: date,
    currency: str = "USD",
) -> FlightSearchResult:
    origin, dest, cur = iata_code(origin_iata), iata_code(dest_iata), currency_code(currency)
    _check_dates(outbound_date, return_date, "flights")

    params = {
        "engine": "google_flights",
        "departure_id": origin,
        "arrival_id": dest,
        "outbound_date": outbound_date.isoformat(),
        "return_date": return_date.isoformat(),
        "currency": cur,
        "hl": "en",
        "type": "1",  # round trip
    }
    raw, from_cache = _serpapi(params)

    options = [_parse_flight(_dict(o), True) for o in _list(raw.get("best_flights"))]
    options += [_parse_flight(_dict(o), False) for o in _list(raw.get("other_flights"))]

    insights = _dict(raw.get("price_insights"))
    typical = [_num(x) for x in _list(insights.get("typical_price_range"))]
    typical_range = typical if len(typical) == 2 and None not in typical else None

    return FlightSearchResult(
        origin=origin,
        destination=dest,
        outbound_date=outbound_date,
        return_date=return_date,
        currency=cur,
        options=options[:MAX_FLIGHT_OPTIONS],
        lowest_price=_num(insights.get("lowest_price")),
        typical_price_range=typical_range,
        price_level=_str(insights.get("price_level")),
        booking_url=_str(_dict(raw.get("search_metadata")).get("google_flights_url")),
        from_cache=from_cache,
    )


# ---------- hotels ----------

def _parse_hotel(p: dict[str, Any], circuit: tuple[float, float] | None) -> Hotel:
    gps = _dict(p.get("gps_coordinates"))
    lat, lon = _num(gps.get("latitude")), _num(gps.get("longitude"))
    distance = None
    if circuit and lat is not None and lon is not None:
        distance = round(haversine_km(lat, lon, *circuit), 2)

    nightly = _dict(p.get("rate_per_night"))
    total = _dict(p.get("total_rate"))
    return Hotel(
        name=_str(p.get("name")) or "Unknown",
        type=_str(p.get("type")),
        hotel_class=_int(p.get("extracted_hotel_class")),
        rating=_num(p.get("overall_rating")),
        reviews=_int(p.get("reviews")),
        nightly_rate=_num(nightly.get("extracted_lowest")),
        total_rate=_num(total.get("extracted_lowest")),
        latitude=lat,
        longitude=lon,
        distance_to_circuit_km=distance,
        link=_str(p.get("link")),
        check_in_time=_str(p.get("check_in_time")),
        check_out_time=_str(p.get("check_out_time")),
    )


def search_hotels(
    query: str,
    check_in: date,
    check_out: date,
    currency: str = "USD",
    sort_by: HotelSort = "relevance",
    adults: int = 1,
    hotel_class: list[int] | None = None,
    circuit_lat: float | None = None,
    circuit_lon: float | None = None,
) -> HotelSearchResult:
    if not query.strip():
        raise ToolInputError("query must not be empty")
    if adults < 1:
        raise ToolInputError("adults must be at least 1")
    if (circuit_lat is None) != (circuit_lon is None):
        raise ToolInputError("pass both circuit_lat and circuit_lon, or neither")
    if hotel_class and any(c not in (2, 3, 4, 5) for c in hotel_class):
        raise ToolInputError("hotel_class values must be between 2 and 5")
    cur = currency_code(currency)
    _check_dates(check_in, check_out, "hotels")

    params: dict[str, Any] = {
        "engine": "google_hotels",
        "q": query.strip(),
        "check_in_date": check_in.isoformat(),
        "check_out_date": check_out.isoformat(),
        "currency": cur,
        "adults": str(adults),
        "hl": "en",
    }
    if sort_by in _SERPAPI_SORT:
        params["sort_by"] = _SERPAPI_SORT[sort_by]
    if hotel_class:
        params["hotel_class"] = ",".join(str(c) for c in sorted(set(hotel_class)))

    raw, from_cache = _serpapi(params)

    properties = _list(raw.get("properties"))
    if "properties" not in raw and _str(raw.get("name")):
        # A query naming one specific hotel returns that property at the top level.
        properties = [raw]
    circuit = (circuit_lat, circuit_lon) if circuit_lat is not None else None
    hotels = [_parse_hotel(_dict(p), circuit) for p in properties[:MAX_HOTELS]]

    return HotelSearchResult(
        query=query.strip(),
        check_in=check_in,
        check_out=check_out,
        nights=(check_out - check_in).days,
        currency=cur,
        sort_by=sort_by,
        hotels=hotels,
        from_cache=from_cache,
    )
