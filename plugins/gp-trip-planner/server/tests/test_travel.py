from datetime import date, timedelta

import httpx
import pytest
import respx

from gp_trip import travel
from gp_trip.errors import MissingApiKeyError, ToolInputError, UpstreamError
from tests.conftest import load_fixture

# Relative to today so the "start date is in the past" check never expires the suite.
_BASE = date.today() + timedelta(days=90)
OUT, RET = _BASE, _BASE + timedelta(days=5)
CHECK_IN, CHECK_OUT = _BASE + timedelta(days=1), _BASE + timedelta(days=5)
MARINA_BAY = (1.2914, 103.8640)


# ---------- API key handling ----------

@pytest.mark.parametrize("value", [None, "", "   ", "${user_config.serpapi_api_key}"])
def test_missing_key_fails_clearly_without_network(monkeypatch, value):
    if value is None:
        monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    else:
        monkeypatch.setenv("SERPAPI_API_KEY", value)
    with respx.mock(assert_all_called=False) as router:
        route = router.get(travel.SERPAPI_URL)
        with pytest.raises(MissingApiKeyError, match="/config"):
            travel.search_flights("BOM", "SIN", OUT, RET)
        assert not route.called


# ---------- flights ----------

@respx.mock
def test_search_flights_parses_options(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(json=load_fixture("google_flights_sin.json"))

    result = travel.search_flights("bom", "sin", OUT, RET, "usd")

    params = dict(route.calls.last.request.url.params)
    assert params["engine"] == "google_flights"
    assert params["departure_id"] == "BOM" and params["arrival_id"] == "SIN"
    assert params["currency"] == "USD" and params["type"] == "1"

    assert result.origin == "BOM" and result.currency == "USD"
    # Values from the recorded response (tests/fixtures/google_flights_sin.json).
    assert [o.price for o in result.options] == [314.0, 314.0, 337.0, 337.0, 375.0]
    assert [o.is_best for o in result.options] == [True, True, True, False, False]
    direct, _, via_colombo = result.options[:3]
    assert direct.stops == 0 and direct.total_duration_min == 335
    seg = direct.segments[0]
    assert (seg.airline, seg.flight_number) == ("Singapore Airlines", "SQ 421")
    assert (seg.departure_airport, seg.arrival_airport) == ("BOM", "SIN")
    assert seg.departure_time == "2027-10-06 11:45" and seg.travel_class == "Economy"
    assert via_colombo.stops == 1
    assert [(l.airport, l.duration_min) for l in via_colombo.layovers] == [("CMB", 160)]
    # Google gives no price_insights this far ahead; nulls are correct, not a parse failure.
    assert result.lowest_price is None and result.typical_price_range is None
    assert result.booking_url.startswith("https://www.google.com/travel/flights")
    assert result.from_cache is False


@respx.mock
def test_price_insights_parsed_when_present(serpapi_key):
    respx.get(travel.SERPAPI_URL).respond(json={
        "best_flights": [],
        "price_insights": {"lowest_price": 389, "price_level": "typical", "typical_price_range": [350, 600]},
    })
    r = travel.search_flights("BOM", "SIN", OUT, RET)
    assert (r.lowest_price, r.typical_price_range, r.price_level) == (389.0, [350.0, 600.0], "typical")


@respx.mock
def test_second_identical_search_hits_cache(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(json=load_fixture("google_flights_sin.json"))

    first = travel.search_flights("BOM", "SIN", OUT, RET)
    second = travel.search_flights("BOM", "SIN", OUT, RET)

    assert route.call_count == 1
    assert first.from_cache is False and second.from_cache is True
    assert second.options == first.options


@respx.mock
def test_cache_key_ignores_api_key(monkeypatch):
    route = respx.get(travel.SERPAPI_URL).respond(json=load_fixture("google_flights_sin.json"))
    monkeypatch.setenv("SERPAPI_API_KEY", "key-one")
    travel.search_flights("BOM", "SIN", OUT, RET)
    monkeypatch.setenv("SERPAPI_API_KEY", "key-two")
    assert travel.search_flights("BOM", "SIN", OUT, RET).from_cache is True
    assert route.call_count == 1


@respx.mock
def test_no_results_returns_empty_and_is_cached(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(
        json={"error": "Google Flights hasn't returned any results for this query."}
    )
    result = travel.search_flights("BOM", "SIN", OUT, RET)
    assert result.options == [] and result.booking_url is None
    travel.search_flights("BOM", "SIN", OUT, RET)
    assert route.call_count == 1


@respx.mock
def test_api_error_payload_raises_and_is_not_cached(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(json={"error": "Unsupported `departure_id` parameter."})
    for _ in range(2):
        with pytest.raises(UpstreamError, match="Unsupported"):
            travel.search_flights("BOM", "SIN", OUT, RET)
    assert route.call_count == 2


@respx.mock
def test_auth_error_is_not_retried(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(401, json={"error": "Invalid API key."})
    with pytest.raises(UpstreamError, match="401"):
        travel.search_flights("BOM", "SIN", OUT, RET)
    assert route.call_count == 1


@respx.mock
def test_transient_errors_are_retried(serpapi_key):
    route = respx.get(travel.SERPAPI_URL)
    route.side_effect = [
        httpx.ConnectError("boom"),
        httpx.Response(503),
        httpx.Response(200, json=load_fixture("google_flights_sin.json")),
    ]
    assert len(travel.search_flights("BOM", "SIN", OUT, RET).options) == 5
    assert route.call_count == 3


def test_error_message_never_contains_api_key(serpapi_key):
    with respx.mock:
        respx.get(travel.SERPAPI_URL).respond(500, text="internal")
        with pytest.raises(UpstreamError) as exc:
            travel.search_flights("BOM", "SIN", OUT, RET)
    assert "test-key" not in str(exc.value)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"origin_iata": "BOMB"}, "IATA"),
        ({"currency": "US"}, "ISO 4217"),
        ({"return_date": OUT}, "must be after"),
        ({"outbound_date": date(2020, 1, 1)}, "in the past"),
    ],
)
def test_flight_input_validation(serpapi_key, kwargs, match):
    args = {"origin_iata": "BOM", "dest_iata": "SIN", "outbound_date": OUT, "return_date": RET}
    args.update(kwargs)
    with pytest.raises(ToolInputError, match=match):
        travel.search_flights(**args)


# ---------- hotels ----------

@respx.mock
def test_search_hotels_parses_and_computes_distance(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(json=load_fixture("google_hotels_marina_bay.json"))

    result = travel.search_hotels(
        "hotels near Marina Bay Street Circuit", CHECK_IN, CHECK_OUT,
        sort_by="lowest_price", hotel_class=[5, 4, 5],
        circuit_lat=MARINA_BAY[0], circuit_lon=MARINA_BAY[1],
    )

    params = dict(route.calls.last.request.url.params)
    assert params["engine"] == "google_hotels"
    assert params["sort_by"] == "3"
    assert params["hotel_class"] == "4,5"

    assert result.nights == 4
    # Values from the recorded response (tests/fixtures/google_hotels_marina_bay.json).
    assert len(result.hotels) == 5
    pod = result.hotels[0]
    assert pod.name == "The Pod Boutique Capsule Hotel"
    assert (pod.hotel_class, pod.rating, pod.reviews) == (2, 4.3, 1294)
    # extracted_lowest is the after-taxes price ($51), not the $46 display price.
    assert (pod.nightly_rate, pod.total_rate) == (51.0, 203.0)
    assert (pod.latitude, pod.longitude) == (1.3010259, 103.8605305)
    assert pod.distance_to_circuit_km == pytest.approx(1.14, abs=0.01)
    assert all(h.nightly_rate and h.distance_to_circuit_km for h in result.hotels)
    # Hostels/co-living have no star class in the real data.
    assert [h.hotel_class for h in result.hotels] == [2, 2, None, None, 4]


@respx.mock
def test_property_missing_price_and_coords(serpapi_key):
    respx.get(travel.SERPAPI_URL).respond(json={"properties": [{"type": "vacation rental", "name": "Bare listing"}]})
    h = travel.search_hotels("x", CHECK_IN, CHECK_OUT, circuit_lat=1.29, circuit_lon=103.86).hotels[0]
    assert h.nightly_rate is None and h.distance_to_circuit_km is None


@respx.mock
def test_hotels_relevance_sort_omits_sort_param_and_no_distance_without_coords(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(json=load_fixture("google_hotels_marina_bay.json"))
    result = travel.search_hotels("hotels Singapore", CHECK_IN, CHECK_OUT)
    assert "sort_by" not in dict(route.calls.last.request.url.params)
    assert all(h.distance_to_circuit_km is None for h in result.hotels)


@respx.mock
def test_single_property_response(serpapi_key):
    single = load_fixture("google_hotels_marina_bay.json")["properties"][0]
    respx.get(travel.SERPAPI_URL).respond(json=single)
    result = travel.search_hotels("The Pod Boutique Capsule Hotel", CHECK_IN, CHECK_OUT)
    assert [h.name for h in result.hotels] == ["The Pod Boutique Capsule Hotel"]


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"query": "  "}, "empty"),
        ({"circuit_lat": 1.29}, "both"),
        ({"hotel_class": [1]}, "between 2 and 5"),
        ({"check_out": CHECK_IN}, "must be after"),
    ],
)
def test_hotel_input_validation(serpapi_key, kwargs, match):
    args = {"query": "hotels Singapore", "check_in": CHECK_IN, "check_out": CHECK_OUT}
    args.update(kwargs)
    with pytest.raises(ToolInputError, match=match):
        travel.search_hotels(**args)


# ---------- malformed upstream data ----------

@respx.mock
def test_malformed_flight_fields_degrade_to_none(serpapi_key):
    respx.get(travel.SERPAPI_URL).respond(json={
        "best_flights": [{
            "flights": [{"duration": "2 h", "airline": None, "departure_airport": None}, "junk"],
            "layovers": [{"duration": 95.6, "overnight": "yes"}],
            "total_duration": "long",
            "price": "512",
        }],
        "other_flights": None,
        "price_insights": {"typical_price_range": [350, "?"], "lowest_price": True},
        "search_metadata": "nope",
    })
    r = travel.search_flights("BOM", "SIN", OUT, RET)
    opt = r.options[0]
    assert opt.price is None and opt.total_duration_min is None
    assert opt.segments[0].duration_min is None and opt.segments[0].airline is None
    assert opt.layovers[0].duration_min == 96 and opt.layovers[0].overnight is False
    assert r.typical_price_range is None and r.lowest_price is None and r.booking_url is None


@respx.mock
def test_malformed_hotel_fields_degrade_to_none(serpapi_key):
    respx.get(travel.SERPAPI_URL).respond(json={"properties": [{
        "name": None,
        "extracted_hotel_class": "5-star",
        "reviews": "1,234",
        "gps_coordinates": [1.29, 103.86],
        "rate_per_night": "$100",
    }]})
    h = travel.search_hotels("hotels Singapore", CHECK_IN, CHECK_OUT, circuit_lat=1.29, circuit_lon=103.86).hotels[0]
    assert h.name == "Unknown"
    assert h.hotel_class is None and h.reviews is None
    assert h.nightly_rate is None and h.distance_to_circuit_km is None


@respx.mock
def test_non_object_response_is_a_clear_error(serpapi_key):
    respx.get(travel.SERPAPI_URL).respond(json=["unexpected"])
    with pytest.raises(UpstreamError, match="unexpected response shape"):
        travel.search_flights("BOM", "SIN", OUT, RET)


# ---------- quota / rate limiting ----------

@respx.mock
def test_serpapi_429_is_not_retried_and_explains_quota(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(429, json={"error": "Your account has run out of searches."})
    with pytest.raises(UpstreamError, match="quota exhausted") as exc:
        travel.search_flights("BOM", "SIN", OUT, RET)
    assert route.call_count == 1
    assert exc.value.status_code == 429


@respx.mock
def test_quota_message_in_200_payload_is_explained_and_not_cached(serpapi_key):
    route = respx.get(travel.SERPAPI_URL).respond(json={"error": "Your account has run out of searches."})
    for _ in range(2):
        with pytest.raises(UpstreamError, match="quota exhausted"):
            travel.search_flights("BOM", "SIN", OUT, RET)
    assert route.call_count == 2


@respx.mock
def test_junk_segments_do_not_count_as_stops(serpapi_key):
    respx.get(travel.SERPAPI_URL).respond(json={"best_flights": [{
        "flights": [{"airline": "SQ", "flight_number": "SQ 1"}, "junk", None], "price": 100,
    }]})
    opt = travel.search_flights("BOM", "SIN", OUT, RET).options[0]
    assert len(opt.segments) == 1 and opt.stops == 0
