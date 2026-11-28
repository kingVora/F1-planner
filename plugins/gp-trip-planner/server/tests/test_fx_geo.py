import httpx
import pytest
import respx

from gp_trip import cache, fx
from gp_trip.errors import ToolInputError, UpstreamError
from gp_trip.geo import haversine_km

EUR_URL = fx.FX_URL.format(base="EUR")
EUR_PAYLOAD = {
    "result": "success",
    "time_last_update_utc": "Fri, 27 Nov 2026 00:02:31 +0000",
    "rates": {"EUR": 1, "USD": 1.08, "INR": 91.5},
}


@respx.mock
def test_fx_rate_and_cache():
    route = respx.get(EUR_URL).respond(json=EUR_PAYLOAD)
    r = fx.get_fx_rate("eur", "inr")
    assert (r.from_currency, r.to_currency, r.rate) == ("EUR", "INR", 91.5)
    assert r.updated_utc.startswith("Fri, 27 Nov 2026")
    # Different target, same base: served from the cached base table.
    assert fx.get_fx_rate("EUR", "USD").rate == 1.08
    assert route.call_count == 1


def test_fx_same_currency_needs_no_network():
    with respx.mock(assert_all_called=False):
        assert fx.get_fx_rate("usd", "USD").rate == 1.0


@respx.mock
def test_fx_unknown_target():
    respx.get(EUR_URL).respond(json=EUR_PAYLOAD)
    with pytest.raises(ToolInputError, match="XYZ"):
        fx.get_fx_rate("EUR", "XYZ")


@respx.mock
def test_fx_error_payload_not_cached():
    url = fx.FX_URL.format(base="ABC")
    route = respx.get(url).respond(json={"result": "error", "error-type": "unsupported-code"})
    for _ in range(2):
        with pytest.raises(UpstreamError, match="unsupported-code"):
            fx.get_fx_rate("ABC", "USD")
    assert route.call_count == 2


def test_fx_rejects_malformed_codes():
    with pytest.raises(ToolInputError):
        fx.get_fx_rate("EURO", "USD")


def test_haversine_known_distance():
    # Monaco circuit to Nice airport is about 18.5 km in a straight line.
    assert haversine_km(43.7347, 7.4206, 43.6584, 7.2159) == pytest.approx(18.5, abs=1.5)
    assert haversine_km(1.0, 103.0, 1.0, 103.0) == 0.0


@respx.mock
def test_fx_network_failure_is_upstream_error():
    route = respx.get(EUR_URL).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(UpstreamError, match="ConnectError"):
        fx.get_fx_rate("EUR", "USD")
    assert route.call_count == 3  # retried, then gave up


@respx.mock
def test_fx_429_is_retried_for_non_quota_apis():
    route = respx.get(EUR_URL)
    route.side_effect = [httpx.Response(429), httpx.Response(200, json=EUR_PAYLOAD)]
    assert fx.get_fx_rate("EUR", "USD").rate == 1.08
    assert route.call_count == 2


@pytest.mark.parametrize("body", [["a", "list"], None, {"result": "success", "rates": "nope"}])
def test_fx_malformed_body_is_a_clear_error(body):
    with respx.mock:
        respx.get(EUR_URL).respond(json=body)
        with pytest.raises((UpstreamError, ToolInputError)):
            fx.get_fx_rate("EUR", "USD")


def test_cache_entries_expire(monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr("diskcache.core.time.time", lambda: now[0])
    cache.put("t", {"a": 1}, "value", ttl_seconds=60)
    assert cache.get("t", {"a": 1}) == "value"
    now[0] += 61
    assert cache.get("t", {"a": 1}) is None


def test_cache_key_handles_dates_and_ignores_api_key():
    from datetime import date
    k1 = cache.make_key("ns", {"d": date(2027, 1, 1), "api_key": "x"})
    k2 = cache.make_key("ns", {"d": date(2027, 1, 1), "api_key": "y"})
    assert k1 == k2


def test_haversine_antipodes_do_not_crash():
    assert haversine_km(0, 0, 0, 180) == pytest.approx(20015, rel=0.01)
