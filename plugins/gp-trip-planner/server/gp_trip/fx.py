"""Currency exchange rates from open.er-api.com (free, no key)."""

from pydantic import BaseModel, Field

from gp_trip import cache
from gp_trip.errors import ToolInputError, UpstreamError
from gp_trip.http import get_json
from gp_trip.validate import currency_code

FX_URL = "https://open.er-api.com/v6/latest/{base}"
FX_TTL_SECONDS = 6 * 60 * 60  # the API itself refreshes daily


class FxRate(BaseModel):
    from_currency: str
    to_currency: str
    rate: float = Field(description="1 from_currency = rate to_currency")
    updated_utc: str | None = Field(description="When the provider last updated the rate")
    source: str = "open.er-api.com"


def get_fx_rate(from_currency: str, to_currency: str) -> FxRate:
    base = currency_code(from_currency)
    target = currency_code(to_currency)

    if base == target:
        return FxRate(from_currency=base, to_currency=target, rate=1.0, updated_utc=None)

    params = {"base": base}
    data = cache.get("fx", params)
    if data is None:
        data = get_json(FX_URL.format(base=base))
        if not isinstance(data, dict):
            raise UpstreamError("open.er-api.com returned an unexpected response shape")
        if data.get("result") != "success":
            # Unknown base currencies come back as an error payload; don't cache those.
            raise UpstreamError(f"open.er-api.com error for {base}: {data.get('error-type', data)}")
        cache.put("fx", params, data, FX_TTL_SECONDS)

    rates = data.get("rates")
    rate = rates.get(target) if isinstance(rates, dict) else None
    if isinstance(rate, bool) or not isinstance(rate, (int, float)):
        raise ToolInputError(f"Currency '{target}' is not supported by open.er-api.com")

    return FxRate(
        from_currency=base,
        to_currency=target,
        rate=float(rate),
        updated_utc=updated if isinstance(updated := data.get("time_last_update_utc"), str) else None,
    )
