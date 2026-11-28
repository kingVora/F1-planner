"""Shared HTTP GET with retries on transient failures only."""

from typing import Any

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential

from gp_trip.errors import UpstreamError

TIMEOUT_SECONDS = 20.0
USER_AGENT = "gp-trip-planner/0.1"
MAX_ATTEMPTS = 3
# Module-level so tests can swap in wait_none().
WAIT = wait_exponential(multiplier=1, min=1, max=8)


def _get(url: str, params: dict[str, Any] | None) -> httpx.Response:
    resp = httpx.get(
        url,
        params=params,
        timeout=TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
    )
    resp.raise_for_status()
    return resp


def get_json(url: str, params: dict[str, Any] | None = None, *, retry_rate_limited: bool = True) -> Any:
    """GET a URL and decode JSON. Raises UpstreamError with a readable message.

    Retries connection errors and 5xx. Retries 429 only if retry_rate_limited:
    for APIs where 429 means "quota exhausted" (SerpApi), retrying just wastes time.
    """

    def transient(exc: BaseException) -> bool:
        if isinstance(exc, httpx.TransportError):
            return True
        if isinstance(exc, httpx.HTTPStatusError):
            status = exc.response.status_code
            return status >= 500 or (status == 429 and retry_rate_limited)
        return False

    retrying = Retrying(
        stop=stop_after_attempt(MAX_ATTEMPTS),
        wait=WAIT,
        retry=retry_if_exception(transient),
        reraise=True,
    )
    try:
        return retrying(_get, url, params).json()
    except httpx.HTTPStatusError as e:
        # Never include e.request.url: it carries query params such as api_key.
        status = e.response.status_code
        raise UpstreamError(f"{url} returned HTTP {status}: {e.response.text[:300]}", status_code=status) from e
    except httpx.HTTPError as e:
        raise UpstreamError(f"Request to {url} failed: {type(e).__name__}") from e
    except ValueError as e:
        raise UpstreamError(f"{url} returned invalid JSON") from e
