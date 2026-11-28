import json
from pathlib import Path

import pytest
from tenacity import wait_none

from gp_trip import cache, http

FIXTURES = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture(autouse=True)
def isolated_cache(tmp_path):
    cache.reset_for_tests(tmp_path / "cache")
    yield


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr(http, "WAIT", wait_none())


@pytest.fixture
def serpapi_key(monkeypatch):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
