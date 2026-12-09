"""Server-level checks: tools are registered and anticipated errors reach the model."""

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from gp_trip.server import mcp


def test_expected_tools_registered():
    tools = anyio.run(mcp.list_tools)
    assert {t.name for t in tools} == {"get_fx_rate", "get_circuit_info", "get_race_weekend", "suggest_trip_window", "get_race_weekend_weather", "search_flights", "search_hotels", "plan_budget"}


def test_missing_key_message_reaches_model(monkeypatch):
    monkeypatch.delenv("SERPAPI_API_KEY", raising=False)
    args = {"origin_iata": "BOM", "dest_iata": "SIN", "outbound_date": "2027-10-06", "return_date": "2027-10-11"}
    with pytest.raises(ToolError, match="/config") as exc:
        anyio.run(mcp.call_tool, "search_flights", args)
    # A crash would be UnexpectedToolError with the message stripped.
    assert not isinstance(exc.value, UnexpectedToolError)


# ---------- schemas Claude reads ----------

def _tools():
    return {t.name: t for t in anyio.run(mcp.list_tools)}


def test_hotel_schema_constraints():
    props = _tools()["search_hotels"].input_schema["properties"]
    assert (props["adults"]["minimum"], props["adults"]["maximum"]) == (1, 10)
    assert props["sort_by"]["enum"] == ["relevance", "lowest_price", "highest_rating", "most_reviewed"]
    assert "description" in props["query"]


def test_every_tool_has_description_and_output_schema():
    for tool in _tools().values():
        assert tool.description and tool.output_schema, tool.name


@pytest.mark.parametrize("bad", [{"adults": 50}, {"sort_by": "cheapest"}, {"circuit_lat": 120}])
def test_schema_level_rejection(monkeypatch, bad):
    monkeypatch.setenv("SERPAPI_API_KEY", "test-key")
    args = {"query": "hotels Singapore", "check_in": "2099-01-01", "check_out": "2099-01-03", **bad}
    with pytest.raises(ToolError) as exc:
        anyio.run(mcp.call_tool, "search_hotels", args)
    assert not isinstance(exc.value, UnexpectedToolError)


# ---------- real process over stdio ----------

def test_stdio_end_to_end(tmp_path):
    """Start the actual server process. Catches anything writing to stdout and
    corrupting the protocol. Calls a tool that needs no network."""
    import os
    import sys

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = {k: v for k, v in os.environ.items() if k != "SERPAPI_API_KEY"}
    env["CLAUDE_PLUGIN_DATA"] = str(tmp_path)
    params = StdioServerParameters(command=sys.executable, args=["-m", "gp_trip.server"], env=env)

    async def run():
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            same = await s.call_tool("get_fx_rate", {"from_currency": "usd", "to_currency": "USD"})
            no_key = await s.call_tool(
                "search_flights",
                {"origin_iata": "BOM", "dest_iata": "SIN", "outbound_date": "2099-01-01", "return_date": "2099-01-05"},
            )
            return names, same, no_key

    names, same, no_key = anyio.run(run)
    assert "search_hotels" in names
    assert not same.is_error and same.structured_content["rate"] == 1.0
    assert no_key.is_error and "/config" in no_key.content[0].text


# ---------- plan_budget over MCP ----------

def _usd(amount):
    return {"amount": amount, "currency": "USD"}


BUDGET_ARGS = {
    "total_budget": _usd(3000),
    "days": 5,
    "nights": 4,
    "flight_cost": _usd(400),
    "ticket_cost": _usd(500),
    "tiers": [
        {"name": "Trackside", "nightly_rate": _usd(600)},
        {"name": "Hub", "nightly_rate": _usd(250)},
        {"name": "Value", "nightly_rate": _usd(80)},
    ],
    "avg_daily_spend": _usd(200),
}


def test_plan_budget_over_mcp_returns_structured_plan():
    result = anyio.run(mcp.call_tool, "plan_budget", BUDGET_ARGS)
    plan = result.structured_content
    assert plan["chosen_tier"] == "Hub"
    assert plan["daily_allowance"] == 220.0
    assert plan["classification"] == "BUDGET"
    assert plan["allocation"]["food"] == 66.0


def test_plan_budget_schema_constraints():
    props = _tools()["plan_budget"].input_schema["properties"]
    assert props["days"]["minimum"] == 1
    assert props["nights"]["minimum"] == 0
    assert props["tiers"]["minItems"] == 1


@pytest.mark.parametrize(
    "bad",
    [{"days": 0}, {"tiers": []}, {"flight_cost": {"amount": -1, "currency": "USD"}}],
)
def test_plan_budget_schema_level_rejection(bad):
    with pytest.raises(ToolError) as exc:
        anyio.run(mcp.call_tool, "plan_budget", {**BUDGET_ARGS, **bad})
    assert not isinstance(exc.value, UnexpectedToolError)


def test_plan_budget_currency_mismatch_message_reaches_model():
    args = {**BUDGET_ARGS, "flight_cost": {"amount": 400, "currency": "EUR"}}
    with pytest.raises(ToolError, match="get_fx_rate") as exc:
        anyio.run(mcp.call_tool, "plan_budget", args)
    assert not isinstance(exc.value, UnexpectedToolError)


# ---------- get_circuit_info over MCP ----------

def test_get_circuit_info_returns_circuit():
    result = anyio.run(mcp.call_tool, "get_circuit_info", {"grand_prix": "Singapore GP"})
    circuit = result.structured_content
    assert circuit["circuit_key"] == 61
    assert circuit["airports"][0]["iata"] == "SIN"
    assert circuit["hotel_search_areas"]["trackside"]


def test_get_circuit_info_unknown_name_message_reaches_model():
    with pytest.raises(ToolError, match="Known Grands Prix") as exc:
        anyio.run(mcp.call_tool, "get_circuit_info", {"grand_prix": "Atlantis"})
    assert not isinstance(exc.value, UnexpectedToolError)


def test_get_circuit_info_ambiguous_country_message_reaches_model():
    with pytest.raises(ToolError, match="more than one race") as exc:
        anyio.run(mcp.call_tool, "get_circuit_info", {"grand_prix": "USA"})
    assert not isinstance(exc.value, UnexpectedToolError)


# ---------- suggest_trip_window over MCP ----------

def test_suggest_trip_window_over_mcp():
    args = {"first_day_local": "2027-10-08", "last_day_local": "2027-10-10", "days": 6}
    window = anyio.run(mcp.call_tool, "suggest_trip_window", args).structured_content
    assert window["outbound_date"] == "2027-10-07"
    assert window["return_date"] == "2027-10-12"
    assert window["nights"] == 5


def test_suggest_trip_window_too_short_message_reaches_model():
    args = {"first_day_local": "2027-10-08", "last_day_local": "2027-10-10", "days": 2}
    with pytest.raises(ToolError, match="at least 3 days") as exc:
        anyio.run(mcp.call_tool, "suggest_trip_window", args)
    assert not isinstance(exc.value, UnexpectedToolError)


def test_suggest_trip_window_rejects_huge_trip_length():
    args = {"first_day_local": "2027-10-08", "last_day_local": "2027-10-10", "days": 10_000_000}
    with pytest.raises(ToolError) as exc:
        anyio.run(mcp.call_tool, "suggest_trip_window", args)
    assert not isinstance(exc.value, UnexpectedToolError)
