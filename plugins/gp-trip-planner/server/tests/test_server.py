"""Server-level checks: tools are registered and anticipated errors reach the model."""

import anyio
import pytest
from mcp.server.mcpserver.exceptions import ToolError, UnexpectedToolError

from gp_trip.server import mcp


def test_expected_tools_registered():
    tools = anyio.run(mcp.list_tools)
    assert {t.name for t in tools} == {"get_fx_rate", "search_flights", "search_hotels"}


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
