"""Anticipated tool failures.

All subclass the MCP SDK's ToolError so their message reaches the model. Any
other exception is treated by the SDK as a crash and the model sees only
"Error executing tool <name>".
"""

from mcp.server.mcpserver.exceptions import ToolError


class ToolInputError(ToolError):
    """The caller passed something invalid (bad date, unknown currency...)."""


class MissingApiKeyError(ToolError):
    """A tool that needs SerpApi was called without a configured key."""

    def __init__(self) -> None:
        super().__init__(
            "SerpApi key is not configured. Set it with /config (plugin option "
            "'serpapi_api_key'). Tools that don't search flights or hotels work without it."
        )


class UpstreamError(ToolError):
    """An external API failed or returned an error payload."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code
