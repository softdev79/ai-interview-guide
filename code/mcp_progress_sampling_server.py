"""
MCP server showing the 3 SERVER -> CLIENT features from the interview scenario:
progress notifications, log messages, and sampling (asking the client's LLM to summarise).

Needs the MCP Python SDK:   pip install "mcp[cli]"
Run locally (stdio):        python mcp_progress_sampling_server.py
Run remotely (HTTP):        python mcp_progress_sampling_server.py --http
Run "broken" like the LB:   python mcp_progress_sampling_server.py --http --stateless
Inspect it:                 npx @modelcontextprotocol/inspector

What to observe:
- stdio / stateful HTTP (SSE): progress bar + logs stream live, sampling works (if the client supports it).
- stateless + JSON responses: tool still returns, but progress/logs are dropped and sampling fails,
  because there is no session/channel for server-initiated messages.
"""
import asyncio
import sys

from mcp.server.fastmcp import Context, FastMCP
from mcp.types import SamplingMessage, TextContent

STATELESS = "--stateless" in sys.argv
mcp = FastMCP("report-tools", stateless_http=STATELESS, json_response=STATELESS)


@mcp.tool()
async def fetch_and_summarise(source: str, ctx: Context) -> str:
    """Fetch rows from an internal source and summarise them using the CLIENT's LLM (sampling)."""
    rows = []
    total = 5
    for i in range(total):
        await asyncio.sleep(0.5)                       # pretend to fetch a page of data
        rows.append(f"{source} row {i}: revenue {100 + i * 7}")
        await ctx.report_progress(progress=i + 1, total=total)   # -> notifications/progress
        await ctx.info(f"fetched page {i + 1}/{total}")           # -> notifications/message (log)

    data = "\n".join(rows)
    try:
        # Sampling: a server -> client REQUEST. The client runs its own LLM (and may ask the user to approve).
        # The server needs no API key; the host chooses the model and pays for the tokens.
        result = await ctx.session.create_message(
            messages=[SamplingMessage(role="user",
                                      content=TextContent(type="text", text=f"Summarise in 2 lines:\n{data}"))],
            max_tokens=150,
        )
        summary = result.content.text if result.content.type == "text" else str(result.content)
        return f"Summary:\n{summary}"
    except Exception as e:
        # The production bug from the interview: swallowing this makes the feature "silently stop".
        # Fail LOUDLY: log it and tell the caller.
        await ctx.error(f"sampling failed: {e!r}")
        return f"[WARNING: summarisation unavailable ({type(e).__name__}); returning raw data]\n{data}"


@mcp.tool()
def add(a: int, b: int) -> int:
    """Plain request/response tool: works in every mode, including stateless behind a load balancer."""
    return a + b


if __name__ == "__main__":
    mcp.run(transport="streamable-http" if "--http" in sys.argv else "stdio")
