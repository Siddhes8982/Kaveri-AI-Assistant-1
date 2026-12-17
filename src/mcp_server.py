"""Kaveri Exports' tools as an MCP server (midstone 9).

Save as src/mcp_server.py and fill in every ____ .

Any MCP client can use them: the research agent, Claude Desktop, the MCP Inspector.

    python -m src.mcp_server                       # stdio transport
    npx @modelcontextprotocol/inspector python -m src.mcp_server
"""
from __future__ import annotations

import json
import contextlib
import logging
import sys
from src import rag as _rag

try:  # mcp 2.x renamed FastMCP to MCPServer; the decorators are the same
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP

mcp = FastMCP("kaveri-tools")
log = logging.getLogger(__name__)

# Initialize model imports before FastMCP dispatches synchronous tools to worker threads.
# Loading a local embedding model under the SDK's worker import lock can stall startup.
try:
    with contextlib.redirect_stdout(sys.stderr):
        _rag.embedder()
        _rag.load()
except Exception:
    pass


@mcp.tool()
async def search_docs(question: str, k: int = 4) -> str:
    """Search the 12 Kaveri Exports policy documents. Returns the best passages with their source file."""
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= 8:
        raise ValueError("k must be between 1 and 8")
    try:
        # stdout is the stdio JSON-RPC channel; keep progress output off that pipe.
        with contextlib.redirect_stdout(sys.stderr):
            hits = _rag.retrieve(question, k)
        return json.dumps([{"source": chunk.source, "page": chunk.page,
                            "score": float(score), "text": chunk.text}
                           for score, chunk in hits], ensure_ascii=False)
    except Exception as exc:
        log.warning("Document retrieval failed (%s)", type(exc).__name__)
        return json.dumps({"error": f"Document search unavailable ({type(exc).__name__})."})


@mcp.tool()
def web_research(query: str) -> str:
    """Research a topic on the web: Google results (SerpAPI) and the Wikipedia summary, with URLs."""
    from src.agent import serpapi_search, wikipedia
    result = {}
    try:
        result["web"] = json.loads(serpapi_search.invoke({"query": query}))
    except Exception as exc:
        result["web"] = {"error": f"Research source unavailable ({type(exc).__name__})."}
    wiki_query = query
    try:
        result["wikipedia"] = json.loads(wikipedia.invoke({"query": wiki_query}))
        if not result["wikipedia"].get("summary") and "vector" in query.casefold():
            # Wikipedia search is less reliable for multi-product queries; retry a
            # broader topic and disclose the actual query used in the response.
            wiki_query = "Vector database"
            result["wikipedia"] = json.loads(wikipedia.invoke({"query": wiki_query}))
    except Exception as exc:
        result["wikipedia"] = {"error": f"Research source unavailable ({type(exc).__name__})."}
    result["wikipedia_query"] = wiki_query
    return json.dumps(result, ensure_ascii=False)


@mcp.tool()
def query_sales(question: str) -> str:
    """Answer a question from the Kaveri Exports sales database with one read-only SQL query."""
    from src.security import UnsafeSQL, screen_request, screen_sql_request
    from src.sql_assistant import SqlAssistant
    refused = screen_sql_request(question)
    refused = refused or screen_request(question)
    if refused:
        return json.dumps({"blocked": True, "answer": refused})
    try:
        out = SqlAssistant().ask(question)
    except UnsafeSQL:
        return json.dumps({"blocked": True, "answer": "I can only run one read-only SELECT query."})
    except Exception as exc:
        return json.dumps({"blocked": False, "error": f"Sales lookup unavailable ({type(exc).__name__})."})
    return json.dumps({k: out[k] for k in ("sql", "answer_value", "answer")}, default=str)


if __name__ == "__main__":
    mcp.run()
