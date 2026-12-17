"""The research agent's MCP client: Kaveri's MCP tools as LangChain tools (midstone 9).

One MCP session (stdio, `python -m src.mcp_server`) lives on a background event
loop for the life of the process, so each tool call is a message, not a new
server start. The model sees each tool as `mcp_<name>`; the trace records it as
`mcp:<name>`.
"""
from __future__ import annotations

import asyncio
import atexit
import os
import sys
import threading
from contextlib import AsyncExitStack
from functools import lru_cache
from typing import Any

from pydantic import create_model

from langchain_core.tools import StructuredTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_S = 120


class McpBridge:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.stack = None
        self.session = None
        try:
            self.tools = self._run(self._open())
        except Exception:
            self.close()
            raise
        atexit.register(self.close)

    def _run(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(TIMEOUT_S)

    async def _open(self):
        self.stack = AsyncExitStack()
        params = StdioServerParameters(command=sys.executable, args=["-m", "src.mcp_server"],
                                       cwd=ROOT, env=dict(os.environ))
        read, write = await self.stack.enter_async_context(stdio_client(params))
        self.session = await self.stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        return (await self.session.list_tools()).tools

    def call(self, name: str, args: dict) -> str:
        result = self._run(self.session.call_tool(name, args))
        if getattr(result, "isError", False):
            raise RuntimeError("MCP tool returned an error")
        return "\n".join(getattr(c, "text", "") for c in result.content)

    @staticmethod
    def _args_model(tool) -> Any:
        schema = getattr(tool, "inputSchema", None) or getattr(tool, "input_schema", None) or {}
        properties = schema.get("properties", {})
        required = set(schema.get("required", []))
        types = {"string": str, "integer": int, "number": float, "boolean": bool, "object": dict, "array": list}
        fields = {}
        for key, spec in properties.items():
            typ = types.get(spec.get("type"), Any)
            default = ... if key in required else spec.get("default", None)
            fields[key] = (typ, default)
        return create_model(f"MCP_{tool.name}_Args", **fields)

    def close(self):
        if self.stack is not None:
            try:
                self._run(self.stack.aclose())
            except Exception:  # noqa: BLE001 - shutting down
                pass
            self.stack = None
        if self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        if self.thread.is_alive() and threading.current_thread() is not self.thread:
            self.thread.join(timeout=2)


@lru_cache(maxsize=1)
def bridge() -> McpBridge:
    return McpBridge()


def tool_names() -> list[str]:
    return [t.name for t in bridge().tools]


def mcp_tools() -> list[StructuredTool]:
    b = bridge()
    out = []
    for t in b.tools:
        def call(_name=t.name, **kwargs):
            return b.call(_name, kwargs)
        out.append(StructuredTool.from_function(
            func=call, name=f"mcp_{t.name}", description=f"(MCP) {t.description}",
            args_schema=b._args_model(t)))
    return out
