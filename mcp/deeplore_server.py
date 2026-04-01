"""
Deeplore MCP server.

Supports two transports:
  - HTTP  (default): Streamable HTTP on /mcp, bearer token auth.
  - stdio (--stdio): For local use with Claude Desktop or similar.

HTTP usage:
  python mcp/deeplore_server.py
  # Runs on 0.0.0.0:8000 by default.
  # Set DEEPLORE_API_KEY to require auth. If unset, server is unauthenticated.
  # Set PORT to change the port.

Stdio usage:
  python mcp/deeplore_server.py --stdio
  # No auth. For local MCP clients only.

Client config (HTTP):
  {
    "mcpServers": {
      "deeplore": {
        "url": "https://your-host/mcp",
        "headers": { "Authorization": "Bearer YOUR_DEEPLORE_API_KEY" }
      }
    }
  }

Client config (stdio, local only):
  {
    "mcpServers": {
      "deeplore": {
        "command": "python3",
        "args": ["/path/to/deeplore/mcp/deeplore_server.py", "--stdio"],
        "env": { "OPENROUTER_API_KEY": "sk-or-..." }
      }
    }
  }
"""

import asyncio
import contextlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp import types
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from core.collection import Collection

# Config
API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
DEEPLORE_API_KEY = os.environ.get("DEEPLORE_API_KEY", "")  # Bearer token for HTTP auth
PORT = int(os.environ.get("PORT", 8000))
PROJECTS_DIR = str(Path(__file__).parent.parent / "projects")

# Collection cache
_collections: dict[str, Collection] = {}


def available_collections() -> list[str]:
    return [p.stem for p in Path(PROJECTS_DIR).glob("*.yaml")]


def get_collection(name: str) -> Collection:
    if name not in _collections:
        _collections[name] = Collection.load(name, API_KEY, PROJECTS_DIR)
    return _collections[name]


# MCP server (transport-agnostic)
server = Server("deeplore")


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    collections = available_collections()
    return [
        types.Tool(
            name="ask",
            description=(
                "Query a Deeplore knowledge collection. Returns a grounded answer "
                "from lecture notes and transcripts. "
                f"Available collections: {', '.join(collections)}"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "collection": {
                        "type": "string",
                        "description": f"Collection name. One of: {', '.join(collections)}",
                    },
                    "question": {
                        "type": "string",
                        "description": "Your question.",
                    },
                },
                "required": ["collection", "question"],
            },
        ),
        types.Tool(
            name="list_collections",
            description="List all available Deeplore knowledge collections.",
            inputSchema={"type": "object", "properties": {}},
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "list_collections":
        return [types.TextContent(type="text", text="\n".join(available_collections()))]

    if name == "ask":
        collection_name = arguments.get("collection", "")
        question = arguments.get("question", "")

        if not collection_name:
            return [types.TextContent(type="text", text="Error: 'collection' is required.")]

        available = available_collections()
        if collection_name not in available:
            return [types.TextContent(
                type="text",
                text=f"Unknown collection '{collection_name}'. Available: {', '.join(available)}",
            )]

        try:
            col = get_collection(collection_name)
            answer = col.query(question)
            return [types.TextContent(type="text", text=answer)]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Error: {e}")]

    raise ValueError(f"Unknown tool: {name}")


# Bearer auth middleware (only active when DEEPLORE_API_KEY is set)
class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if not DEEPLORE_API_KEY:
            return await call_next(request)  # Auth disabled

        # Health check bypasses auth
        if request.url.path == "/health":
            return await call_next(request)

        auth = request.headers.get("Authorization", "")
        if not auth.lower().startswith("bearer ") or auth[7:] != DEEPLORE_API_KEY:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)

        return await call_next(request)


# HTTP app
def build_http_app() -> Starlette:
    session_manager = StreamableHTTPSessionManager(app=server, stateless=True)

    async def handle_mcp(request: Request) -> Response:
        return await session_manager.handle_request(request)

    async def health(request: Request) -> JSONResponse:
        return JSONResponse({
            "status": "ok",
            "collections": available_collections(),
            "auth": bool(DEEPLORE_API_KEY),
        })

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with session_manager.run():
            yield

    return Starlette(
        lifespan=lifespan,
        middleware=[Middleware(BearerAuthMiddleware)],
        routes=[
            Route("/health", health, methods=["GET"]),
            Mount("/mcp", app=handle_mcp),
        ],
    )


# Stdio transport (local only)
async def run_stdio():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
    if "--stdio" in sys.argv:
        asyncio.run(run_stdio())
    else:
        app = build_http_app()
        print(f"Deeplore MCP server starting on port {PORT}")
        print(f"Collections: {', '.join(available_collections()) or 'none indexed yet'}")
        print(f"Auth: {'enabled' if DEEPLORE_API_KEY else 'disabled (set DEEPLORE_API_KEY to enable)'}")
        uvicorn.run(app, host="0.0.0.0", port=PORT)
