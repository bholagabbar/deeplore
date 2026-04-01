"""
Deeplore MCP server — Streamable HTTP transport (MCP spec 2025-03-26).

Usage:
  OPENROUTER_API_KEY=sk-or-... DEEPLORE_API_KEY=your-secret python mcp/deeplore_server.py

Endpoints:
  GET  /health   status + available collections (no auth required)
  POST /mcp      MCP Streamable HTTP endpoint (bearer token auth)

Client config:
  {
    "mcpServers": {
      "deeplore": {
        "url": "https://your-host/mcp",
        "headers": { "Authorization": "Bearer your-secret" }
      }
    }
  }

Environment variables:
  OPENROUTER_API_KEY   required — used to call the LLM for answer composition
  DEEPLORE_API_KEY     recommended — bearer token for auth (server is open if unset)
  PORT                 optional — defaults to 5673
"""

import contextlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp import types
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Mount, Route

from core.collection import Collection

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
DEEPLORE_API_KEY = os.environ.get("DEEPLORE_API_KEY", "")
PORT = int(os.environ.get("PORT", 5673))
PROJECTS_DIR = str(Path(__file__).parent.parent / "projects")

_collections: dict[str, Collection] = {}


def available_collections() -> list[str]:
    return [p.stem for p in Path(PROJECTS_DIR).glob("*.yaml")]


def get_collection(name: str) -> Collection:
    if name not in _collections:
        _collections[name] = Collection.load(name, API_KEY, PROJECTS_DIR)
    return _collections[name]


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


class BearerAuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        if not DEEPLORE_API_KEY or request.url.path == "/health":
            return await call_next(request)
        # Accept token via Authorization header or ?api_key= query param
        auth = request.headers.get("Authorization", "")
        query_key = request.query_params.get("api_key", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else query_key
        if token != DEEPLORE_API_KEY:
            return JSONResponse({"error": "Unauthorized"}, status_code=401)
        return await call_next(request)


def build_app() -> Starlette:
    session_manager = StreamableHTTPSessionManager(app=server, stateless=True)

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
            Mount("/mcp", app=session_manager.handle_request),
        ],
    )


if __name__ == "__main__":
    print(f"Deeplore MCP server starting on port {PORT}")
    print(f"Collections: {', '.join(available_collections()) or 'none indexed yet'}")
    print(f"Auth: {'enabled' if DEEPLORE_API_KEY else 'disabled (set DEEPLORE_API_KEY to enable)'}")
    uvicorn.run(build_app(), host="0.0.0.0", port=PORT)
