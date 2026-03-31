# mcp/server.py — Deeplore unified MCP server
# One process, all collections, two tools: ask + list_collections
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

from core.collection import Collection

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
CONFIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config")

server = Server("deeplore")

# Cache loaded collections so we don't re-index on every call
_collections: dict[str, Collection] = {}


def get_collection(name: str) -> Collection:
    if name not in _collections:
        _collections[name] = Collection.load(name, API_KEY, CONFIG_DIR)
    return _collections[name]


def available_collections() -> list[str]:
    return [p.stem for p in Path(CONFIG_DIR).glob("*.yaml")]


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="ask",
            description=(
                "Query a Deeplore knowledge collection. "
                "Returns a grounded answer from lecture notes + transcripts. "
                f"Available collections: {', '.join(available_collections())}"
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "collection": {
                        "type": "string",
                        "description": "Collection name (e.g. 'vedanta', 'svoboda')",
                    },
                    "question": {
                        "type": "string",
                        "description": "Your question",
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
        cols = available_collections()
        return [types.TextContent(type="text", text="\n".join(cols))]

    if name == "ask":
        collection_name = arguments.get("collection", "")
        question = arguments.get("question", "")

        if not collection_name:
            return [types.TextContent(type="text", text="Error: 'collection' is required.")]

        if collection_name not in available_collections():
            return [types.TextContent(
                type="text",
                text=f"Unknown collection '{collection_name}'. Available: {', '.join(available_collections())}"
            )]

        try:
            col = get_collection(collection_name)
            answer = col.query(question)
            return [types.TextContent(type="text", text=answer)]
        except Exception as e:
            return [types.TextContent(type="text", text=f"Error querying collection: {e}")]

    raise ValueError(f"Unknown tool: {name}")


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
