# mcp/vedanta_server.py
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp import types

from mcp.base_server import BaseKnowledgeServer

API_KEY = os.environ.get("OPENROUTER_API_KEY", "")

server = Server("vedanta")
knowledge_server: BaseKnowledgeServer | None = None


@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="ask_vedanta",
            description="Query Shreyans's Vedanta study notes and lecture transcripts",
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "Your question about Vedanta teachings",
                    }
                },
                "required": ["question"],
            },
        )
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    global knowledge_server
    if knowledge_server is None:
        knowledge_server = BaseKnowledgeServer("vedanta", API_KEY)

    if name == "ask_vedanta":
        question = arguments.get("question", "")
        answer = knowledge_server.query(question)
        return [types.TextContent(type="text", text=answer)]

    raise ValueError(f"Unknown tool: {name}")


async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


if __name__ == "__main__":
    asyncio.run(main())
