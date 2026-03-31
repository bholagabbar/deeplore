# mcp/base_server.py
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.collection import Collection


class BaseKnowledgeServer:
    """Thin MCP wrapper around Collection."""

    def __init__(self, collection_name: str, api_key: str = None):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        self.collection = Collection.load(collection_name, self.api_key)

    def query(self, question: str) -> str:
        result = self.collection.retrieve(question)
        return self.collection.compose_answer(question, result)
