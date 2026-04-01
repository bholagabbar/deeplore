# core/collection.py
import os
from llama_index.core import Settings

from core.ingestion import CollectionConfig, load_collection
from core.indexing import CollectionIndexer, get_llm
from core.retrieval import CollectionRetriever, RetrievalResult
from core.composer import compose_answer


class Collection:
    """Public interface for a knowledge collection."""

    def __init__(self, config: CollectionConfig, api_key: str):
        self.config = config
        self.api_key = api_key

        self.llm = get_llm(config.llm_answer_model, api_key)
        self.indexer = CollectionIndexer(config, api_key)
        self._retriever: CollectionRetriever | None = None

    @classmethod
    def load(cls, collection_name: str, api_key: str, projects_dir: str = "projects") -> "Collection":
        """Load a collection from existing indexes."""
        config = CollectionConfig.load(collection_name, projects_dir)
        coll = cls(config, api_key)
        coll.indexer.load()

        Settings.embed_model = coll.indexer.embed_model
        Settings.llm = coll.indexer.llm

        coll._retriever = CollectionRetriever(
            coll.indexer,
            coll.indexer.summary_store,
            config,
        )
        return coll

    def retrieve(self, query: str) -> RetrievalResult:
        if self._retriever is None:
            raise RuntimeError("Collection not loaded. Call Collection.load() first.")
        return self._retriever.retrieve(query)

    def compose_answer(self, query: str, result: RetrievalResult) -> str:
        return compose_answer(query, result, self.config, self.llm)

    def query(self, question: str) -> str:
        result = self.retrieve(question)
        return self.compose_answer(question, result)
