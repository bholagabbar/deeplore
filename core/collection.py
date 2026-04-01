# core/collection.py
import os
from llama_index.core import Settings

from core.ingestion import CollectionConfig, load_collection
from core.indexing import CollectionIndexer, GraphIndexer, get_llm
from core.retrieval import CollectionRetriever, GraphRetriever, RetrievalResult
from core.composer import compose_answer


class Collection:
    """Public interface for a knowledge collection."""

    def __init__(self, config: CollectionConfig, api_key: str):
        self.config = config
        self.api_key = api_key

        self.llm = get_llm(config.llm_answer_model, api_key)
        self.indexer = CollectionIndexer(config, api_key)
        self._retriever: CollectionRetriever | None = None
        self._graph_indexer: GraphIndexer | None = None
        self._graph_retriever: GraphRetriever | None = None

    @classmethod
    def load(cls, collection_name: str, api_key: str, projects_dir: str = "projects") -> "Collection":
        """Load a collection from existing indexes."""
        config = CollectionConfig.load(collection_name, projects_dir)
        coll = cls(config, api_key)
        coll.indexer.load()

        Settings.embed_model = coll.indexer.embed_model
        Settings.llm = coll.indexer.llm

        # Optionally wire up graph components
        graph_retriever = None
        if config.graph_enabled:
            lightrag_dir = os.path.join(config.storage_dir, "lightrag")
            if os.path.isdir(lightrag_dir):
                try:
                    coll._graph_indexer = GraphIndexer(config, api_key)
                    coll._graph_retriever = GraphRetriever(coll._graph_indexer)
                    graph_retriever = coll._graph_retriever
                    print(f"[Collection] Graph layer enabled for '{config.name}'")
                except Exception as exc:
                    print(f"[Collection] Warning: failed to init graph layer (non-fatal): {exc}")
            else:
                print(
                    f"[Collection] Warning: graph_enabled=true but lightrag/ dir not found at "
                    f"'{lightrag_dir}'. Run 'scripts/ingest.py --graph' to build the graph."
                )

        coll._retriever = CollectionRetriever(
            coll.indexer,
            coll.indexer.summary_store,
            config,
            graph_retriever=graph_retriever,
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
