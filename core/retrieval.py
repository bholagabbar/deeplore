# core/retrieval.py
import asyncio
import os
import requests
from dataclasses import dataclass, field
from typing import Any, Optional

from llama_index.core import QueryBundle
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.schema import NodeWithScore

from core.ingestion import CollectionConfig
from core.indexing import CollectionIndexer, GraphIndexer, SummaryStore

RERANKER_URL = os.environ.get("RERANKER_URL", "http://localhost:8080")


@dataclass
class RetrievalResult:
    themes: list[dict] = field(default_factory=list)
    sections: list[NodeWithScore] = field(default_factory=list)
    verbatim: list[NodeWithScore] = field(default_factory=list)
    graph_context: str = ""
    focus_doc_ids: list[str] = field(default_factory=list)


class GraphRetriever:
    """Retrieves graph context using GraphIndexer. Safe to call even if graph is not built."""

    def __init__(self, graph_indexer: GraphIndexer):
        self.graph_indexer = graph_indexer

    async def retrieve(self, query: str, mode: str = "hybrid") -> tuple:
        """
        Returns (graph_context: str, focus_doc_ids: list[str]).
        Returns ("", []) on any failure or if graph is not built.
        """
        try:
            return await self.graph_indexer.query_graph(query, mode=mode)
        except Exception as exc:
            print(f"[GraphRetriever] retrieve failed (non-fatal): {exc}")
            return ("", [])


def deduplicate_by_content(nodes: list[NodeWithScore], threshold: int = 100) -> list[NodeWithScore]:
    """Remove near-duplicate nodes by comparing text prefixes."""
    seen = set()
    unique = []
    for node in nodes:
        key = node.text[:threshold].strip()
        if key not in seen:
            seen.add(key)
            unique.append(node)
    return unique


class CollectionRetriever:

    def __init__(
        self,
        indexer: CollectionIndexer,
        summary_store: SummaryStore,
        config: CollectionConfig,
        graph_retriever: Optional[GraphRetriever] = None,
    ):
        self.indexer = indexer
        self.summary_store = summary_store
        self.config = config
        self.graph_retriever = graph_retriever

        self.rerank_top_n = config.rerank_top_n

    def retrieve(self, query: str) -> RetrievalResult:
        # --- STEP 0: Graph retrieval (parallel with vector retrieval) ---
        graph_context = ""
        focus_doc_ids: list[str] = []

        if self.graph_retriever is not None:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # If we're already in an async context, schedule as task
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                        future = executor.submit(
                            asyncio.run,
                            self.graph_retriever.retrieve(
                                query, mode=self.config.graph_query_mode
                            ),
                        )
                        graph_context, focus_doc_ids = future.result(timeout=30)
                else:
                    graph_context, focus_doc_ids = loop.run_until_complete(
                        self.graph_retriever.retrieve(
                            query, mode=self.config.graph_query_mode
                        )
                    )
            except Exception as exc:
                print(f"[CollectionRetriever] graph retrieval failed (non-fatal): {exc}")
                graph_context = ""
                focus_doc_ids = []

        # --- STEP 1: Theme retrieval from summary store ---
        # Simple keyword/semantic matching against stored summaries
        all_summaries = self.summary_store.all()
        # Use a simple heuristic: return top 3 summaries (the real semantic ranking
        # comes from the vector index; summaries give lecture-level context)
        themes = all_summaries[:3]  # Will be improved with semantic search

        # Actually do semantic retrieval for themes using the hier_index
        theme_retriever = self.indexer.hier_index.as_retriever(
            similarity_top_k=3
        )
        theme_nodes = theme_retriever.retrieve(query)

        # Build themes from retrieved doc-level context
        seen_docs = set()
        themes = []
        for node in theme_nodes:
            doc_id = node.metadata.get("doc_id", "")
            if doc_id and doc_id not in seen_docs:
                seen_docs.add(doc_id)
                summary = self.summary_store.get(doc_id) or node.text[:200]
                themes.append({
                    "doc_id": doc_id,
                    "title": node.metadata.get("title", ""),
                    "date": node.metadata.get("date", ""),
                    "summary": summary,
                    "score": node.score,
                })

        # --- STEP 2: Section retrieval with auto-merging ---
        # Apply focus_doc_ids filter if graph returned results
        notes_filters = None
        if focus_doc_ids:
            from llama_index.core.vector_stores import MetadataFilters, MetadataFilter, FilterOperator
            notes_filters = MetadataFilters(
                filters=[
                    MetadataFilter(
                        key="doc_id",
                        value=doc_id,
                        operator=FilterOperator.EQ,
                    )
                    for doc_id in focus_doc_ids
                ],
                condition="or",
            )

        base_retriever_kwargs = {"similarity_top_k": self.config.similarity_top_k}
        if notes_filters:
            base_retriever_kwargs["filters"] = notes_filters

        base_retriever = self.indexer.hier_index.as_retriever(**base_retriever_kwargs)

        # Try auto-merging if storage context is available
        try:
            section_retriever = AutoMergingRetriever(
                base_retriever,
                storage_context=self.indexer.notes_storage_context,
                verbose=False,
            )
            section_nodes = section_retriever.retrieve(query)
        except Exception:
            section_nodes = base_retriever.retrieve(query)

        # --- STEP 3: Transcript window retrieval ---
        transcript_retriever = self.indexer.transcript_index.as_retriever(
            similarity_top_k=self.config.similarity_top_k,
        )
        raw_transcript_nodes = transcript_retriever.retrieve(query)

        # Apply metadata replacement (swap chunk for window)
        metadata_replacer = MetadataReplacementPostProcessor(
            target_metadata_key="window"
        )
        transcript_nodes = metadata_replacer.postprocess_nodes(
            raw_transcript_nodes, query_bundle=QueryBundle(query_str=query)
        )

        # --- STEP 4: Fusion + Dedup ---
        all_nodes = section_nodes + transcript_nodes
        all_nodes = deduplicate_by_content(all_nodes)

        # --- STEP 5: Rerank via TEI HTTP sidecar (or fallback to top-K) ---
        try:
            resp = requests.post(
                f"{RERANKER_URL}/rerank",
                json={"query": query, "texts": [n.text for n in all_nodes]},
                timeout=10,
            )
            resp.raise_for_status()
            scores = resp.json()  # [{index, score}, ...]
            for item in scores:
                all_nodes[item["index"]].score = item["score"]
            all_nodes.sort(key=lambda n: n.score or 0, reverse=True)
            final_nodes = all_nodes[:self.rerank_top_n]
        except Exception as e:
            # Reranker not available (not running Docker yet) — fall back to top-K
            final_nodes = all_nodes[:self.rerank_top_n]

        # Filter by min score
        final_nodes = [
            n for n in final_nodes
            if n.score is None or n.score >= self.config.min_score_threshold
        ]

        # Split into sections vs verbatim
        sections = [n for n in final_nodes if n.metadata.get("source_type") == "notes"]
        verbatim = [n for n in final_nodes if n.metadata.get("source_type") == "transcript"]

        return RetrievalResult(
            themes=themes,
            sections=sections,
            verbatim=verbatim,
            graph_context=graph_context,
            focus_doc_ids=focus_doc_ids,
        )
