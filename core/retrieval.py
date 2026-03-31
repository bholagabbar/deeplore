# core/retrieval.py
import os
import requests
from dataclasses import dataclass, field
from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.retrievers import AutoMergingRetriever
from llama_index.core.postprocessor import MetadataReplacementPostProcessor
from llama_index.core.schema import NodeWithScore

from core.ingestion import CollectionConfig
from core.indexing import CollectionIndexer, SummaryStore

RERANKER_URL = os.environ.get("RERANKER_URL", "http://localhost:8080")


@dataclass
class RetrievalResult:
    themes: list[dict] = field(default_factory=list)
    sections: list[NodeWithScore] = field(default_factory=list)
    verbatim: list[NodeWithScore] = field(default_factory=list)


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

    def __init__(self, indexer: CollectionIndexer, summary_store: SummaryStore, config: CollectionConfig):
        self.indexer = indexer
        self.summary_store = summary_store
        self.config = config

        self.rerank_top_n = config.rerank_top_n

    def retrieve(self, query: str) -> RetrievalResult:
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
        base_retriever = self.indexer.hier_index.as_retriever(
            similarity_top_k=self.config.similarity_top_k
        )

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

        return RetrievalResult(themes=themes, sections=sections, verbatim=verbatim)
