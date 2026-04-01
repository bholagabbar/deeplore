# core/indexing.py
import asyncio
import os
import re
import json
import sqlite3
import time
from typing import Optional, List

import chromadb
from llama_index.core import (
    VectorStoreIndex,
    StorageContext,
    Document,
    Settings,
)
from llama_index.core.node_parser import (
    HierarchicalNodeParser,
    SentenceWindowNodeParser,
)
from llama_index.core.storage.docstore import SimpleDocumentStore
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai_like import OpenAILike

from core.ingestion import CollectionConfig


MAX_EMBED_CHARS = 30000  # ~7500 tokens, safely under text-embedding-3-small's 8192 limit


class RobustEmbedding(OpenAIEmbedding):
    """OpenAIEmbedding that truncates oversized inputs and retries on transient empty responses."""

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        truncated = [t[:MAX_EMBED_CHARS] if len(t) > MAX_EMBED_CHARS else t for t in texts]
        for attempt in range(4):
            try:
                return super()._get_text_embeddings(truncated)
            except ValueError as e:
                if "No embedding data received" in str(e) and attempt < 3:
                    wait = 2 ** attempt
                    print(f"\n  [embed] empty response, retrying in {wait}s (attempt {attempt + 1}/3)...")
                    time.sleep(wait)
                else:
                    raise


def get_embedding_model(config: CollectionConfig, api_key: str) -> RobustEmbedding:
    return RobustEmbedding(
        model=config.embedding_model,
        api_key=api_key,
        api_base="https://openrouter.ai/api/v1",
        embed_batch_size=32,
    )


def get_llm(model: str, api_key: str) -> OpenAILike:
    return OpenAILike(
        model=model,
        api_key=api_key,
        api_base="https://openrouter.ai/api/v1",
        context_window=200000,
    )


class SummaryStore:
    """SQLite-backed cache for document summaries."""

    def __init__(self, db_path: str):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS summaries (
                doc_id TEXT PRIMARY KEY,
                title TEXT,
                summary TEXT
            )
        """)
        self.conn.commit()

    def get(self, doc_id: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT summary FROM summaries WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return row[0] if row else None

    def set(self, doc_id: str, title: str, summary: str):
        self.conn.execute(
            "INSERT OR REPLACE INTO summaries (doc_id, title, summary) VALUES (?, ?, ?)",
            (doc_id, title, summary)
        )
        self.conn.commit()

    def all(self) -> list[dict]:
        rows = self.conn.execute("SELECT doc_id, title, summary FROM summaries").fetchall()
        return [{"doc_id": r[0], "title": r[1], "summary": r[2]} for r in rows]


class CollectionIndexer:

    def __init__(self, config: CollectionConfig, api_key: str):
        self.config = config
        self.api_key = api_key
        self.embed_model = get_embedding_model(config, api_key)
        self.llm = get_llm(config.llm_model, api_key)

        Settings.embed_model = self.embed_model
        Settings.llm = self.llm

        # Storage paths
        chroma_path = os.path.join(config.storage_dir, "chroma")
        db_path = os.path.join(config.storage_dir, "docstore.db")
        os.makedirs(chroma_path, exist_ok=True)

        self.chroma_client = chromadb.PersistentClient(path=chroma_path)
        self.summary_store = SummaryStore(db_path)
        self.storage_dir = config.storage_dir

        # Indexes (loaded after build/load)
        self.hier_index: Optional[VectorStoreIndex] = None
        self.transcript_index: Optional[VectorStoreIndex] = None

    def _generate_summaries(self, notes_docs: list[Document]) -> None:
        """Generate and cache per-doc summaries using LLM."""
        for doc in notes_docs:
            doc_id = doc.metadata["doc_id"]
            existing = self.summary_store.get(doc_id)
            if existing:
                continue

            print(f"  Generating summary for: {doc.metadata['title'][:60]}...")
            prompt = f"""Summarize the core theme and key teachings of this lecture in 3-5 sentences.
Focus on: what is the central philosophical point, what analogy or framework is used, and what is the practical takeaway.

Title: {doc.metadata['title']}
Notes excerpt (first 1500 chars): {doc.text[:1500]}

Summary:"""
            try:
                summary = self.llm.complete(prompt).text.strip()
            except Exception as e:
                print(f"    Warning: summary generation failed: {e}")
                summary = doc.text[:300]

            self.summary_store.set(doc_id, doc.metadata["title"], summary)

    def build(self, notes_docs: list[Document], transcript_docs: list[Document]) -> None:
        """Build all indexes from documents."""
        print(f"Building indexes for {self.config.name}...")
        print(f"  {len(notes_docs)} notes docs, {len(transcript_docs)} transcript docs")

        # Step 1: Generate summaries
        print("Generating document summaries...")
        self._generate_summaries(notes_docs)

        # Step 2: Build hierarchical notes index
        print("Building hierarchical notes index...")
        self._build_hier_index(notes_docs)

        # Step 3: Build sentence window transcript index
        print("Building sentence window transcript index...")
        self._build_transcript_index(transcript_docs)

        print("Done building indexes.")

    def _build_hier_index(self, notes_docs: list[Document]) -> None:
        parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=self.config.chunk_sizes
        )
        nodes = parser.get_nodes_from_documents(notes_docs)

        # Delete existing collection and recreate
        try:
            self.chroma_client.delete_collection("notes")
        except Exception:
            pass
        chroma_coll = self.chroma_client.get_or_create_collection("notes")
        vector_store = ChromaVectorStore(chroma_collection=chroma_coll)

        docstore = SimpleDocumentStore()
        storage_context = StorageContext.from_defaults(
            vector_store=vector_store,
            docstore=docstore,
        )

        self.hier_index = VectorStoreIndex(
            nodes,
            storage_context=storage_context,
            show_progress=True,
        )

        # Persist docstore
        docstore_path = os.path.join(self.storage_dir, "notes_docstore")
        os.makedirs(docstore_path, exist_ok=True)
        storage_context.persist(persist_dir=docstore_path)

    def _build_transcript_index(self, transcript_docs: list[Document]) -> None:
        window_parser = SentenceWindowNodeParser.from_defaults(
            window_size=self.config.sentence_window_size,
            window_metadata_key="window",
            original_text_metadata_key="original_text",
        )
        transcript_nodes = window_parser.get_nodes_from_documents(transcript_docs)

        try:
            self.chroma_client.delete_collection("transcripts")
        except Exception:
            pass
        chroma_coll = self.chroma_client.get_or_create_collection("transcripts")
        vector_store = ChromaVectorStore(chroma_collection=chroma_coll)

        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        self.transcript_index = VectorStoreIndex(
            transcript_nodes,
            storage_context=storage_context,
            show_progress=True,
        )

    def load(self) -> None:
        """Load existing indexes from storage."""
        chroma_path = os.path.join(self.config.storage_dir, "chroma")
        self.chroma_client = chromadb.PersistentClient(path=chroma_path)

        # Load hierarchical notes index
        notes_docstore_path = os.path.join(self.config.storage_dir, "notes_docstore")
        notes_coll = self.chroma_client.get_or_create_collection("notes")
        notes_vector_store = ChromaVectorStore(chroma_collection=notes_coll)

        notes_storage_context = StorageContext.from_defaults(
            vector_store=notes_vector_store,
            persist_dir=notes_docstore_path,
        )
        self.hier_index = VectorStoreIndex.from_vector_store(
            notes_vector_store,
            storage_context=notes_storage_context,
        )
        self.notes_storage_context = notes_storage_context

        # Load transcript index
        transcript_coll = self.chroma_client.get_or_create_collection("transcripts")
        transcript_vector_store = ChromaVectorStore(chroma_collection=transcript_coll)
        self.transcript_index = VectorStoreIndex.from_vector_store(transcript_vector_store)


class GraphIndexer:
    """Wraps LightRAG for graph extraction and context retrieval (NOT answer generation)."""

    def __init__(self, config: CollectionConfig, api_key: str):
        self.config = config
        self.api_key = api_key
        self.working_dir = os.path.join(config.storage_dir, "lightrag")
        self._rag = None

    def _ensure_rag(self):
        """Lazily initialize LightRAG instance."""
        if self._rag is not None:
            return

        try:
            from lightrag import LightRAG, QueryParam
            from lightrag.llm.openai import openai_complete_if_cache, openai_embed
            from lightrag.utils import EmbeddingFunc
        except ImportError as exc:
            raise ImportError(
                "lightrag-hku is required for graph features. "
                "Run: pip install lightrag-hku"
            ) from exc

        os.makedirs(self.working_dir, exist_ok=True)

        api_key = self.api_key
        llm_model = self.config.llm_model
        embedding_model = self.config.embedding_model
        embedding_dim = self.config.embedding_dim

        async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            return await openai_complete_if_cache(
                llm_model,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages or [],
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
                **kwargs,
            )

        async def embed_func(texts):
            return await openai_embed(
                texts,
                model=embedding_model,
                api_key=api_key,
                base_url="https://openrouter.ai/api/v1",
            )

        self._rag = LightRAG(
            working_dir=self.working_dir,
            llm_model_func=llm_func,
            embedding_func=EmbeddingFunc(
                embedding_dim=embedding_dim,
                max_token_size=8192,
                func=embed_func,
            ),
        )

    async def build(self, docs: list) -> None:
        """Insert all docs into LightRAG for graph extraction."""
        self._ensure_rag()
        texts = []
        for doc in docs:
            doc_id = doc.metadata.get("doc_id", "")
            prefix = f"[DOC: {doc_id}] " if doc_id else ""
            texts.append(prefix + doc.text)

        if texts:
            await self._rag.ainsert(texts)

    async def query_graph(self, query: str, mode: str = "hybrid") -> tuple:
        """
        Retrieve graph context without generating an answer.
        Returns (graph_context: str, focus_doc_ids: list[str]).
        Falls back to ("", []) if graph is not built or errors occur.
        """
        if not os.path.isdir(self.working_dir):
            return ("", [])

        # Check if graph has been built (at least one KV store file exists)
        kv_file = os.path.join(self.working_dir, "kv_store_text_chunks.json")
        if not os.path.isfile(kv_file):
            return ("", [])

        try:
            self._ensure_rag()
            from lightrag import QueryParam

            result = await self._rag.aquery(
                query,
                param=QueryParam(mode=mode, only_need_context=True),
            )

            graph_context = result if isinstance(result, str) else str(result)

            # Parse [DOC: ...] tags from context to extract focus doc IDs
            focus_doc_ids = list(dict.fromkeys(
                re.findall(r"\[DOC:\s*([^\]]+)\]", graph_context)
            ))

            return (graph_context, focus_doc_ids)
        except Exception as exc:
            print(f"[GraphIndexer] query_graph failed (non-fatal): {exc}")
            return ("", [])
