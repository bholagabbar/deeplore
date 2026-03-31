# deeplore — Architecture Specification
**Version:** 1.0  
**Author:** Jarvis  
**Date:** 2026-03-30  
**Status:** Ready for implementation

---

## Overview

`deeplore` is a universal, self-hosted knowledge retrieval system. It supports multiple independent knowledge collections (Vedanta, Svoboda, etc.) over a single shared RAG pipeline. Each collection is exposed via an MCP server tool, consumable by Jarvis or any LLM client.

The system is designed for **deep, grounded, contextually-aware answers** — not keyword retrieval. It fuses document-level themes, section-level teachings, and verbatim speaker context into a single composed answer.

---

## Repository Structure

```
~/Code/deeplore/
├── README.md
├── pyproject.toml               # dependencies
├── config/
│   ├── vedanta.yaml             # collection config
│   ├── svoboda.yaml             # collection config
│   └── <name>.yaml              # add new collections here
├── core/
│   ├── __init__.py
│   ├── ingestion.py             # data loading + document construction
│   ├── indexing.py              # all three indexes, build + persist
│   ├── retrieval.py             # retrieval pipeline, fusion, rerank
│   ├── composer.py              # prompt assembly + LLM call
│   └── collection.py            # Collection class — ties it all together
├── mcp/
│   ├── base_server.py           # shared MCP server scaffold
│   ├── vedanta_server.py        # thin wrapper: collection=vedanta
│   ├── svoboda_server.py        # thin wrapper: collection=svoboda
│   └── <name>_server.py        # new collection = copy + rename
├── data/
│   ├── vedanta/
│   │   └── raw/                 # JSON files (same format as current vedanta-rag)
│   ├── svoboda/
│   │   └── raw/
│   └── <name>/
│       └── raw/
├── storage/
│   ├── vedanta/
│   │   ├── chroma/              # ChromaDB vector indexes
│   │   └── docstore.db          # SQLite: parent docs + summaries
│   ├── svoboda/
│   └── <name>/
└── scripts/
    ├── ingest.py                # CLI: python ingest.py --collection vedanta
    ├── reindex.py               # CLI: rebuild indexes from raw data
    └── add_collection.py        # CLI: scaffold a new collection from template
```

---

## Data Format (Universal)

Every collection uses the same JSON schema. Ingestors per data source output this format.

```json
{
  "id": "uuid",
  "title": "VT 37 - Spiritual journey through karma, bhakti, and jnana yogas",
  "series": "VT",
  "number": 37,
  "date": "2026-03-08",
  "source": "granola",
  "notes": "### Core Teaching\n...",
  "transcript": "Full verbatim transcript...",
  "pulled_at": "2026-03-30T14:27:15Z"
}
```

New collection = new ingestor that outputs this schema. Pipeline handles the rest identically.

---

## Collection Config (YAML)

```yaml
# config/vedanta.yaml
name: vedanta
display_name: Vedanta Teachings (Swami Parthasarathy)
data_dir: data/vedanta/raw
storage_dir: storage/vedanta

# Chunking params
chunk_sizes: [2048, 512, 128]     # hierarchical levels: full, section, sentence
sentence_window_size: 3            # sentences before + after in transcript window

# Retrieval params
similarity_top_k: 8                # candidates from vector search
rerank_top_n: 4                    # kept after reranking
min_score_threshold: 0.30          # below this, skip

# Embedding
embedding_model: text-embedding-3-large   # OpenAI via OpenRouter
embedding_dim: 3072

# Reranker
reranker: cross-encoder/ms-marco-MiniLM-L-6-v2

# LLM for summarization + answer
llm_model: anthropic/claude-3-5-haiku    # cheap, fast, good
llm_answer_model: anthropic/claude-sonnet-4-5  # better for final answer

# MCP
mcp_tool_name: ask_vedanta
mcp_description: "Query Shreyans's Vedanta study notes and lecture transcripts"

# Persona (injected into final answer prompt)
persona: |
  You are a trusted Vedanta advisor to Shreyans. You know these teachings 
  deeply and know him well. Speak like a wise friend — warm, direct, no 
  performance. No spiritual bypassing. No platitudes. Weave in the teachings 
  naturally. He is sharp, moves fast, thinks in systems. Apply the teaching 
  to his actual situation. Don't moralize. Illuminate.
```

---

## Ingestion Pipeline

### Step 1: Load Raw Documents

```python
# core/ingestion.py

def load_collection(config: CollectionConfig) -> list[Document]:
    """
    Load all JSON files from data_dir.
    Returns LlamaIndex Documents with rich metadata.
    """
    docs = []
    for path in glob(f"{config.data_dir}/*.json"):
        raw = json.load(open(path))
        
        # Notes document
        if raw.get("notes"):
            docs.append(Document(
                text=raw["notes"],
                metadata={
                    "doc_id": raw["id"],
                    "title": raw["title"],
                    "series": raw.get("series", ""),
                    "number": raw.get("number", 0),
                    "date": raw["date"],
                    "source_type": "notes",
                    "has_transcript": bool(raw.get("transcript", "").strip())
                }
            ))
        
        # Transcript document (separate, linked by doc_id)
        if raw.get("transcript", "").strip():
            docs.append(Document(
                text=raw["transcript"],
                metadata={
                    "doc_id": raw["id"],
                    "title": raw["title"],
                    "series": raw.get("series", ""),
                    "number": raw.get("number", 0),
                    "date": raw["date"],
                    "source_type": "transcript"
                }
            ))
    
    return docs
```

### Step 2: Generate Document Summaries

```python
# core/indexing.py — called once during ingest, cached in docstore.db

def generate_summary(doc: Document, llm) -> str:
    """
    LLM generates a 3-5 sentence theme summary per lecture.
    Cached — not regenerated on re-index unless forced.
    """
    prompt = f"""
    Summarize the core theme and key teachings of this lecture in 3-5 sentences.
    Focus on: what is the central philosophical point, what analogy or framework 
    is used, and what is the practical takeaway.
    
    Title: {doc.metadata['title']}
    Notes excerpt (first 1000 chars): {doc.text[:1000]}
    """
    return llm.complete(prompt).text
```

---

## Indexing: Three Indexes Per Collection

```python
# core/indexing.py

class CollectionIndexer:
    def build(self, config, notes_docs, transcript_docs):
        
        # --- INDEX 1: Document Summary Index ---
        # One summary vector per lecture. Retrieved when query needs 
        # "what lectures are relevant to this topic."
        
        self.summary_index = DocumentSummaryIndex.from_documents(
            notes_docs,
            llm=llm,
            summary_query="Summarize the core theme and key teachings in 3-5 sentences."
        )
        
        # --- INDEX 2: Hierarchical Notes Index ---
        # Three levels: full lecture (2048) → section (512) → sentence (128)
        # AutoMergingRetriever promotes to section when multiple children fire.
        
        parser = HierarchicalNodeParser.from_defaults(
            chunk_sizes=config.chunk_sizes  # [2048, 512, 128]
        )
        nodes = parser.get_nodes_from_documents(notes_docs)
        
        storage_context = StorageContext.from_defaults(
            vector_store=ChromaVectorStore(collection="notes"),
            docstore=SimpleDocumentStore()  # stores parent nodes
        )
        self.hier_index = VectorStoreIndex(
            nodes, storage_context=storage_context
        )
        
        # --- INDEX 3: Sentence Window Transcript Index ---
        # Transcript chunks with ±3 sentence context window stored as metadata.
        # On retrieval, MetadataReplacementPostProcessor swaps chunk for window.
        
        window_parser = SentenceWindowNodeParser.from_defaults(
            window_size=config.sentence_window_size,  # 3
            window_metadata_key="window",
            original_text_metadata_key="original_text"
        )
        transcript_nodes = window_parser.get_nodes_from_documents(transcript_docs)
        
        self.transcript_index = VectorStoreIndex(
            transcript_nodes,
            storage_context=StorageContext.from_defaults(
                vector_store=ChromaVectorStore(collection="transcripts")
            )
        )
```

---

## Retrieval Pipeline

```python
# core/retrieval.py

class CollectionRetriever:
    def retrieve(self, query: str, config) -> RetrievalResult:
        
        # --- STEP 1: Theme retrieval ---
        # Find which lectures are most relevant at the document level.
        
        relevant_docs = self.summary_index.as_retriever(
            similarity_top_k=3
        ).retrieve(query)
        # Returns: list of (doc_id, title, summary, score)
        
        # --- STEP 2: Section retrieval (auto-merging) ---
        # Retrieve from notes hierarchical index.
        # If multiple child chunks from same section fire → auto-promote to section.
        
        base_retriever = self.hier_index.as_retriever(
            similarity_top_k=config.similarity_top_k  # 8 candidates
        )
        section_retriever = AutoMergingRetriever(
            base_retriever,
            storage_context=self.storage_context,
            verbose=False
        )
        section_nodes = section_retriever.retrieve(query)
        
        # --- STEP 3: Transcript window retrieval ---
        # Retrieve verbatim transcript chunks + surrounding sentence window.
        
        transcript_nodes = self.transcript_index.as_retriever(
            similarity_top_k=config.similarity_top_k,
            node_postprocessors=[
                MetadataReplacementPostProcessor(
                    target_metadata_key="window"  # swaps chunk for ±3 sentence window
                )
            ]
        ).retrieve(query)
        
        # --- STEP 4: Fusion + Dedup ---
        # Merge section and transcript nodes, remove duplicates by doc_id proximity.
        
        all_nodes = section_nodes + transcript_nodes
        all_nodes = deduplicate_by_doc(all_nodes)
        
        # --- STEP 5: Rerank ---
        # Cross-encoder scores all candidates against the actual query.
        # Much more accurate than vector cosine similarity alone.
        
        reranker = SentenceTransformerRerank(
            model=config.reranker,
            top_n=config.rerank_top_n  # keep top 4
        )
        final_nodes = reranker.postprocess_nodes(all_nodes, query_str=query)
        
        return RetrievalResult(
            themes=relevant_docs,
            sections=[n for n in final_nodes if n.metadata["source_type"] == "notes"],
            verbatim=[n for n in final_nodes if n.metadata["source_type"] == "transcript"]
        )
```

---

## Answer Composition

```python
# core/composer.py

ANSWER_PROMPT = """
## Lecture Context (themes of most relevant lectures)
{themes}

## Relevant Teaching (from structured notes)
{sections}

## Swami's Actual Words (verbatim transcript)
{verbatim}

---
Question: {query}

{persona}

Important: End every answer with exactly this line:
— 📚 deeplore (grounded in {collection_name} notes + transcripts)
"""

def compose_answer(query: str, result: RetrievalResult, config) -> str:
    
    themes_text = "\n\n".join([
        f"**{doc.metadata['title']}** ({doc.metadata['date']})\n{doc.text}"
        for doc in result.themes
    ])
    
    sections_text = "\n\n---\n\n".join([
        f"From **{n.metadata['title']}**:\n{n.text}"
        for n in result.sections
    ])
    
    verbatim_text = "\n\n---\n\n".join([
        f"From **{n.metadata['title']}** (transcript):\n{n.text}"
        for n in result.verbatim
    ])
    
    prompt = ANSWER_PROMPT.format(
        themes=themes_text,
        sections=sections_text,
        verbatim=verbatim_text,
        query=query,
        persona=config.persona,
        collection_name=config.display_name
    )
    
    return llm.complete(prompt, model=config.llm_answer_model).text
```

---

## MCP Layer

### Base Server (shared)

```python
# mcp/base_server.py

class BaseKnowledgeServer:
    """
    One instance per collection. Thin MCP wrapper around Collection.
    """
    def __init__(self, collection_name: str):
        self.collection = Collection.load(collection_name)
    
    def query(self, question: str) -> str:
        result = self.collection.retrieve(question)
        return self.collection.compose_answer(question, result)
```

### Per-Collection Server (20 lines each)

```python
# mcp/vedanta_server.py

from mcp import MCPServer, tool
from base_server import BaseKnowledgeServer

server = BaseKnowledgeServer("vedanta")
app = MCPServer()

@app.tool("ask_vedanta")
def ask_vedanta(question: str) -> str:
    """Query Shreyans's Vedanta study notes and lecture transcripts."""
    return server.query(question)

if __name__ == "__main__":
    app.run()
```

### mcporter.json entry (per collection)

```json
{
  "vedanta": {
    "command": "python3",
    "args": ["/Users/shreyans-mm/Code/deeplore/mcp/vedanta_server.py"],
    "env": {
      "OPENROUTER_API_KEY": "sk-or-..."
    }
  }
}
```

---

## Adding a New Knowledge Base

1. Create `config/<name>.yaml` — copy vedanta.yaml, update persona + display_name
2. Drop JSON files into `data/<name>/raw/` (matching the universal schema)
3. Run: `python scripts/ingest.py --collection <name>`
4. Copy `mcp/vedanta_server.py` → `mcp/<name>_server.py`, change collection name
5. Add entry to `mcporter.json`
6. Add MCP skill entry in OpenClaw workspace SKILL.md

**Total time to add a new knowledge base: ~30 minutes**

---

## Tech Stack

| Component | Choice | Why |
|---|---|---|
| RAG framework | LlamaIndex | Ships all primitives we need |
| Vector store | ChromaDB | Already in use, local, fast |
| Parent doc store | SQLite via LlamaIndex SimpleDocumentStore | Lightweight, no server |
| Embedding | text-embedding-3-large (OpenRouter) | Better than small, worth the cost |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Local, fast, good quality |
| LLM (summaries) | claude-3-5-haiku (OpenRouter) | Cheap, fast |
| LLM (answers) | claude-sonnet-4-5 (OpenRouter) | Best quality for final answer |
| MCP transport | stdio via mcporter | Already wired into Jarvis |
| Config | YAML per collection | Simple, readable, Cursor-friendly |

---

## Migration Plan (from current vedanta-rag)

1. Scaffold `~/Code/deeplore/` with this structure
2. Copy `~/Code/vedanta-rag/data/raw/` → `~/Code/deeplore/data/vedanta/raw/`
3. Run ingestion: `python scripts/ingest.py --collection vedanta`
4. Update `mcporter.json` to point to new MCP server
5. Verify with a test query
6. Decommission `vedanta-rag/` once stable

---

## Cursor Implementation Notes

- Each file in `core/` is self-contained and independently testable
- Start with `core/ingestion.py` → `core/indexing.py` → `core/retrieval.py` → `core/composer.py` → `core/collection.py`
- `Collection` class is the only public interface — everything else is internal
- `scripts/ingest.py` is the first thing to run end-to-end after each core module
- Keep `mcp/` servers dumb — all logic lives in `core/`
- All config via YAML, no hardcoded values anywhere in core
- LlamaIndex version: `>=0.10.0` (new API, not legacy 0.8.x)
