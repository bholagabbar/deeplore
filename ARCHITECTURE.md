# Deeplore Architecture

## Overview

Deeplore is a self-hosted RAG pipeline that ingests structured notes and verbatim transcripts, indexes them with multi-granularity chunking and cross-encoder reranking, and exposes each collection as a native MCP tool over Streamable HTTP.

---

## Current Architecture (v1)

### Ingest Pipeline

```
JSON files (notes + transcript fields)
  │
  ├── notes → HierarchicalNodeParser(chunk_sizes=[2048, 512, 128])
  │             → VectorStoreIndex → ChromaDB ("notes" collection)
  │             → SimpleDocumentStore → notes_docstore/
  │             → LLM summary per doc → SQLite docstore.db
  │
  └── transcript → SentenceWindowNodeParser(window_size=3)
                    → VectorStoreIndex → ChromaDB ("transcripts" collection)
```

### Query Pipeline

```
Query
  → CollectionRetriever.retrieve()
      ├── Theme retrieval:    hier_index.as_retriever(k=3) → doc summaries
      ├── Section retrieval:  AutoMergingRetriever → best-fit chunk size
      ├── Verbatim retrieval: SentenceWindow + MetadataReplacementPostProcessor
      ├── Fusion + dedup
      └── Cross-encoder rerank (TEI sidecar) → top rerank_top_n
  → CollectionComposer.compose_answer()
      → llm_answer_model + persona → final answer
```

### Storage Layout

```
storage/{collection}/
├── chroma/            # ChromaDB: notes + transcripts vector embeddings
├── notes_docstore/    # LlamaIndex SimpleDocumentStore (JSON files)
└── docstore.db        # SQLite: LLM-generated document summaries
```

### Strengths
- Hierarchical chunking gives precision at multiple granularities
- Auto-merging retriever selects the right chunk size per query
- Sentence window expansion preserves verbatim context around retrieved passages
- Cross-encoder reranker (ms-marco-MiniLM-L-6-v2) scores candidates precisely
- Persona-driven composition with separate answer model (Sonnet)

### Weaknesses
- No cross-document knowledge: each query sees isolated chunks
- Same concept under different names (e.g. Buddhi / Intellect / Viveka) treated as separate
- No entity-level understanding or relationship traversal
- Summary store (top-3 docs) is not semantically ranked against query

---

## Planned Architecture (v2) — Knowledge Graph Layer

### Design Principle

**Augment, don't replace.** The existing hierarchical + rerank pipeline is optimal for verbatim precision on lecture/transcript content. A knowledge graph layer acts as a semantic routing layer above it — identifying relevant documents and surfacing cross-document relationships before the vector path runs.

### Added Component: GraphIndexer (LightRAG)

LightRAG is used exclusively for:
1. **Graph extraction at ingest time** — entity + relationship extraction from notes
2. **Semantic routing at query time** — `only_need_context=True`, no answer generation

LightRAG is NOT used for answer generation. Its role ends at context assembly.

### v2 Ingest Pipeline

```
JSON files
  │
  ├── notes → [existing] HierarchicalNodeParser → ChromaDB + docstore
  │
  ├── transcript → [existing] SentenceWindowNodeParser → ChromaDB
  │
  └── notes → [NEW] GraphIndexer (LightRAG)
                  → entity extraction (LLM, per chunk, haiku)
                  → relationship extraction
                  → entity merge + summarization
                  → storage/lightrag/ (graphml + vdb_entities + vdb_relations)
```

Graph extraction runs on **notes only** (not raw transcripts — too noisy for quality entity extraction).

### v2 Query Pipeline

```
Query
  │
  ├── [NEW, PARALLEL] GraphRetriever
  │     → LLM keyword extraction
  │     → vector search: entity embeddings + relation embeddings
  │     → 1-hop graph expansion
  │     → resolve focus_doc_ids (lectures relevant to this query)
  │     → graph_context string (entity + relation descriptions)
  │
  └── [EXISTING, filtered] CollectionRetriever
        → auto-merge + sentence window retrieval
          (filtered to focus_doc_ids if graph returned any)
        → cross-encoder rerank
        → sections + verbatim

  → CollectionComposer.compose_answer() (extended)
        → graph_context + sections + verbatim
        → llm_answer_model + persona → final answer
```

Both paths run in parallel via `asyncio.gather()`. If the graph path fails, the existing path runs unfiltered — graceful degradation.

### v2 Storage Layout

```
storage/{collection}/
├── chroma/            # [existing] vector embeddings
├── notes_docstore/    # [existing] document store
├── docstore.db        # [existing] summaries
└── lightrag/          # [NEW] LightRAG graph storage
    ├── graph_chunk_entity_relation.graphml
    ├── vdb_entities.json
    ├── vdb_relations.json
    ├── kv_store_text_chunks.json
    ├── kv_store_llm_response_cache.json
    └── kv_store_doc_status.json
```

### Answer Composition (v2)

```
## Knowledge Graph Context
{graph_context}         ← entity relationships, cross-document synthesis

## Relevant Sections
{sections}              ← hierarchical notes chunks (precision)

## Verbatim Transcript
{verbatim}              ← sentence-window transcript passages

Question: {query}
```

The LLM uses graph context for synthesis and relationship reasoning, notes/transcript for authoritative grounding.

---

## What Improves in v2

| Query Type | v1 | v2 |
|---|---|---|
| "How does X relate to Y?" | Retrieves X and Y separately, no relationship context | Graph surfaces the relationship directly |
| "What concept does Z map to?" | Fails on alias mismatch | Entity description embeddings handle synonym/alias mapping |
| "What's the progression across the series?" | Single-query chunk recall | Global graph mode surfaces thematic arcs |
| "Find everything about concept X" | Keyword + vector only | Graph-resolved doc IDs focus vector search on relevant lectures |
| Verbatim recall, exact phrasing | Sentence window + reranker | Unchanged — still handled by existing pipeline |

---

## Configuration

Per-collection YAML (`projects/{name}.yaml`) gains two new optional fields:

```yaml
graph_enabled: false          # default off; set true after graph is built
graph_query_mode: hybrid      # local | global | hybrid | mix
```

When `graph_enabled: false` (default), behavior is identical to v1.

---

## Infrastructure

No changes to Docker Compose, MCP server, or mcporter config.
The reranker sidecar (TEI) is unchanged.
`requirements.txt` gains `lightrag-hku`.

---

## Implementation Phases

### Phase 1: Graph Extraction
- Add `GraphIndexer` class to `core/indexing.py`
- Add `build_graph` flag to `scripts/ingest.py`
- Build graph on notes documents only
- Verify quality by inspecting extracted entities

### Phase 2: Graph-Informed Routing
- Add `GraphRetriever` to `core/retrieval.py`
- Extend `RetrievalResult` with `graph_context` and `focus_doc_ids`
- Filter vector retrieval to `focus_doc_ids` when graph returns results
- A/B test: does focused retrieval improve precision?

### Phase 3: Full Hybrid Context
- Update `CollectionComposer` to include `graph_context` section
- Tune prompt weighting: graph for synthesis, notes/transcript for grounding
- Run eval suite to confirm quality improvement

---

## Files Changed in v2

| File | Change |
|---|---|
| `core/indexing.py` | Add `GraphIndexer` class |
| `core/ingestion.py` | Add `build_graph` flag to ingest flow |
| `core/retrieval.py` | Add `GraphRetriever`; extend `RetrievalResult` |
| `core/composer.py` | Add `graph_context` to answer prompt |
| `core/collection.py` | Wire `GraphIndexer` + `GraphRetriever` in `Collection.load()` |
| `projects/*.yaml` | Add `graph_enabled` + `graph_query_mode` fields |
| `requirements.txt` | Add `lightrag-hku` |
| `ARCHITECTURE.md` | This document |

MCP server, Docker Compose, and Dockerfile are unchanged.
