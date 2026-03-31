# Deeplore

**Deep retrieval for learning. Built for lectures, teachings, and reference knowledge.**

Deeplore is a self-hosted RAG system designed specifically for learning material — lecture notes, transcripts, books, and teachings. It retrieves answers that are genuinely grounded: contextually aware, multi-layered, and faithful to the source material.

Unlike general-purpose RAG systems, Deeplore is built around the insight that great answers need more than keyword retrieval. They need the document theme, the surrounding context, and the speaker's actual words — fused together.

---

## How It Works

Each query runs through a three-layer retrieval pipeline:

```
Query
  │
  ├── 1. Theme retrieval       → Which lectures are relevant? (document-level summaries)
  │
  ├── 2. Section retrieval     → What does the teaching say? (auto-merging hierarchical chunks)
  │        └── AutoMerger: if multiple child chunks from the same section fire → return the whole section
  │
  └── 3. Verbatim retrieval    → What were the exact words? (sentence window from transcripts)
           └── ±3 sentence window: returns chunk + surrounding context, not just the matched fragment

All results → Reranked by cross-encoder → Composed into a single grounded answer
```

---

## Collections

Deeplore supports multiple independent knowledge collections via a single unified interface. Each collection is a folder of source documents + a YAML config file.

### Current Collections

| Collection | Source | Documents |
|---|---|---|
| `vedanta` | Vedanta World lectures (Swami Parthasarathy) — VT, HOA, FHI, GBR, SEP | 118 lectures |

### Adding a Collection

1. Create `config/<name>.yaml` (copy `config/vedanta.yaml` as template)
2. Drop JSON files into `data/<name>/raw/`
3. Run ingestion: `python scripts/ingest.py --collection <name>`

**30 minutes to add a new knowledge base.**

---

## Data Format

Every collection uses the same JSON schema:

```json
{
  "id": "uuid",
  "title": "Lecture title",
  "series": "VT",
  "number": 37,
  "date": "2026-03-08",
  "source": "granola",
  "notes": "Structured notes from the lecture...",
  "transcript": "Verbatim transcript of the speaker..."
}
```

Notes and transcripts are indexed separately and retrieved independently — then composed together for the final answer.

---

## MCP Interface

Deeplore exposes a single MCP server with two tools:

```python
ask(collection: str, question: str) -> str
# Query any collection. Returns a grounded, persona-aware answer.

list_collections() -> list[str]
# List available collections.
```

Usage via mcporter:
```bash
mcporter call 'deeplore.ask(collection: "vedanta", question: "What is the relationship between vasanas and the three yogas?")'
```

---

## Architecture

```
deeplore/
├── config/             # Per-collection YAML configs
├── core/
│   ├── ingestion.py    # Load + parse raw JSON into LlamaIndex Documents
│   ├── indexing.py     # Build 3 indexes: summary, hierarchical, sentence-window
│   ├── retrieval.py    # Retrieve from all 3, fuse, rerank
│   ├── composer.py     # Assemble context + call LLM for final answer
│   └── collection.py  # Public interface — ties it all together
├── mcp/
│   └── server.py       # Unified MCP server (all collections, one process)
├── data/               # Raw source documents per collection
├── storage/            # Persisted ChromaDB indexes + docstore per collection
└── scripts/
    ├── ingest.py        # Build indexes from raw data
    └── reindex.py       # Rebuild indexes (force refresh)
```

**Tech stack:** LlamaIndex · ChromaDB · OpenRouter · HuggingFace TEI (reranker) · MCP (stdio)

---

## Installation

### Bare metal (no reranker)
```bash
git clone <repo>
cd deeplore
python -m venv venv && source venv/bin/activate
pip install -e .
cp .env.example .env  # add your OPENROUTER_API_KEY
python scripts/ingest.py --collection vedanta
```

### With Docker (reranker enabled)
```bash
cp .env.example .env  # add your OPENROUTER_API_KEY
docker compose up
```
Reranker sidecar (HuggingFace TEI, CPU-only) loads once and stays warm. No GPU required.

---

## Query Examples

```python
from core.collection import Collection

c = Collection.load("vedanta", api_key=os.environ["OPENROUTER_API_KEY"])
print(c.query("What is the relationship between vasanas and the three yogas?"))
```

---

## Collection Config Reference

```yaml
name: vedanta
display_name: Vedanta Teachings (Swami Parthasarathy)
data_dir: data/vedanta/raw
storage_dir: storage/vedanta

chunk_sizes: [2048, 512, 128]   # Hierarchical levels: full doc, section, sentence
sentence_window_size: 3          # ±N sentences of context around transcript chunks

similarity_top_k: 8              # Vector search candidates
rerank_top_n: 4                  # Kept after cross-encoder reranking

embedding_model: text-embedding-3-large
llm_answer_model: anthropic/claude-sonnet-4-5

mcp_tool_name: ask_vedanta
persona: |
  You are a trusted Vedanta advisor...
```

---

## Roadmap

- [x] Unified MCP server (single process, all collections)
- [x] Docker Compose with TEI reranker sidecar (CPU-only)
- [ ] Rename repo to `deeplore`
- [ ] Web ingestor (fetch + clean URLs into collection)
- [ ] YouTube/podcast ingestor (Whisper transcription → standard schema)
- [ ] PDF ingestor
- [ ] Svoboda collection (Dr. Robert Svoboda lectures)
- [ ] Evaluation harness (automated retrieval quality scoring)
