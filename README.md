# Deeplore

**Deep retrieval for learning. Built for lectures, teachings, and reference knowledge.**

Deeplore is a self-hosted RAG system designed for learning material — lecture series, transcripts, books, and teachings. It retrieves answers that are genuinely grounded: contextually aware, multi-layered, and faithful to the source.

Unlike general-purpose RAG, Deeplore is built around the insight that great answers need more than keyword retrieval. They need the document theme, the surrounding context, and the speaker's actual words — fused together.

---

## Example: Justice — Michael Sandel (Harvard)

The flagship collection is **Michael Sandel's Justice course** from Harvard — 12 lectures available on YouTube, covering political philosophy from Bentham and Mill through Kant, Rawls, and Aristotle.

```bash
# Query the Justice collection
mcporter call 'deeplore.ask(collection: "justice", question: "What is the trolley problem and what does it reveal about moral philosophy?")'

# → Sandel opens the Justice course with the trolley problem to expose an immediate split
#   between two moral frameworks. In the basic scenario, most people would divert the trolley
#   to kill one worker rather than five — a classically utilitarian judgment: maximize welfare.
#   But when the same arithmetic is reframed as pushing a large man off a bridge to stop the
#   trolley, most people refuse, even though the math is identical. Sandel uses this asymmetry
#   to show that consequences alone don't settle moral questions — something about the act
#   itself, not just the outcome, seems to matter...
#   — 📚 deeplore (grounded in justice notes + transcripts)
```

More example queries:

```bash
# Conceptual
ask_justice "What is Kant's categorical imperative and how does it differ from consequentialism?"
ask_justice "How does Rawls use the veil of ignorance to derive principles of justice?"
ask_justice "What is the libertarian argument against taxation and how does Sandel respond?"

# Specific lecture content
ask_justice "What was the Ford Pinto case and what did it reveal about utilitarian reasoning?"
ask_justice "Why does Kant say you must not lie even to a murderer at the door?"
ask_justice "What is the communitarian critique of Rawls's unencumbered self?"
```

---

## Collections

| Collection | Source | Docs | Description |
|---|---|---|---|
| **justice** | YouTube (12 lectures) | 12 | Justice — Michael Sandel, Harvard (flagship demo) |
| vedanta | Granola (meeting notes) | 126+ | Vedanta teachings — Swami Parthasarathy |
| iliad | YouTube (33 lectures) | 33 | Homer's Iliad — Alexander Schmid Lecture Series |

Each collection is independent: its own data, indexes, and persona. Add as many as you like.

### Adding a Collection from YouTube

```bash
# 1. Fetch all transcripts + generate notes (idempotent — skips existing videos)
APIFY_API_TOKEN="your_token" python3 scripts/ingest_youtube.py \
  --playlist "https://www.youtube.com/playlist?list=PLAYLIST_ID" \
  --collection my_collection \
  --series "My Series Name"
# Creates data/my_collection/raw/<video_id>.json for each video.
# Cost: ~$0.007/video via Apify. A 30-lecture series costs under $0.25.

# 2. Create a config file
cp config/iliad.yaml config/my_collection.yaml
# Edit: name, display_name, data_dir, storage_dir, persona

# 3. Build the indexes
python3 scripts/ingest.py --collection my_collection
```

**~30 minutes to add a new knowledge base.**

---

## How It Works

Each query runs a three-layer retrieval pipeline:

```
Query
  │
  ├── 1. Theme retrieval    → Which documents are relevant? (document-level summaries)
  │
  ├── 2. Section retrieval  → What does the source say? (auto-merging hierarchical chunks)
  │        └── AutoMerger: if multiple child chunks from the same section fire → return full section
  │
  └── 3. Verbatim retrieval → What were the exact words? (sentence window from transcripts)
           └── ±3 sentence window: returns chunk + surrounding context, not just the match

All results → Reranked by cross-encoder → Composed into a single grounded answer
```

---

## Data Format

Every collection uses the same JSON schema:

```json
{
  "id": "video_id_or_uuid",
  "title": "Homer's Iliad Bk IX Pt I",
  "series": "Iliad",
  "number": 14,
  "date": "2021-03-15",
  "source": "youtube",
  "notes": "## Summary\nBook IX opens with the Greek army in crisis...",
  "transcript": "Welcome back everyone. Today we're diving into Book IX..."
}
```

Notes and transcripts are indexed separately and retrieved independently — then composed together for the final answer.

---

## MCP Interface

Deeplore exposes a unified MCP server with two tools:

```python
ask(collection: str, question: str) -> str
# Query any collection. Returns a grounded, persona-aware answer.

list_collections() -> list[str]
# List available collections.
```

Usage:
```bash
mcporter call 'deeplore.ask(collection: "iliad", question: "What is kleos?")'
mcporter call 'deeplore.list_collections()'
```

---

## Evaluation

Run the LLM-as-judge eval harness to benchmark RAG vs. baseline:

```bash
python3 scripts/eval.py \
  --collection justice \
  --questions eval/justice_questions.yaml \
  --output eval/results_justice.json
```

Each question is answered by both the RAG pipeline and a baseline LLM (no context). A judge model scores both on **groundedness**, **specificity**, and **accuracy** (1–5 each). Results show where grounded retrieval wins over generic LLM answers.

---

## Architecture

```
deeplore/
├── config/                  # Per-collection YAML configs
│   ├── justice.yaml         #   Justice — Sandel Harvard lectures (flagship)
│   ├── iliad.yaml           #   Homer's Iliad — Schmid lectures
│   └── vedanta.yaml         #   Vedanta teachings
├── core/
│   ├── ingestion.py         # Load + parse raw JSON into LlamaIndex Documents
│   ├── indexing.py          # Build 3 indexes: summary, hierarchical, sentence-window
│   ├── retrieval.py         # Retrieve from all 3, fuse, rerank
│   ├── composer.py          # Assemble context + call LLM for final answer
│   └── collection.py        # Public interface — ties it all together
├── mcp/
│   └── deeplore_server.py   # Unified MCP server (all collections, one process)
├── data/                    # Raw source documents per collection
│   ├── justice/raw/         #   <video_id>.json × 12
│   ├── iliad/raw/           #   <video_id>.json × 33
│   └── vedanta/raw/         #   <meeting_id>.json × 126+
├── storage/                 # Persisted ChromaDB indexes + docstore per collection
├── eval/
│   ├── justice_questions.yaml  # Eval questions for the Justice collection
│   └── iliad_questions.yaml    # Eval questions for the Iliad collection
└── scripts/
    ├── ingest.py            # Build vector indexes from raw data
    ├── ingest_youtube.py    # Fetch + ingest a full YouTube playlist
    ├── eval.py              # LLM-as-judge evaluation harness
    └── sync_granola.py      # Sync notes + transcripts from a Granola folder
```

**Tech stack:** LlamaIndex · ChromaDB · OpenRouter · HuggingFace TEI (reranker) · MCP

---

## Installation

### Bare metal (no reranker)
```bash
git clone <repo>
cd deeplore
python -m venv .venv && source .venv/bin/activate
pip install -e .
cp .env.example .env   # add OPENROUTER_API_KEY
python scripts/ingest.py --collection iliad
```

### With Docker (reranker enabled)
```bash
cp .env.example .env   # add OPENROUTER_API_KEY
docker compose up
```
The reranker sidecar (HuggingFace TEI, CPU-only) loads once and stays warm. No GPU required.

---

## Collection Config Reference

```yaml
name: iliad
display_name: "Homer's Iliad — Alexander Schmid Lecture Series"
data_dir: data/iliad/raw
storage_dir: storage/iliad

chunk_sizes: [2048, 512, 128]   # Hierarchical: full doc, section, sentence
sentence_window_size: 3          # ±N sentences of context around transcript chunks
similarity_top_k: 8              # Vector search candidates
rerank_top_n: 4                  # Kept after cross-encoder reranking

embedding_model: text-embedding-3-large
llm_answer_model: anthropic/claude-sonnet-4-5

mcp_tool_name: ask_iliad
persona: |
  You are an expert on Homer's Iliad and this lecture series by Alexander Schmid.
  Answer questions directly and clearly, grounded in the lecture material...
```

---

## Update a Collection When New Videos Drop

The ingestor is idempotent — it skips videos already in `raw/`. Updating is just:

```bash
python3 scripts/ingest_youtube.py --playlist <URL> --collection iliad --series "Iliad"
python3 scripts/ingest.py --collection iliad
```

Schedule this with cron to keep a collection current as a playlist grows.

---

## Roadmap

- [x] Unified MCP server (single process, all collections)
- [x] Docker Compose with TEI reranker sidecar (CPU-only)
- [x] Granola ingestor (sync meeting notes + transcripts by folder)
- [x] YouTube playlist ingestor (Apify transcripts + LLM notes)
- [x] Evaluation harness (LLM-as-judge: groundedness, specificity, accuracy)
- [ ] Web ingestor (fetch + clean URLs into collection)
- [ ] PDF ingestor
- [ ] Auto-scheduled collection sync
