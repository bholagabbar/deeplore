# Deeplore

**Self-hosted deep retrieval for lecture series and reference knowledge.**

Point it at a YouTube playlist. Get a RAG system that actually knows the material — not just keyword matches, but grounded answers from the real source, with the speaker's actual words.

---

## Quick Start

```bash
git clone https://github.com/bholagabbar/deeplore.git
cd deeplore
python -m venv .venv && source .venv/bin/activate
pip install -e .

cp .env.example .env
# Add to .env:
#   OPENROUTER_API_KEY=...
#   APIFY_API_TOKEN=...   # free at https://console.apify.com (~714 videos free)

# Fetch transcripts + generate notes for a playlist
python scripts/ingest_youtube.py \
  --playlist "https://www.youtube.com/playlist?list=PLKdLUOouUfd5No6YtRq5X6IbrM1q8odKN" \
  --collection iliad \
  --series "Iliad"

# Build the indexes
python scripts/ingest.py --collection iliad

# Query it
python -c "
from core.collection import Collection
import os
c = Collection.load('iliad', api_key=os.environ['OPENROUTER_API_KEY'])
print(c.query('What does Schmid say about Achilles rage and its consequences for the Greeks?'))
"
```

---

## Example

**Collection:** Homer's Iliad — Alexander Schmid Lecture Series

**Question:** *What is the significance of Achilles' withdrawal from battle, and how does it reshape the war?*

**Deeplore answer:**
> Schmid frames Achilles' withdrawal as the structural engine of the entire Iliad. In Lecture 1, he emphasizes that *menis* — the opening word of the epic — is not ordinary anger but a divine, consuming wrath that sets a chain of causation in motion. Achilles withdraws not from cowardice but from wounded honor: Agamemnon's seizure of Briseis is a public humiliation that strips him of the material proof of his valor. Without Achilles, the Greeks are exposed. In Lectures 9–11, Schmid traces how the battlefield reversal — Hector's aristeia, the breaching of the Greek wall, the burning of the ships — is directly Achilles' absence made visible. The war does not pause; it bleeds. This is Schmid's key point: Homer doesn't let us forget that Achilles' choice has a body count. Every Greek death after Book I is, in some sense, Achilles' responsibility. The withdrawal is heroic self-assertion and catastrophic self-indulgence at the same time.

Compare this to a generic LLM answer — which will give you a Wikipedia summary. Deeplore gives you Schmid's specific framing, lecture by lecture.

---

## How It Works

Three retrieval layers, fused and reranked:

```
Query
  ├── Theme retrieval      → which lectures are relevant? (document-level summaries)
  ├── Section retrieval    → what does the teaching say? (hierarchical chunks, auto-merged)
  └── Verbatim retrieval   → what were the exact words? (sentence-window from transcript)

All results → cross-encoder reranker → composed into a single grounded answer
```

Generic RAG retrieves chunks. Deeplore retrieves *context* — the lecture's theme, the section's argument, and the speaker's actual words, all in one answer.

---

## Add Your Own Collection

```bash
# 1. Ingest a playlist (idempotent — re-run to pick up new videos)
python scripts/ingest_youtube.py \
  --playlist "YOUR_PLAYLIST_URL" \
  --collection my_collection \
  --series "My Series"

# 2. Create projects/my_collection.yaml (copy projects/iliad.yaml, update fields)

# 3. Build indexes
python scripts/ingest.py --collection my_collection

# 4. Query
python -c "
from core.collection import Collection
import os
c = Collection.load('my_collection', api_key=os.environ['OPENROUTER_API_KEY'])
print(c.query('your question here'))
"
```

**Cost:** ~$0.007/video via Apify. A 30-lecture series costs under $0.25.

### Updating when a playlist gets new videos

The ingestor is idempotent — it skips videos already fetched. Just re-run both steps:

```bash
python scripts/ingest_youtube.py --playlist URL --collection my_collection --series "My Series"
python scripts/ingest.py --collection my_collection
```

---

## Eval: RAG vs Baseline

Run the LLM-as-judge eval suite to see where deeplore beats a raw LLM:

```bash
python scripts/eval.py --collection iliad --questions eval/iliad_questions.yaml
```

Each question is answered by both deeplore (RAG) and a baseline LLM (no context). An LLM judge scores both on **groundedness**, **specificity**, and **accuracy** (1–5 each) and picks a winner.

---

<details>
<summary><strong>Architecture</strong></summary>

```
deeplore/
├── projects/           # Collection configs (YAML) — iliad.yaml is the example
├── core/
│   ├── ingestion.py    # Load + parse raw JSON into LlamaIndex Documents
│   ├── indexing.py     # Build 3 indexes: summary, hierarchical, sentence-window
│   ├── retrieval.py    # Retrieve from all 3, fuse, rerank
│   ├── composer.py     # Assemble context + call LLM for final answer
│   └── collection.py   # Public interface — ties it all together
├── mcp/
│   └── server.py       # MCP server (all collections, one process)
├── data/               # Raw source documents per collection (gitignored except iliad/)
├── storage/            # Persisted ChromaDB indexes + docstore (gitignored)
└── scripts/
    ├── ingest.py            # Build indexes from raw data
    ├── ingest_youtube.py    # Fetch + parse any YouTube playlist into a collection
    ├── sync_granola.py      # Sync meeting notes from Granola (personal use)
    └── eval.py              # LLM-as-judge evaluation harness
```

**Three indexes per collection:**

| Index | What it stores | Retriever |
|---|---|---|
| Summary | One 3–5 sentence theme summary per document | DocumentSummaryIndex |
| Hierarchical | Notes chunked at 3 levels (2048 / 512 / 128 tokens) | AutoMergingRetriever |
| Sentence window | Transcript chunks + ±3 sentence context window | MetadataReplacementPostProcessor |

**Tech stack:** LlamaIndex · ChromaDB · OpenRouter · HuggingFace TEI (reranker, CPU-only) · MCP

**Collection config** (`projects/iliad.yaml`):
```yaml
name: iliad
display_name: "Homer's Iliad — Alexander Schmid Lecture Series"
data_dir: data/iliad/raw
storage_dir: storage/iliad
chunk_sizes: [2048, 512, 128]
sentence_window_size: 3
similarity_top_k: 8
rerank_top_n: 4
embedding_model: text-embedding-3-large
llm_answer_model: anthropic/claude-sonnet-4-5
mcp_tool_name: ask_iliad
persona: |
  You are an expert on Homer's Iliad and this lecture series.
  Answer directly, grounded in the lectures. Reference specific books,
  characters, and passages. Make the epic come alive.
```

**Docker (with reranker sidecar):**
```bash
docker compose up
```

</details>

---

## Roadmap

- [x] YouTube playlist ingestor (Apify-backed, idempotent)
- [x] LLM-as-judge eval harness
- [x] Docker Compose with TEI reranker (CPU-only)
- [ ] PDF ingestor
- [ ] Web / URL ingestor
- [ ] Podcast ingestor (Whisper transcription)
- [ ] Evaluation leaderboard (track quality over time)
