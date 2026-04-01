# Deeplore

**Self-hosted RAG and MCP server for lectures and course material. Index once, query from any MCP client as a native tool.**

Deeplore is built for knowledge that lives in lectures, talks, and dense reference material. It indexes structured notes and verbatim transcripts as separate retrieval layers, fuses results across both, and exposes each collection as an MCP tool for direct integration with any AI client. Answers are more grounded in the source than standard chunk retrieval.

[See how it's designed.](#design)

```bash
# Once indexed, available as a native tool call
ask_iliad("What is the significance of Achilles' withdrawal from battle?")
```

---

## Quick Start

```bash
git clone https://github.com/bholagabbar/deeplore.git
cd deeplore
python -m venv .venv && source .venv/bin/activate
pip install -e .

cp .env.example .env
# Add to .env:
#   OPENROUTER_API_KEY=sk-or-...
#   APIFY_API_TOKEN=...       # free at https://console.apify.com (~714 videos free)
```

The repo ships with Homer's Iliad (Alexander Schmid lecture series) as the example collection. To run it:

```bash
# Step 1: fetch transcripts + generate notes (32 lectures, ~$0.22 via Apify)
python scripts/ingest_youtube.py \
  --playlist "https://www.youtube.com/playlist?list=PLKdLUOouUfd5No6YtRq5X6IbrM1q8odKN" \
  --collection iliad \
  --series "Iliad"

# Step 2: build the indexes
python scripts/ingest.py --collection iliad

# Step 3: query
python -c "
from core.collection import Collection
import os
c = Collection.load('iliad', api_key=os.environ['OPENROUTER_API_KEY'])
print(c.query('What is the significance of Achilles withdrawal from battle?'))
"
```

To add your own collection, swap in any YouTube playlist URL, pick a collection name, copy `projects/iliad.yaml` and update the persona, then run the same two steps. The ingestor is idempotent: re-run it anytime to pick up new videos added to the playlist.

---

## Example

**Collection:** Homer's Iliad, Alexander Schmid Lecture Series

**Question:** *What is the significance of Achilles' withdrawal from battle, and how does it reshape the war?*

**Deeplore answer:**
> Achilles' withdrawal is the structural engine of the entire poem. *Menis*, the opening word, signals this from line one: not ordinary anger, but a divine, consuming wrath with consequences that cascade outward. The quarrel with Agamemnon is not a personality clash. It is a rupture in the honor economy that holds the Greek coalition together. Agamemnon takes Briseis, the material proof of Achilles' valor, and Achilles responds by removing the one force the Greeks cannot replace. What follows is not a war with a gap in it. It is a war that bleeds at the gap. Hector's aristeia, the breaching of the wall, the burning of the ships: all of it is Achilles' absence made visible. Every Greek death after Book I carries his fingerprints. The withdrawal is simultaneously the most heroic and the most catastrophic act in the poem, and Homer refuses to let either reading cancel the other.
>
> Sources: [Book I (menis, quarrel with Agamemnon), Books VIII-XII (Greek reversal, Hector's aristeia)]

A raw LLM gives you a Wikipedia summary. Deeplore gives you the specific framing from the lectures, grounded in the source.

---

## Design

```
                        ┌─────────────────────────────────────┐
                        │           Ingest Pipeline            │
                        │                                      │
                        │  YouTube / Granola / PDF / ...       │
                        │         ↓              ↓             │
                        │   Structured Notes   Transcript      │
                        │         ↓              ↓             │
                        │  Summary + Hier.   Sentence Window   │
                        │      Index             Index         │
                        └──────────────┬──────────────────────┘
                                       │
                              ┌────────▼────────┐
                              │      Query      │
                              └────────┬────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    ↓                  ↓                  ↓
             Theme retrieval    Section retrieval   Verbatim retrieval
             (which lectures    (auto-merging       (sentence window
              are relevant?)     hierarchical)       from transcript)
                    └──────────────────┬──────────────────┘
                                       │
                              ┌────────▼────────┐
                              │  Cross-encoder  │
                              │    Reranker     │
                              └────────┬────────┘
                                       │
                              ┌────────▼────────┐
                              │  Composed Answer │
                              │  (LLM + persona) │
                              └────────┬────────┘
                                       │
                              ┌────────▼────────┐
                              │   MCP Tool       │
                              │  ask_<collection>│
                              └─────────────────┘
```

<details>
<summary><strong>Why each layer exists</strong></summary>

**Two separate indexes per collection**

Notes and transcripts serve different retrieval purposes. Notes contain the argument, the synthesis, the structured analysis. Transcripts contain the exact phrasing, the analogy the speaker reached for, the moment the point lands. Indexing them jointly degrades both. Indexing them separately means the retriever can pull the structured argument from notes and the verbatim confirmation from the transcript, then compose them together.

**Three retrieval layers**

A query about "Achilles and honor" should not just return three sentence fragments. It should know which lectures develop that theme, retrieve the section where the argument lives, and surface the speaker's actual words. Each layer does one of those jobs:

- Theme retrieval filters to the relevant lectures before any chunk-level search happens
- Section retrieval uses hierarchical chunking with auto-merging: if multiple sentences from the same section score well, the retriever promotes to the full section
- Verbatim retrieval stores a sentence window around each transcript chunk and swaps it in at retrieval time, so you get context, not just the matched sentence

**Cross-encoder reranking**

Vector similarity is a blunt instrument. After retrieval, all candidates are re-scored by a cross-encoder that reads the query and the passage together. This step consistently surfaces the right passage over the merely semantically adjacent one.

**Two LLMs**

A fast, cheap model handles summarization at ingest time. A stronger model handles answer composition at query time. The split keeps per-query cost low without touching answer quality.

</details>

---

## MCP Integration

Every collection is exposed as an MCP tool. Add the server to your MCP client config:

```json
{
  "mcpServers": {
    "deeplore": {
      "command": "python3",
      "args": ["/path/to/deeplore/mcp/deeplore_server.py"],
      "env": { "OPENROUTER_API_KEY": "sk-or-..." }
    }
  }
}
```

Your indexed collections are then available as native tool calls from any AI client that supports MCP.

---

## Eval: RAG vs Baseline

```bash
python scripts/eval.py --collection iliad --questions eval/iliad_questions.yaml
```

Each question is answered by deeplore (RAG) and a baseline LLM with no context. An LLM judge scores both on groundedness, specificity, and accuracy and picks a winner. The output is a summary table showing where the gap is largest.

---

## Roadmap

- [x] YouTube playlist ingestor (Apify-backed, idempotent)
- [x] MCP server
- [x] LLM-as-judge eval harness
- [x] Docker Compose with TEI reranker (CPU-only)
- [ ] PDF ingestor
- [ ] Web / URL ingestor
- [ ] Podcast ingestor (Whisper transcription)
- [ ] Evaluation leaderboard
