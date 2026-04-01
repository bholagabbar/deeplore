# Deeplore

**Self-hosted RAG and MCP server for lectures and course material. Index once, query from any MCP client as a native tool.**

Deeplore is built for knowledge that lives in lectures, talks, and dense reference material. It indexes structured notes and verbatim transcripts as separate retrieval layers, fuses results across both, and exposes each collection as an MCP tool for direct integration with any AI client. Answers are more grounded in the source than standard chunk retrieval.

[See how it works.](#how-it-works)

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

## How It Works

Most RAG systems do one thing: split documents into chunks, embed them, and retrieve the top-K closest chunks to the query. This works for factual lookup. It fails for learning material, where the answer lives across an argument that spans a full lecture.

Deeplore runs three retrieval layers and fuses the results:

**1. Theme retrieval.** Before looking at any chunk, a document-level summary index identifies which lectures are most relevant to the query. This prevents retrieving isolated fragments from irrelevant lectures, a core failure mode of naive RAG.

**2. Section retrieval with auto-merging.** Notes are chunked at three levels: full lecture (2048 tokens), section (512 tokens), sentence (128 tokens). When multiple sentence-level chunks from the same section score well, the retriever automatically promotes to the full section. This preserves the argument, not just the fragment. A question about the Embassy scene in Book IX gets the whole scene, not three disconnected sentences.

**3. Verbatim window retrieval.** Transcripts are indexed separately from notes. Each chunk stores a sentence window of plus or minus 3 sentences as metadata. On retrieval, the window replaces the chunk, giving the answer the speaker's actual words with surrounding context.

All retrieved nodes are then reranked by a cross-encoder, which re-scores every candidate against the actual query. Vector cosine similarity is a blunt instrument. Cross-encoder reranking is surgical.

The final answer is composed from all three layers: the lecture's theme, the section's argument, and the speaker's verbatim words, synthesized by an LLM with a persona tuned for the collection.

```
  Query
    │
    ├── 1. Theme retrieval      which lectures are relevant? (document summaries)
    │
    ├── 2. Section retrieval    what does the source say? (hierarchical, auto-merging)
    │        └── if multiple child chunks from the same section fire, promote to full section
    │
    └── 3. Verbatim retrieval   exact words? (sentence window from transcript)
             └── returns matched chunk + surrounding context, not just the fragment

  All results → cross-encoder reranker → composed answer (LLM + collection persona)
```

<details>
<summary><strong>Why each design choice matters</strong></summary>

**Why separate notes and transcripts?**

Notes and transcripts serve different retrieval purposes. Notes are structured: they contain the argument, the key thinkers, the synthesis. Transcripts are raw: they contain the exact phrasing, the analogy the speaker reached for, the moment the argument lands. Indexing them separately means the retriever can find the structured argument from notes and the verbatim confirmation from the transcript, then compose them together. Indexing them jointly degrades both.

**Why a document summary index?**

Without it, a query about "the role of the gods" might retrieve fragments from 12 different lectures with no coherent signal about which ones actually develop that argument. The summary index acts as a coarse filter, scoring each lecture against the query at the topic level before any chunk-level retrieval happens. This alone eliminates most hallucination about lecture content.

**Why hierarchical chunking with auto-merging?**

Small chunks improve recall (they match specific phrases) but destroy coherence (the surrounding argument is gone). Large chunks improve coherence but reduce recall. The hierarchical approach gets both: retrieve at the sentence level for precision, then promote to the section level when the evidence clusters. The AutoMergingRetriever does this automatically based on a threshold of child nodes firing from the same parent.

**Why sentence window instead of raw transcript chunks?**

If you embed and retrieve a single sentence from a transcript, you get the sentence with no context. The sentence window stores the surrounding context as metadata and swaps it in at retrieval time. The embedding is still precise (single sentence). The answer has context (the surrounding window).

**Why cross-encoder reranking?**

Embedding models produce vectors that capture general semantic similarity. A cross-encoder reads the query and the retrieved passage together and produces a relevance score specific to that pair. It is much slower (runs only on the top-K candidates, not the full index) but significantly more accurate for distinguishing "this passage is about Achilles' rage in the context of honor" from "this passage mentions Achilles and anger in a different context."

**Why two LLMs?**

A cheap, fast model handles document summarization at ingest time, a batch operation that runs once. A stronger model handles final answer composition at query time, which requires real reasoning over the retrieved context. The split keeps per-query cost low without touching answer quality.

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
