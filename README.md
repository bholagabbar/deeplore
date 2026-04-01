# Deeplore

**Multi-index RAG for lectures and talks. Indexes structured notes and verbatim transcripts separately, fuses retrieval across both, and serves collections as MCP tools.**

Most RAG systems treat a document as a flat bag of chunks. Deeplore treats a lecture as two distinct knowledge layers: the structured analysis (notes) and the raw spoken source (transcript). It builds separate indexes for each, runs independent retrievers against both, and fuses the results before composing an answer. The output is grounded in the argument *and* the speaker's actual words, not just whichever chunk happened to score highest.

Every collection is exposed as an MCP tool, so once indexed, your knowledge base is queryable from any MCP-compatible AI client as a native tool call. [See how it works.](#how-it-works)

```bash
# Once indexed, available as a tool in any MCP-compatible client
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

To add your own collection, swap in any YouTube playlist URL, pick a collection name, copy `projects/iliad.yaml` and edit the persona, then run the same two steps.

To update a collection when new videos are added to a playlist, re-run both steps. The ingestor is idempotent: it skips videos already fetched. Rebuilding indexes merges in the new documents.

---

## Example

**Collection:** Homer's Iliad, Alexander Schmid Lecture Series

**Question:** *What is the significance of Achilles' withdrawal from battle, and how does it reshape the war?*

**Deeplore answer:**
> Schmid frames Achilles' withdrawal as the structural engine of the entire Iliad. In Lecture 1, he emphasizes that *menis*, the opening word of the epic, is not ordinary anger but a divine, consuming wrath that sets a chain of causation in motion. Achilles withdraws not from cowardice but from wounded honor: Agamemnon's seizure of Briseis is a public humiliation that strips him of the material proof of his valor. Without Achilles, the Greeks are exposed. In Lectures 9 through 11, Schmid traces how the battlefield reversal (Hector's aristeia, the breaching of the Greek wall, the burning of the ships) is directly Achilles' absence made visible. The war does not pause; it bleeds. This is Schmid's central point: Homer doesn't let us forget that Achilles' choice has a body count. Every Greek death after Book I is, in some sense, Achilles' responsibility. The withdrawal is heroic self-assertion and catastrophic self-indulgence at the same time.
>
> *Sources: [Lecture 1 (menis, Book I), Lectures 9-11 (Greek reversal, Books VIII-XII)]*

A generic LLM gives you Wikipedia-level summary. Deeplore gives you Schmid's specific framing, lecture by lecture, with the verbatim source behind it.

---

## How It Works

Most RAG systems do one thing: split your documents into chunks, embed them, and retrieve the top-K closest chunks to the query. This works for factual lookup. It fails for learning material, where the answer to a question lives across an argument that spans a full lecture.

Deeplore runs three retrieval layers and fuses the results:

**1. Theme retrieval.** Before looking at any chunk, a document-level summary index identifies which lectures are most relevant to the query. This prevents the system from retrieving isolated fragments from irrelevant lectures, a core failure mode of naive RAG.

**2. Section retrieval with auto-merging.** Notes are chunked at three levels: full lecture (2048 tokens), section (512 tokens), sentence (128 tokens). When multiple sentence-level chunks from the same section score well, the retriever automatically promotes to the full section. This preserves the argument, not just the fragment. A question about the Embassy scene in Book IX gets the whole scene, not three disconnected sentences.

**3. Verbatim window retrieval.** Transcripts are indexed separately from notes. Each chunk stores a sentence window of plus or minus 3 sentences as metadata. On retrieval, the window replaces the chunk, giving the answer the speaker's actual words with surrounding context. This is what allows the final answer to quote the source directly.

All retrieved nodes are then reranked by a cross-encoder model, which re-scores every candidate against the actual query. Vector cosine similarity is a blunt instrument. Cross-encoder reranking is surgical.

The final answer is composed from all three layers at once: the lecture's theme, the section's argument, and the speaker's verbatim words, synthesized by a strong LLM with a persona tuned for the collection.

<details>
<summary><strong>Deep dive: why each design choice matters</strong></summary>

**Why separate notes and transcripts?**

Notes and transcripts serve different retrieval purposes. Notes are structured: they contain the argument, the key thinkers, the synthesis. Transcripts are raw: they contain the exact phrasing, the analogy the speaker reached for, the moment the argument lands. Indexing them separately means the retriever can find the structured argument from notes and the verbatim confirmation from the transcript, then compose them together. Indexing them jointly degrades both.

**Why a document summary index?**

Without it, a query about "the role of the gods" might retrieve fragments from 12 different lectures with no coherent signal about which ones actually develop that argument. The summary index acts as a coarse filter: it scores each lecture against the query at the topic level before any chunk-level retrieval happens. This alone eliminates most hallucination about lecture content.

**Why hierarchical chunking with auto-merging?**

Small chunks improve recall (they match specific phrases) but destroy coherence (the surrounding argument is gone). Large chunks improve coherence but reduce recall. The hierarchical approach gets both: retrieve at the sentence level for precision, then promote to the section level when the evidence clusters. The AutoMergingRetriever in LlamaIndex does this automatically based on a threshold of child nodes firing from the same parent.

**Why sentence window instead of raw transcript chunks?**

If you embed and retrieve a single sentence from a transcript, you get the sentence with no context. The sentence "The rage is what matters" means nothing without knowing what the speaker said before and after it. The sentence window stores the surrounding context as metadata and swaps it in at retrieval time. The embedding is still precise (single sentence). The answer has context (the surrounding window).

**Why cross-encoder reranking?**

Embedding models produce vector representations that capture semantic similarity in general. They are trained to be fast and general-purpose. A cross-encoder reads the query and the retrieved passage together and produces a relevance score specific to that pair. It is much slower (can only run on the top-K candidates, not the full index) but significantly more accurate for distinguishing "this passage is about Achilles' rage in the context of honor" from "this passage mentions Achilles and anger but in a different context."

**Why two separate LLMs?**

A cheap, fast model (claude-3-5-haiku) handles document summarization at ingest time, a batch operation that runs once. A stronger model (claude-sonnet-4-5) handles the final answer composition, which runs on every query and requires real reasoning over the retrieved context. Splitting the two keeps cost low without sacrificing answer quality.

</details>

---

## Eval: RAG vs Baseline

Run the LLM-as-judge eval suite to measure where deeplore beats a raw LLM:

```bash
python scripts/eval.py --collection iliad --questions eval/iliad_questions.yaml
```

Each question is answered by deeplore (RAG) and a baseline LLM (no context). An LLM judge scores both on groundedness, specificity, and accuracy (1 to 5) and picks a winner. The output is a summary table showing where the gap is largest.

---

## MCP Integration

Deeplore exposes every collection as an MCP tool, which means it plugs directly into Claude Desktop, ChatGPT, Cursor, or any other MCP-compatible client.

Once indexed, your collection is available as a tool:

```
ask_iliad(question: str) -> str
```

Add it to your MCP client config:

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

After that, Claude or ChatGPT can call your knowledge base as a native tool, the same way they call web search or code execution. Your lecture series becomes a first-class source of truth in your AI workflow.

---

## Roadmap

- [x] YouTube playlist ingestor (Apify-backed, idempotent)
- [x] MCP server (plug into Claude Desktop, ChatGPT, Cursor)
- [x] LLM-as-judge eval harness
- [x] Docker Compose with TEI reranker (CPU-only)
- [ ] PDF ingestor
- [ ] Web / URL ingestor
- [ ] Podcast ingestor (Whisper transcription)
- [ ] Evaluation leaderboard (track quality over time)
