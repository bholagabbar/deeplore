# Eval Suite — Design Proposal

> Status: planned, not yet implemented.

## Goal

Validate that the RAG pipeline is adding real value over a bare LLM, and use those results to tune retrieval parameters.

## Three-Layer Validation

Each test question runs through three checks:

### 1. Keyword Grounding
Does the RAG answer contain lecture-specific details a bare LLM cannot reliably produce?

These are "grounding markers" — specific examples, proper nouns, or references that only appear in the source material. If the RAG answer contains them, the system is using the index.

### 2. Specificity Delta
Do those markers appear in the RAG answer but NOT in the baseline answer?

This proves the system is surfacing unique knowledge, not just echoing what the LLM already knows from training data.

### 3. LLM-as-Judge
Score both answers on:
- **Groundedness (1-5)** — cites specific source material, not generic knowledge
- **Specificity (1-5)** — names examples, people, source references
- **Accuracy (1-5)** — no hallucination, internally consistent

Judge sees both answers blind (no label) and picks a winner with reasoning.

---

## File Structure

```
eval/
  PROPOSAL.md               # this file
  questions/
    vedanta.yaml             # vedanta test cases
    iliad.yaml               # iliad test cases
  conftest.py               # pytest fixtures: load collection, baseline LLM, judge
  test_rag.py               # parametrized pytest tests
  judge.py                  # LLM-as-judge scorer
  report.py                 # aggregate results + parameter comparison
  results/                  # gitignored — stores JSON run outputs
```

---

## Question Schema

```yaml
- id: detachment_001
  question: "What examples does Swamiji use to explain detachment?"
  collection: vedanta
  grounding_markers:
    - "Persian King"
    - "electric shock"
    - "flower petals"
    - "Dakshineswar"
  baseline_shouldnt_know:
    - "HOA 12"
    - "Dakshineswar"
  min_judge_score: 4        # out of 5 to pass
```

---

## Test Flow

```
question
  │
  ├── RAG answer      (deeplore ask)
  ├── Baseline answer (same LLM, no context)
  │
  ├── [Layer 1] grounding_markers in RAG answer?       pass/fail
  ├── [Layer 2] baseline_shouldnt_know absent in baseline? pass/fail
  └── [Layer 3] LLM judge score >= min_judge_score?    pass/fail
```

---

## Parameter Tuning

Run the full suite across different retrieval configs and compare aggregate judge scores:

```bash
pytest eval/ --co-config similarity_top_k=8,rerank_top_n=4
pytest eval/ --co-config similarity_top_k=16,rerank_top_n=5
pytest eval/ --co-config similarity_top_k=20,rerank_top_n=8
```

`report.py` outputs a comparison table. Best config = highest aggregate score across all questions.

The eval suite becomes the optimization function. Run it after any config change to validate improvement.

---

## CI Integration

Once stable, the suite can run on every significant change:
- New ingested lectures
- Config tuning
- Prompt/persona changes
- Model upgrades

`pytest eval/ -v --tb=short` is the single command to validate the system end to end.
