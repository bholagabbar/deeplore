#!/usr/bin/env python3
"""
LLM-as-judge evaluation harness for deeplore collections.

Compares RAG-grounded answers against baseline (no-context) LLM answers,
scoring each on groundedness, specificity, and accuracy.

Usage:
    python scripts/eval.py --collection iliad --questions eval/iliad_questions.yaml
    python scripts/eval.py --collection iliad --questions eval/iliad_questions.yaml --limit 5
    python scripts/eval.py --collection iliad --questions eval/iliad_questions.yaml --output eval/results_iliad.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load .env if present
_env_path = PROJECT_ROOT / ".env"
if _env_path.exists():
    for _line in _env_path.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _, _v = _line.partition("=")
            _v = _v.split("#")[0].strip()
            if _k and _v and _k not in os.environ:
                os.environ[_k] = _v

try:
    from openai import OpenAI
except ImportError:
    print("Error: openai package required. Run: pip install openai", file=sys.stderr)
    sys.exit(1)

JUDGE_PROMPT = """You are evaluating two answers to a question about {collection} lectures.

Question: {question}

Answer A (RAG — grounded in lecture transcripts):
{rag_answer}

Answer B (Baseline — LLM without lecture context):
{baseline_answer}

Score each answer on these three dimensions (1–5 scale):
- groundedness: Is the answer grounded in specific lecture content, examples, or analysis? (5 = very specific, cites lectures/thinkers; 1 = vague/generic)
- specificity: Does the answer give concrete details (names, examples, arguments, concepts)? (5 = highly specific; 1 = generic platitudes)
- accuracy: Is the answer factually accurate and faithful to the source material? (5 = accurate; 1 = contains errors)

Return ONLY valid JSON in this exact format:
{{
  "A": {{"groundedness": <1-5>, "specificity": <1-5>, "accuracy": <1-5>}},
  "B": {{"groundedness": <1-5>, "specificity": <1-5>, "accuracy": <1-5>}},
  "winner": "<A|B|tie>",
  "reasoning": "<1-2 sentences explaining the key difference>"
}}"""

BASELINE_PROMPT = """You are a knowledgeable assistant. Answer the following question clearly and specifically based on your general knowledge only — do not pretend to have access to specific lecture transcripts.

Question: {question}

Answer:"""


def get_openrouter_client() -> OpenAI:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        print("Error: OPENROUTER_API_KEY not set.", file=sys.stderr)
        sys.exit(1)
    return OpenAI(
        api_key=key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "https://github.com/deeplore",
            "X-Title": "deeplore eval",
        },
    )


def get_rag_answer(collection_name: str, question: str, api_key: str) -> str:
    """Query deeplore RAG for an answer."""
    try:
        from core.ingestion import CollectionConfig
        from core.collection import Collection
        config = CollectionConfig.load(collection_name, str(PROJECT_ROOT / "config"))
        collection = Collection.load(config, api_key)
        return collection.query(question)
    except Exception as e:
        return f"[RAG ERROR: {e}]"


def get_baseline_answer(client: OpenAI, question: str, model: str = "anthropic/claude-3-5-haiku") -> str:
    """Get a baseline LLM answer with no collection context."""
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": BASELINE_PROMPT.format(question=question)}],
            max_tokens=800,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"[BASELINE ERROR: {e}]"


def judge_answers(
    client: OpenAI,
    question: str,
    rag_answer: str,
    baseline_answer: str,
    collection: str = "",
    model: str = "anthropic/claude-3-5-haiku",
) -> dict[str, Any]:
    """Use LLM judge to score both answers."""
    prompt = JUDGE_PROMPT.format(
        question=question,
        rag_answer=rag_answer,
        baseline_answer=baseline_answer,
        collection=collection or "the lecture series",
    )
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
                temperature=0.0,
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown code blocks if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            return json.loads(raw.strip())
        except (json.JSONDecodeError, Exception) as e:
            if attempt < 2:
                time.sleep(2)
            else:
                return {
                    "A": {"groundedness": 0, "specificity": 0, "accuracy": 0},
                    "B": {"groundedness": 0, "specificity": 0, "accuracy": 0},
                    "winner": "error",
                    "reasoning": f"Judge failed: {e}",
                }


def score_total(scores: dict) -> float:
    return scores.get("groundedness", 0) + scores.get("specificity", 0) + scores.get("accuracy", 0)


def run_eval(
    collection_name: str,
    questions_path: Path,
    limit: int | None,
    output_path: Path | None,
    judge_model: str,
    baseline_model: str,
) -> None:
    with open(questions_path) as f:
        data = yaml.safe_load(f)
    questions = data.get("questions", [])
    if limit:
        questions = questions[:limit]

    client = get_openrouter_client()
    results = []

    print(f"Evaluating collection '{collection_name}' — {len(questions)} question(s)\n")
    print(f"{'ID':<6} {'Q (truncated)':<50} {'RAG':>5} {'BASE':>5} {'WIN':<6}")
    print("-" * 75)

    rag_wins = 0
    baseline_wins = 0
    ties = 0

    for q in questions:
        qid = q.get("id", "?")
        question = q.get("question", "")
        print(f"{qid:<6} Fetching RAG answer...", end="\r")

        rag_answer = get_rag_answer(collection_name, question, os.environ.get("OPENROUTER_API_KEY", ""))
        baseline_answer = get_baseline_answer(client, question, model=baseline_model)
        judgment = judge_answers(client, question, rag_answer, baseline_answer, collection_name, model=judge_model)

        rag_total = score_total(judgment.get("A", {}))
        base_total = score_total(judgment.get("B", {}))
        winner = judgment.get("winner", "?")

        if winner == "A":
            rag_wins += 1
        elif winner == "B":
            baseline_wins += 1
        else:
            ties += 1

        q_short = question[:47] + "..." if len(question) > 50 else question
        print(f"{qid:<6} {q_short:<50} {rag_total:>5.0f} {base_total:>5.0f} {winner:<6}")

        results.append({
            "id": qid,
            "question": question,
            "category": q.get("category", ""),
            "rag_answer": rag_answer,
            "baseline_answer": baseline_answer,
            "judgment": judgment,
            "rag_total": rag_total,
            "baseline_total": base_total,
        })

        time.sleep(0.5)

    # Summary
    total = len(results)
    avg_rag = sum(r["rag_total"] for r in results) / total if total else 0
    avg_base = sum(r["baseline_total"] for r in results) / total if total else 0

    print("\n" + "=" * 75)
    print(f"SUMMARY — {total} questions")
    print(f"  RAG avg score:      {avg_rag:.1f}/15")
    print(f"  Baseline avg score: {avg_base:.1f}/15")
    print(f"  RAG wins:           {rag_wins}/{total}")
    print(f"  Baseline wins:      {baseline_wins}/{total}")
    print(f"  Ties:               {ties}/{total}")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(
                {
                    "collection": collection_name,
                    "questions_file": str(questions_path),
                    "judge_model": judge_model,
                    "baseline_model": baseline_model,
                    "summary": {
                        "total": total,
                        "rag_avg": round(avg_rag, 2),
                        "baseline_avg": round(avg_base, 2),
                        "rag_wins": rag_wins,
                        "baseline_wins": baseline_wins,
                        "ties": ties,
                    },
                    "results": results,
                },
                f,
                indent=2,
            )
        print(f"\nFull results saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="LLM-as-judge eval harness for deeplore")
    parser.add_argument("--collection", required=True, help="Collection name (e.g. iliad)")
    parser.add_argument(
        "--questions", required=True,
        help="Path to YAML questions file (e.g. eval/iliad_questions.yaml)"
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit to first N questions")
    parser.add_argument("--output", default=None, help="Path to save JSON results")
    parser.add_argument(
        "--judge-model",
        default="anthropic/claude-3-5-haiku",
        help="Model used as judge (default: claude-3-5-haiku)"
    )
    parser.add_argument(
        "--baseline-model",
        default="anthropic/claude-3-5-haiku",
        help="Model used for baseline answers (default: claude-3-5-haiku)"
    )
    args = parser.parse_args()

    questions_path = Path(args.questions)
    if not questions_path.is_absolute():
        questions_path = PROJECT_ROOT / questions_path
    if not questions_path.exists():
        print(f"Error: questions file not found: {questions_path}", file=sys.stderr)
        sys.exit(1)

    output_path = Path(args.output) if args.output else None
    if output_path and not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    run_eval(
        collection_name=args.collection,
        questions_path=questions_path,
        limit=args.limit,
        output_path=output_path,
        judge_model=args.judge_model,
        baseline_model=args.baseline_model,
    )


if __name__ == "__main__":
    main()
