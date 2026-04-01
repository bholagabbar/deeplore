#!/usr/bin/env python3
# scripts/build_justice.py
"""
One-shot script to build the Justice collection from Michael Sandel's Harvard lectures.
Fetches transcripts via Apify (karamelo~youtube-transcripts) and generates notes via LLM.

Usage:
    APIFY_API_TOKEN=... OPENROUTER_API_KEY=... python scripts/build_justice.py
    python scripts/build_justice.py --limit 3  # test first 3 lectures
"""
import argparse
import html
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
APIFY_SCRIPT = Path.home() / ".openclaw/workspace/skills/youtube-apify-transcript/scripts/fetch_transcript.py"
OUTPUT_DIR = PROJECT_ROOT / "data" / "justice" / "raw"

PLAYLIST_URL = "https://www.youtube.com/playlist?list=PL30C13C91CFFEFEA6"
ACTOR = "karamelo~youtube-transcripts"

# Core 12 Harvard lecture episodes only
EPISODE_IDS = [
    ("kBdfcR-8hEY",  1, 'THE MORAL SIDE OF MURDER'),
    ("0O2Rq4HJBxw",  2, 'PUTTING A PRICE TAG ON LIFE'),
    ("Qw4l1w0rkjs",  3, 'FREE TO CHOOSE'),
    ("MGyygiXMzRk",  4, 'THIS LAND IS MY LAND'),
    ("8yT4RZy1t3s",  5, 'HIRED GUNS'),
    ("8rv-4aUbZxQ",  6, 'MIND YOUR MOTIVE'),
    ("KqzW0eHzDSQ",  7, 'A LESSON IN LYING'),
    ("VcL66zx_6No",  8, "WHAT'S A FAIR START?"),
    ("AUhReMT5uqA",  9, 'ARGUING AFFIRMATIVE ACTION'),
    ("MuiazbyOSqQ", 10, 'THE GOOD CITIZEN'),
    ("iOotE9_OGGs", 11, 'THE CLAIMS OF COMMUNITY'),
    ("EzD9P-9sj4M", 12, 'DEBATING SAME-SEX MARRIAGE'),
]

NOTES_PROMPT = """\
You are a rigorous academic assistant helping to study Michael Sandel's Harvard Justice course.
Read the following lecture transcript and produce structured notes in Markdown.

Your notes MUST include these five sections exactly:

## Core Question
The central philosophical or moral question this lecture investigates.

## Key Arguments
The main arguments developed, with the thinkers behind them (if named). Be specific — name the theorists, positions, and their logic.

## Thought Experiments & Examples
Notable examples, dilemmas, or thought experiments used to illuminate the arguments. Include: the trolley problem, Afghan goat-herder case, draft cases, tax examples, or whatever Sandel uses.

## Tensions & Counterarguments
The main tensions, objections, or competing positions raised in the lecture.

## Where This Leaves Us
What the lecture resolves, what remains open, and what question it is setting up for the next lecture.

Be precise and substantive. Preserve the names of thinkers, cases, and philosophical concepts exactly as used.

TRANSCRIPT:
{transcript}
"""


def fetch_transcript(video_id: str, apify_token: str, venv_python: str) -> str:
    """Fetch transcript text from YouTube via Apify. Returns plain text."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    env = os.environ.copy()
    env["APIFY_API_TOKEN"] = apify_token

    result = subprocess.run(
        [venv_python, str(APIFY_SCRIPT), url, "--actor", ACTOR, "--json"],
        capture_output=True, text=True, timeout=180, env=env
    )
    if result.returncode != 0:
        print(f"  Apify error: {result.stderr[:300]}", file=sys.stderr)
        return ""

    try:
        data = json.loads(result.stdout)
    except json.JSONDecodeError:
        print(f"  JSON parse error", file=sys.stderr)
        return ""

    # karamelo actor returns captions list
    segments = data.get("transcript", [])
    if not segments:
        # fallback to captions key
        segments = data.get("captions", [])

    texts = []
    for seg in segments:
        if isinstance(seg, dict):
            t = seg.get("text", "").strip()
        elif isinstance(seg, str):
            t = seg.strip()
        else:
            continue
        if t:
            texts.append(html.unescape(t))

    full_text = " ".join(texts)
    if not full_text and data.get("full_text"):
        full_text = html.unescape(data["full_text"])

    return full_text


def generate_notes(transcript_text: str, api_key: str) -> str:
    """Generate structured notes via OpenRouter (claude-3-5-haiku)."""
    try:
        from openai import OpenAI
    except ImportError:
        print("openai not installed", file=sys.stderr)
        return ""

    client = OpenAI(api_key=api_key, base_url="https://openrouter.ai/api/v1")

    max_chars = 80_000
    if len(transcript_text) > max_chars:
        transcript_text = transcript_text[:max_chars] + "\n\n[transcript truncated]"

    prompt = NOTES_PROMPT.format(transcript=transcript_text)

    try:
        resp = client.chat.completions.create(
            model="anthropic/claude-3-5-haiku",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"  LLM error: {e}", file=sys.stderr)
        return ""


def main():
    parser = argparse.ArgumentParser(description="Build Justice collection from Sandel's Harvard lectures")
    parser.add_argument("--apify-token", default=os.environ.get("APIFY_API_TOKEN"))
    parser.add_argument("--api-key", default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument("--limit", type=int, default=None, help="Only process first N lectures")
    parser.add_argument("--force", action="store_true", help="Re-fetch even if file exists")
    args = parser.parse_args()

    if not args.apify_token:
        print("Error: APIFY_API_TOKEN required", file=sys.stderr)
        sys.exit(1)
    if not args.api_key:
        print("Error: OPENROUTER_API_KEY required", file=sys.stderr)
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Find Python interpreter in .venv
    venv_python = str(PROJECT_ROOT / ".venv" / "bin" / "python3")
    if not Path(venv_python).exists():
        venv_python = sys.executable

    episodes = EPISODE_IDS
    if args.limit:
        episodes = episodes[:args.limit]

    print(f"Building Justice collection: {len(episodes)} lectures\n")

    success = 0
    skipped = 0
    failed = 0

    for video_id, number, subtitle in episodes:
        full_title = f'Justice: What\'s The Right Thing To Do? Episode {number:02d}: "{subtitle}"'
        out_path = OUTPUT_DIR / f"{video_id}.json"

        print(f"[{number:2d}/12] {subtitle}")

        if out_path.exists() and not args.force:
            # Check if it has a transcript
            with open(out_path) as f:
                existing = json.load(f)
            if existing.get("transcript"):
                print(f"  -> already exists, skipping")
                skipped += 1
                continue

        # Fetch transcript
        print(f"  -> fetching transcript via Apify ({ACTOR})...")
        transcript = fetch_transcript(video_id, args.apify_token, venv_python)
        if not transcript:
            print(f"  -> FAILED: empty transcript")
            failed += 1
            continue

        print(f"  -> generating notes ({len(transcript):,} chars)...")
        notes = generate_notes(transcript, args.api_key)
        if not notes:
            print(f"  -> WARNING: notes generation failed")

        doc = {
            "id": video_id,
            "title": subtitle.title(),
            "full_title": full_title,
            "series": "Justice",
            "number": number,
            "date": "",
            "source": "youtube",
            "playlist_url": PLAYLIST_URL,
            "notes": notes,
            "transcript": transcript,
            "pulled_at": datetime.utcnow().isoformat() + "Z",
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)

        print(f"  -> saved ({len(notes)} note chars)")
        success += 1

        time.sleep(1)

    print(f"\n{'='*50}")
    print(f"Done: {success} saved, {skipped} skipped, {failed} failed")
    print(f"Output: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
