#!/usr/bin/env python3
# scripts/ingest_youtube.py
"""
Ingest a YouTube playlist into a deeplore collection.

Transcripts are fetched via yt-dlp auto-captions (free, no API key needed).
Notes are generated via OpenRouter LLM.

Usage:
    python scripts/ingest_youtube.py \
        --playlist "https://www.youtube.com/playlist?list=PL..." \
        --collection iliad \
        --series "Iliad" \
        [--apify-token TOKEN] \
        [--api-key OPENROUTER_KEY] \
        [--limit N]

Outputs JSON files to data/<collection>/raw/<video_id>.json
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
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

APIFY_SCRIPT = Path.home() / ".openclaw/workspace/skills/youtube-apify-transcript/scripts/fetch_transcript.py"


def _parse_vtt(vtt_text: str) -> str:
    """Parse WebVTT auto-caption text into clean transcript string."""
    lines = vtt_text.splitlines()
    seen = set()
    output = []
    for line in lines:
        # Skip header, blank lines, timestamps, NOTE blocks
        if not line.strip():
            continue
        if line.startswith("WEBVTT") or line.startswith("Kind:") or line.startswith("Language:"):
            continue
        if re.match(r"^\d{2}:\d{2}:\d{2}", line):
            continue
        if re.match(r"^\d+$", line.strip()):
            continue
        # Strip inline timing tags like <00:00:01.000> and <c> tags
        clean = re.sub(r"<[^>]+>", "", line).strip()
        if not clean:
            continue
        # Deduplicate consecutive identical lines (VTT rolling-caption style)
        if clean not in seen:
            seen.add(clean)
            output.append(clean)
        # Reset dedup set every ~50 lines to allow re-appearing lines after gaps
        if len(seen) > 50:
            seen = set(output[-10:])  # keep last 10 as context
    return " ".join(output)


def fetch_transcript_ytdlp(video_id: str) -> str | None:
    """Fetch transcript using yt-dlp auto-generated captions (free, no Apify)."""
    import tempfile
    with tempfile.TemporaryDirectory() as tmpdir:
        output_template = os.path.join(tmpdir, "%(id)s")
        cmd = [
            "python3", "-m", "yt_dlp",
            "--write-auto-sub",
            "--sub-lang", "en",
            "--sub-format", "vtt",
            "--skip-download",
            "--quiet",
            "-o", output_template,
            f"https://www.youtube.com/watch?v={video_id}",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        # Find downloaded VTT file
        vtt_files = list(Path(tmpdir).glob("*.vtt"))
        if not vtt_files:
            return None
        vtt_text = vtt_files[0].read_text(encoding="utf-8")
        text = _parse_vtt(vtt_text)
        return text if text.strip() else None


NOTES_PROMPT = """\
You are an expert literary scholar. Read this lecture transcript on {series} and produce structured notes in Markdown.

Lecture title: {title}

Your notes MUST include these sections:

## Summary
What happens / is discussed in this lecture — the key events, books, or passages covered.

## Key Characters & Arcs
Characters featured and what they do, say, or undergo in this section.

## Core Themes
The themes the lecturer emphasizes (e.g. honor, rage, fate, mortality, divine intervention, glory vs. grief).

## Notable Passages & Speeches
Any specific passages, similes, speeches, or scenes highlighted by the lecturer.

## Literary & Philosophical Significance
Why this section matters in the epic and in the Western literary tradition.

## Connections
How this connects to the rest of the epic, other works, or broader ideas raised by the lecturer.

## Lecture Highlights
Key insights, interpretations, or analytical points unique to this lecturer's perspective.

Keep each section tight and specific. Preserve names, book numbers, and concepts exactly as used in the lecture.

TRANSCRIPT:
{transcript}
"""


def run_yt_dlp(playlist_url: str) -> list[dict]:
    """Get video metadata from a YouTube playlist using yt-dlp."""
    # Try yt-dlp binary first, then python3 -m yt_dlp
    commands = [
        ["yt-dlp", "--flat-playlist", "-j", playlist_url],
        [sys.executable, "-m", "yt_dlp", "--flat-playlist", "-j", playlist_url],
        ["python3", "-m", "yt_dlp", "--flat-playlist", "-j", playlist_url],
    ]
    result = None
    for cmd in commands:
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
            if result.returncode == 0:
                break
        except FileNotFoundError:
            continue
    if result is None or result.returncode != 0:
        stderr = result.stderr[:500] if result else "yt-dlp not found"
        print(f"yt-dlp error: {stderr}", file=sys.stderr)
        sys.exit(1)

    videos = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            data = json.loads(line)
            videos.append({
                "id": data.get("id"),
                "title": data.get("title", "Unknown"),
                "url": f"https://www.youtube.com/watch?v={data.get('id')}",
                "upload_date": data.get("upload_date"),
                "playlist_index": data.get("playlist_index"),
            })
        except json.JSONDecodeError:
            continue
    return videos


def fetch_transcript(video_url: str, apify_token: str | None = None) -> dict | None:
    """
    Fetch transcript for a video.
    Primary: yt-dlp auto-captions (free, fast).
    Fallback: Apify script (if yt-dlp yields nothing and apify_token provided).
    Returns a dict with 'full_text' key.
    """
    # Extract video ID from URL
    vid_id_match = re.search(r"[?&]v=([a-zA-Z0-9_-]{11})", video_url)
    vid_id = vid_id_match.group(1) if vid_id_match else video_url.split("/")[-1]

    # Try yt-dlp first
    text = fetch_transcript_ytdlp(vid_id)
    if text:
        return {"full_text": text, "transcript": []}

    # Fallback: Apify
    if apify_token and APIFY_SCRIPT.exists():
        print(f"  yt-dlp captions empty, falling back to Apify...", file=sys.stderr)
        env = os.environ.copy()
        env["APIFY_API_TOKEN"] = apify_token
        result = subprocess.run(
            [sys.executable, str(APIFY_SCRIPT), video_url, "--json", "--no-cache"],
            capture_output=True, text=True, timeout=180, env=env
        )
        if result.returncode == 0:
            try:
                return json.loads(result.stdout)
            except json.JSONDecodeError:
                pass
        print(f"  Apify fetch also failed: {result.stderr[:200]}", file=sys.stderr)

    return None


def generate_notes(title: str, series: str, transcript_text: str, api_key: str) -> str:
    """Generate structured notes from a transcript using an LLM via OpenRouter."""
    try:
        from openai import OpenAI
    except ImportError:
        print("openai package required: pip install openai", file=sys.stderr)
        return ""

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )

    # Truncate very long transcripts to ~80k chars to fit context
    max_chars = 80_000
    if len(transcript_text) > max_chars:
        transcript_text = transcript_text[:max_chars] + "\n\n[transcript truncated]"

    prompt = NOTES_PROMPT.format(title=title, series=series, transcript=transcript_text)

    try:
        response = client.chat.completions.create(
            model="anthropic/claude-3-5-haiku",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
            temperature=0.3,
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"  LLM notes generation failed: {e}", file=sys.stderr)
        return ""


def parse_episode_number(title: str, playlist_index: int | None) -> int:
    """Extract lecture number from title or fall back to playlist index."""
    import re
    # Try "Episode 01", "Episode 1", "Ep. 1" patterns
    match = re.search(r"[Ee]pisode\s+(\d+)", title)
    if match:
        return int(match.group(1))
    # Try "Lecture 1" patterns
    match = re.search(r"[Ll]ecture\s+(\d+)", title)
    if match:
        return int(match.group(1))
    # Fall back to playlist index
    return playlist_index or 0


def ingest_playlist(
    playlist_url: str,
    collection: str,
    series: str,
    apify_token: str | None,
    api_key: str,
    limit: int | None = None,
):
    """Main ingestion loop: fetch transcripts + notes, save JSON files."""
    output_dir = PROJECT_ROOT / "data" / collection / "raw"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching playlist metadata...")
    videos = run_yt_dlp(playlist_url)
    if not videos:
        print("No videos found in playlist.", file=sys.stderr)
        sys.exit(1)

    if limit:
        videos = videos[:limit]

    print(f"Found {len(videos)} video(s). Starting ingestion into '{collection}' ({series})...\n")

    success = 0
    skipped = 0
    failed = 0

    for i, video in enumerate(videos, 1):
        vid_id = video["id"]
        title = video["title"]
        out_path = output_dir / f"{vid_id}.json"

        print(f"[{i}/{len(videos)}] {title}")

        # Skip if already ingested
        if out_path.exists():
            print(f"  → already exists, skipping")
            skipped += 1
            continue

        # Fetch transcript
        print(f"  → fetching transcript...")
        transcript_data = fetch_transcript(video["url"], apify_token)
        if not transcript_data:
            print(f"  → FAILED (no transcript)")
            failed += 1
            continue

        transcript_text = transcript_data.get("full_text", "")
        if not transcript_text:
            # Try joining segment texts
            segments = transcript_data.get("transcript", [])
            transcript_text = " ".join(s.get("text", "") for s in segments if isinstance(s, dict))

        if not transcript_text.strip():
            print(f"  → FAILED (empty transcript)")
            failed += 1
            continue

        # Generate notes
        print(f"  → generating notes ({len(transcript_text):,} chars)...")
        notes = generate_notes(title, series, transcript_text, api_key)
        if not notes:
            print(f"  → WARNING: notes generation failed, saving without notes")

        # Build document
        episode_num = parse_episode_number(title, video.get("playlist_index"))

        doc = {
            "id": vid_id,
            "title": title,
            "series": series,
            "number": episode_num,
            "date": video.get("upload_date") or "",
            "source": "youtube",
            "notes": notes,
            "transcript": transcript_text,
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False, indent=2)

        print(f"  → saved to {out_path.relative_to(PROJECT_ROOT)}")
        success += 1

        # Brief pause to avoid hammering APIs
        if i < len(videos):
            time.sleep(1)

    print(f"\n{'='*50}")
    print(f"Ingestion complete: {success} saved, {skipped} skipped, {failed} failed")
    print(f"Output directory: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Ingest a YouTube playlist into a deeplore collection"
    )
    parser.add_argument(
        "--playlist", required=True,
        help="YouTube playlist URL"
    )
    parser.add_argument(
        "--collection", required=True,
        help="Collection name / slug (e.g. iliad)"
    )
    parser.add_argument(
        "--series", required=True,
        help="Series display name used in notes prompt (e.g. 'Iliad')"
    )
    parser.add_argument(
        "--apify-token",
        default=os.environ.get("APIFY_API_TOKEN"),
        help="Apify API token (or set APIFY_API_TOKEN env var)"
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENROUTER_API_KEY"),
        help="OpenRouter API key for note generation (or set OPENROUTER_API_KEY env var)"
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Limit to first N videos (for testing)"
    )
    args = parser.parse_args()

    if not args.api_key:
        print("Error: --api-key or OPENROUTER_API_KEY required", file=sys.stderr)
        sys.exit(1)

    ingest_playlist(
        playlist_url=args.playlist,
        collection=args.collection,
        series=args.series,
        apify_token=args.apify_token,
        api_key=args.api_key,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
