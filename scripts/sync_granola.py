#!/usr/bin/env python3
"""
Sync meeting notes and transcripts from Granola into a local collection directory.

Configuration via environment variables:
  GRANOLA_FOLDER_ID     Granola folder UUID to sync from (required)
  GRANOLA_COLLECTION    Collection name / output directory under data/ (required)
  GRANOLA_DAYS_BACK     How many days back to scan (default: 60)

Output: data/<GRANOLA_COLLECTION>/raw/<meeting_id>.json

Each file schema:
  meeting_id, title, folder_key, collection, date, number, notes, transcript, pulled_at

Deduplication: filenames are <meeting_id>.json — already-synced meetings are skipped.
"""

import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
MCPORTER_CWD = Path.home() / ".openclaw" / "workspace"


def run_mcporter(args: list[str]) -> str:
    cmd = ["mcporter"] + args
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(MCPORTER_CWD))
    if result.returncode != 0:
        print(f"  [mcporter error] {result.stderr.strip()}", file=sys.stderr)
        return ""
    return result.stdout


def list_folder_meetings(folder_id: str, start: datetime, end: datetime) -> list[dict]:
    output = run_mcporter([
        "call", "granola.list_meetings",
        "--args", json.dumps({
            "time_range": "custom",
            "custom_start": start.strftime("%Y-%m-%dT00:00:00Z"),
            "custom_end":   end.strftime("%Y-%m-%dT23:59:59Z"),
            "folder_id":    folder_id,
        })
    ])
    meetings = []
    pattern = r'<meeting id="([^"]+)" title="([^"]+)" date="([^"]+)"'
    for m in re.finditer(pattern, output):
        mid, title, date = m.groups()
        meetings.append({"id": mid, "title": title, "date": date, "folder_id": folder_id})
    return meetings


def get_meeting_notes(meeting_id: str) -> str:
    output = run_mcporter([
        "call", "granola.get_meetings",
        "--args", json.dumps({"meeting_ids": [meeting_id]})
    ])
    match = re.search(r"<summary>(.*?)</summary>", output, re.DOTALL)
    return match.group(1).strip() if match else ""


def get_meeting_transcript(meeting_id: str) -> str:
    output = run_mcporter([
        "call", "granola.get_meeting_transcript",
        "--args", json.dumps({"meeting_id": meeting_id})
    ])
    try:
        return json.loads(output).get("transcript", "")
    except json.JSONDecodeError:
        return ""


def extract_number(title: str) -> int:
    m = re.search(r"\b(\d+)\b", title)
    return int(m.group(1)) if m else 0


def main():
    folder_id  = os.environ.get("GRANOLA_FOLDER_ID", "").strip()
    collection = os.environ.get("GRANOLA_COLLECTION", "").strip()
    days_back  = int(os.environ.get("GRANOLA_DAYS_BACK", "60"))

    if not folder_id or not collection:
        print("Error: GRANOLA_FOLDER_ID and GRANOLA_COLLECTION must be set.", file=sys.stderr)
        sys.exit(1)

    raw_dir = REPO_ROOT / "data" / collection / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing_ids = {f.stem for f in raw_dir.glob("*.json")}

    now   = datetime.now(timezone.utc)
    start = now - timedelta(days=days_back)

    meetings = list_folder_meetings(folder_id, start, now)
    new = [m for m in meetings if m["id"] not in existing_ids]
    print(f"{collection}: {len(meetings)} meetings in range, {len(new)} new")

    if not new:
        print("Nothing to sync.")
        return

    synced = errors = 0
    for meeting in new:
        mid = meeting["id"]
        print(f"  -> {meeting['title']}")

        notes      = get_meeting_notes(mid)
        transcript = get_meeting_transcript(mid)

        if not notes and not transcript:
            print(f"    WARNING: no content, skipping")
            errors += 1
            continue

        record = {
            "meeting_id":  mid,
            "title":       meeting["title"],
            "folder_key":  folder_id,
            "collection":  collection,
            "date":        meeting["date"],
            "number":      extract_number(meeting["title"]),
            "notes":       notes,
            "transcript":  transcript,
            "pulled_at":   datetime.now(timezone.utc).isoformat(),
        }

        out = raw_dir / f"{mid}.json"
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(f"    Saved {out.name}")
        synced += 1

    print(f"\nDone: {synced} synced, {errors} errors, {len(existing_ids)} already existed.")


if __name__ == "__main__":
    main()
