#!/usr/bin/env python3
"""
Sync Vedanta meeting notes + transcripts from Granola into data/vedanta/raw/.
Runs daily at 2 AM ET via cron.

Pulls from two Granola folders:
  - Vedanta World Lectures (d9d687a8-6743-4cff-ac45-269745fa251f)
  - NY VS Lectures        (cf8edb9c-98b5-4567-ad53-f9b847accf56)

Deduplication: filenames are <meeting_id>.json — already-synced meetings are skipped.

Each file schema:
  meeting_id, title, folder_key, collection, date, number, notes, transcript, pulled_at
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
RAW_DIR = REPO_ROOT / "data" / "vedanta" / "raw"
MCPORTER_CWD = Path.home() / ".openclaw" / "workspace"

# Granola folder IDs → local folder_key
FOLDERS = {
    "d9d687a8-6743-4cff-ac45-269745fa251f": "vedanta_world",
}

COLLECTION_MAP = {
    "vedanta_world": "vedanta_world_lectures",
    "vedanta_ny":    "vedanta_ny_lectures",
}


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
    m = re.search(r"\bVT\s+(\d+)\b", title, re.IGNORECASE)
    return int(m.group(1)) if m else 0


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    existing_ids = {f.stem for f in RAW_DIR.glob("*.json")}

    # Scan last 60 days — wide enough to catch gaps without fetching everything
    now = datetime.now(timezone.utc)
    start = now - timedelta(days=60)

    all_new = []
    for folder_id, folder_key in FOLDERS.items():
        meetings = list_folder_meetings(folder_id, start, now)
        new = [m for m in meetings if m["id"] not in existing_ids]
        print(f"{folder_key}: {len(meetings)} meetings in range, {len(new)} new")
        for m in new:
            m["folder_key"] = folder_key
        all_new.extend(new)

    if not all_new:
        print("Nothing to sync.")
        return

    synced = errors = 0
    for meeting in all_new:
        mid = meeting["id"]
        print(f"  → [{meeting['folder_key']}] {meeting['title']}")

        notes      = get_meeting_notes(mid)
        transcript = get_meeting_transcript(mid)

        if not notes and not transcript:
            print(f"    WARNING: no content, skipping")
            errors += 1
            continue

        folder_key = meeting["folder_key"]
        record = {
            "meeting_id":  mid,
            "title":       meeting["title"],
            "folder_key":  folder_key,
            "collection":  COLLECTION_MAP.get(folder_key, folder_key),
            "date":        meeting["date"],
            "number":      extract_number(meeting["title"]),
            "notes":       notes,
            "transcript":  transcript,
            "pulled_at":   datetime.now(timezone.utc).isoformat(),
        }

        out = RAW_DIR / f"{mid}.json"
        out.write_text(json.dumps(record, indent=2, ensure_ascii=False))
        print(f"    Saved {out.name}")
        synced += 1

    print(f"\nDone: {synced} synced, {errors} errors, {len(existing_ids)} already existed.")


if __name__ == "__main__":
    main()
