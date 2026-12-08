"""Summarize MS-DC lifecycle diagnostics for formal and replay runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

DIAGNOSTIC_FIELDS = [
    "seq_name",
    "tracker",
    "reacquire_attempts",
    "reacquire_opportunities",
    "reacquire_success",
    "reacquire_success_rate",
    "fragmentation_count",
    "track_break_count",
    "removed_recovery_attempts",
    "removed_recovery_success",
    "removed_recovery_success_rate",
    "removed_guard_fallback_new_id",
]

_REACQUIRE_EVENTS = {"REACQUIRED", "LOST_REACQUIRED", "REACQUIRE_LOST"}
_REACQUIRE_ATTEMPT_EVENTS = {"REACQUIRE_ATTEMPT", "LOST_REACQUIRE_ATTEMPT"}
_REACQUIRE_OPPORTUNITY_EVENTS = {"REACQUIRE_OPPORTUNITY", "LOST_REACQUIRE_OPPORTUNITY"}


def _read_jsonl(path: str | Path) -> list[dict]:
    jsonl_path = Path(path)
    if not jsonl_path.is_file():
        return []
    rows: list[dict] = []
    with jsonl_path.open("r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                rows.append(item)
    return rows


def _read_csv(path: str | Path) -> list[dict]:
    csv_path = Path(path)
    if not csv_path.is_file():
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def compute_break_count(matched_segments: str) -> int:
    segments = [segment.strip() for segment in str(matched_segments or "").split(";") if segment.strip()]
    return max(0, len(segments) - 1)


def summarize_msdc_diagnostics(
    events_path: str | Path,
    per_gt_diagnostics_path: str | Path,
) -> dict:
    events = _read_jsonl(events_path)
    per_gt_rows = _read_csv(per_gt_diagnostics_path)

    reacquire_attempts = 0
    reacquire_opportunities = 0
    reacquire_success = 0
    removed_recovery_attempts = 0
    removed_recovery_success = 0
    removed_guard_fallback_new_id = 0

    for event in events:
        event_type = str(event.get("event_type", "")).strip().upper()
        if event_type in _REACQUIRE_ATTEMPT_EVENTS:
            reacquire_attempts += 1

        if event_type in _REACQUIRE_OPPORTUNITY_EVENTS:
            reacquire_opportunities += 1

        if event_type in _REACQUIRE_EVENTS:
            reacquire_success += 1

        if event_type == "REMOVED_ID_RECOVERY_CANDIDATE":
            removed_recovery_attempts += 1
            extra = event.get("extra") if isinstance(event.get("extra"), dict) else {}
            recovered_public_id = extra.get("recovered_public_id")
            if recovered_public_id not in (None, ""):
                removed_recovery_success += 1

        if event_type == "PREVENT_REMOVED_ID_REUSE":
            removed_recovery_attempts += 1

        if (
            event_type == "NEW_ID_CREATED"
            and event.get("reason") == "removed_guard_conflict_new_gid"
        ):
            removed_guard_fallback_new_id += 1

    fragmentation_count = 0
    track_break_count = 0
    for row in per_gt_rows:
        predicted_id_count = _coerce_int(row.get("predicted_id_count")) or 0
        fragmentation_count += max(0, predicted_id_count - 1)
        track_break_count += compute_break_count(str(row.get("matched_segments", "")))

    return {
        "seq_name": "",
        "tracker": "",
        "reacquire_attempts": int(reacquire_attempts),
        "reacquire_opportunities": int(reacquire_opportunities),
        "reacquire_success": int(reacquire_success),
        "reacquire_success_rate": (
            round(reacquire_success / reacquire_opportunities, 4)
            if reacquire_opportunities
            else "N/A"
        ),
        "removed_recovery_attempts": int(removed_recovery_attempts),
        "removed_recovery_success": int(removed_recovery_success),
        "removed_recovery_success_rate": (
            round(removed_recovery_success / removed_recovery_attempts, 4)
            if removed_recovery_attempts
            else "N/A"
        ),
        "removed_guard_fallback_new_id": int(removed_guard_fallback_new_id),
        "fragmentation_count": int(fragmentation_count),
        "track_break_count": int(track_break_count),
    }


def write_msdc_diagnostic_summary(output_path: str | Path, rows: Iterable[dict]) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=DIAGNOSTIC_FIELDS)
        writer.writeheader()
        for values in rows:
            row = {field: "" for field in DIAGNOSTIC_FIELDS}
            row.update({key: value for key, value in values.items() if key in DIAGNOSTIC_FIELDS})
            writer.writerow(row)
    return output_path


def _coerce_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
