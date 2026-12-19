"""Read and normalise ecological metadata tables (CSV / JSON / JSONL)."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from ..schemas import Issue, Metadata

COLUMN_ALIASES: dict[str, tuple[str, ...]] = {
    "file_name": ("file_name", "filename", "file", "path", "audio", "image", "clip", "id"),
    "species": ("species", "label", "common_name", "species_name", "class", "taxon"),
    "scientific_name": ("scientific_name", "scientificname", "latin_name", "binomial"),
    "recorded_at": ("recorded_at", "timestamp", "date", "datetime", "time", "recorded"),
    "site": ("site", "location", "locality", "place", "station"),
    "latitude": ("latitude", "lat", "y"),
    "longitude": ("longitude", "lon", "lng", "long", "x"),
    "habitat": ("habitat", "biome", "land_cover", "habitat_type"),
}

MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none", "unknown", "-", "?"}


def clean_text(value: Any) -> str | None:
    """Return a trimmed string, or None for empty / placeholder values."""
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    if text.lower() in MISSING_TOKENS:
        return None
    return text


def normalise_species(value: Any) -> str | None:
    """Make label casing and spacing consistent."""
    text = clean_text(value)
    if text is None:
        return None
    return re.sub(r"\s+", " ", text).strip(" .,;:").lower()


def normalise_key(name: str) -> str:
    return re.sub(r"[\s\-]+", "_", name.strip().lower())


def _to_float(value: Any) -> float | None:
    text = clean_text(value)
    if text is None:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def map_row(row: dict[str, Any]) -> Metadata:
    """Map one raw table row to Metadata, accepting many column names."""
    norm = {normalise_key(k): v for k, v in row.items()}
    mapped: dict[str, Any] = {}
    used: set[str] = set()
    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in norm and clean_text(norm[alias]) is not None:
                mapped[field] = norm[alias]
                used.add(alias)
                break
    extra = {k: v for k, v in row.items() if normalise_key(k) not in used and clean_text(v) is not None}
    return Metadata(
        file_name=clean_text(mapped.get("file_name")),
        species=normalise_species(mapped.get("species")),
        scientific_name=clean_text(mapped.get("scientific_name")),
        recorded_at=clean_text(mapped.get("recorded_at")),
        site=clean_text(mapped.get("site")),
        latitude=_to_float(mapped.get("latitude")),
        longitude=_to_float(mapped.get("longitude")),
        habitat=clean_text(mapped.get("habitat")),
        extra={k: v for k, v in extra.items() if clean_text(v) is not None},
    )


def _rows_from_csv(path: Path) -> list[dict[str, Any]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _rows_from_json(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_metadata(directory: Path, issues: list[Issue]) -> tuple[dict[str, Metadata], int]:
    """Read every table file in `directory`.

    Returns a map from lower-case file name -> Metadata, plus the row count.
    Files are matched by the `file_name` column; if absent, by row order per folder.
    """
    by_file: dict[str, Metadata] = {}
    rows_total = 0
    table_files = sorted(
        p for p in directory.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".json", ".jsonl"}
    )
    for table in table_files:
        try:
            rows = _rows_from_csv(table) if table.suffix.lower() == ".csv" else _rows_from_json(table)
        except Exception as exc:  # noqa: BLE001
            issues.append(Issue(path=str(table), kind="unreadable_metadata", detail=str(exc)))
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            meta = map_row(row)
            rows_total += 1
            if meta.file_name:
                key = Path(meta.file_name).name.lower()
                if key in by_file:
                    # First record wins. Keep the duplicate as an issue for review.
                    issues.append(Issue(path=str(table), kind="duplicate_metadata_row", detail=meta.file_name))
                    continue
                by_file[key] = meta
    return by_file, rows_total
