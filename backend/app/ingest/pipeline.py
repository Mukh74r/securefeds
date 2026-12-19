"""Scan a dataset folder and build clean, de-duplicated observations."""
from __future__ import annotations

import hashlib
from pathlib import Path

from ..schemas import IngestResult, Issue, Metadata, Observation, QualityReport
from . import audio as audio_io
from . import image as image_io
from .metadata import load_metadata


def scan_directory(directory: Path) -> IngestResult:
    directory = Path(directory)
    report = QualityReport()
    issues: list[Issue] = []

    meta_by_file, rows = load_metadata(directory, issues)
    report.metadata_rows = rows

    seen_hashes: dict[str, str] = {}
    observations: list[Observation] = []

    files = sorted(p for p in directory.rglob("*") if p.is_file() and not p.name.startswith("."))
    for path in files:
        suffix = path.suffix.lower()
        if suffix in audio_io.AUDIO_SUFFIXES:
            source_type = "audio"
        elif suffix in image_io.IMAGE_SUFFIXES:
            source_type = "image"
        else:
            continue

        report.total_files += 1
        rel = str(path.relative_to(directory))
        try:
            if source_type == "audio":
                report.audio_files += 1
                digest = audio_io.content_hash(path)
                file_meta = audio_io.probe_audio(path)
            else:
                report.image_files += 1
                digest = image_io.content_hash(path)
                file_meta = image_io.probe_image(path)
        except Exception as exc:  # noqa: BLE001
            report.unreadable += 1
            report.issues.append(Issue(path=rel, kind="unreadable_file", detail=str(exc)))
            if source_type == "audio":
                report.audio_files -= 1
            else:
                report.image_files -= 1
            continue

        if digest in seen_hashes:
            report.duplicates += 1
            report.issues.append(
                Issue(path=rel, kind="duplicate_file", detail=f"same content as {seen_hashes[digest]}")
            )
            continue
        seen_hashes[digest] = rel

        meta: Metadata | None = meta_by_file.get(path.name.lower())
        if meta is None:
            # Metadata row may give a path with folders. Try the relative path too.
            meta = meta_by_file.get(rel.lower())
        if meta is None:
            meta = Metadata()
            report.missing_metadata += 1
        elif meta.species is None:
            report.missing_metadata += 1

        obs_id = hashlib.sha1(f"{rel}:{digest}".encode()).hexdigest()[:16]
        observations.append(
            Observation(
                id=obs_id,
                source_type=source_type,
                path=str(path),
                content_hash=digest,
                meta=meta,
                file_meta=file_meta,
            )
        )

    report.issues = issues + report.issues
    return IngestResult(observations=observations, report=report)
