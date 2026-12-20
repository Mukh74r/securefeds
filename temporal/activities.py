"""Temporal activities for the SecureFeds field-data workflow.

Each activity imports the existing SecureFeds service inside its body, so
this module loads without the app's dependencies (models, database, API key).
Step 1 (ingest) and step 2 (analyze) overwrite stored data by observation id,
so a retry can repeat them safely.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from temporalio import activity


@activity.defn
def ingest(request: dict[str, Any]) -> dict[str, Any]:
    """Scan a folder and save observations and the quality report."""
    from backend.app import services

    directory = request.get("directory") or None
    result = services.ingest(Path(directory) if directory else None)
    return result.model_dump(mode="json")


@activity.defn
def analyze() -> dict[str, Any]:
    """Run noise gate, novelty, fusion and unknown clustering."""
    from backend.app import services

    return services.analyze().model_dump(mode="json")


@activity.defn
def evaluate_adaption() -> dict[str, Any]:
    """Send every saved analysis result to the Adaption reviewer."""
    from backend.app import services

    return services.evaluate_with_adaption().model_dump(mode="json")


@activity.defn
def export_labels() -> list[dict[str, Any]]:
    """Export expert-validated labels joined with observation data."""
    from backend.app import services

    return services.export_labels()
