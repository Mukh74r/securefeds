"""Run ingestion and predictions on the sample data and print the results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import services  # noqa: E402
from backend.app.config import settings  # noqa: E402


def main() -> None:
    result = services.ingest()
    print("=== DATA QUALITY REPORT ===")
    print(json.dumps(result.report.model_dump(exclude={"issues"}), indent=2))
    for issue in result.report.issues:
        print(f"  issue: {issue.kind}: {issue.path} ({issue.detail})")

    print("\n=== OBSERVATIONS ===")
    for obs in result.observations:
        print(f"  {obs.source_type:5} {Path(obs.path).name:22} label={obs.meta.species} site={obs.meta.site} {obs.file_meta}")

    top_k = settings.top_k
    for obs in result.observations:
        prediction = services.predict_observation(obs.id, top_k=top_k)
        print(f"\n[{obs.source_type}] {Path(obs.path).name}  ({prediction.elapsed_ms} ms, model={prediction.model})")
        for score in prediction.top_k:
            print(f"    {score.confidence:6.3f}  {score.label}")


if __name__ == "__main__":
    main()
