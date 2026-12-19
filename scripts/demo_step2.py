"""Run step 2 on the sample data: ingest, noise gate, novelty check, clustering."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import services  # noqa: E402


def main() -> None:
    result = services.ingest()
    print(f"ingested {len(result.observations)} observations from {result.report.total_files} files\n")

    summary = services.analyze()
    print("=== OPEN-SET ANALYSIS ===")
    print(f"total={summary.total}  known={summary.known}  unknown={summary.unknown}  noise={summary.noise}\n")
    for r in summary.results:
        name = Path(r.path).name
        extra = ""
        if r.status == "noise":
            extra = " | " + "; ".join(r.reasons)
        else:
            sim = "-" if r.reference_similarity is None else f"{r.reference_similarity:.2f}"
            extra = f" | pred={r.predicted_label!r} conf={r.confidence:.3f} entropy={r.entropy:.3f} ref_sim={sim} novelty={r.novelty_score:.3f}"
            if r.cluster_id:
                extra += f" cluster={r.cluster_id}"
        print(f"  {r.status:7} {r.source_type:5} {name:22}{extra}")
        if r.status != "noise" and r.reasons:
            print(f"          reasons: {'; '.join(r.reasons)}")

    print("\n=== UNKNOWN CLUSTERS ===")
    if not summary.clusters:
        print("  none")
    for c in summary.clusters:
        print(f"  {c.id}: {c.label}  size={c.size}  coherence={c.coherence}")
        for m in c.members:
            print(f"      {Path(m.path).name}  (model confidence {m.confidence:.3f})")


if __name__ == "__main__":
    main()
