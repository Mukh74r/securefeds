"""Run step 3 on the sample data: fusion with fallback, then Adaption review.

Usage:
    .venv/bin/python scripts/demo_step3.py              # fusion + Adaption review
    .venv/bin/python scripts/demo_step3.py --no-adaption  # fusion only
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.app import services  # noqa: E402
from backend.app.integrations import adaption  # noqa: E402


def main() -> None:
    skip_adaption = "--no-adaption" in sys.argv
    result = services.ingest()
    print(f"ingested {len(result.observations)} observations from {result.report.total_files} files\n")

    summary = services.analyze()
    print("=== FUSION RESULTS ===")
    print(
        f"total={summary.total}  known={summary.known}  unknown={summary.unknown}  "
        f"noise={summary.noise}  fallback={summary.fallback}\n"
    )
    for r in summary.results:
        name = Path(r.path).name
        label = r.fused_label or "-"
        print(
            f"  {r.status:7} {r.source_type:5} {name:24} fused={label:15} "
            f"conf={r.fused_confidence:.3f} mode={r.fusion_mode:13} "
            f"present={','.join(r.present_modalities) or '-':12} "
            f"missing={','.join(r.missing_modalities) or '-'}"
        )
        if r.suggested_label and r.suggested_label != r.fused_label:
            print(f"          best weak candidate: {r.suggested_label}")
        if r.cluster_id:
            print(f"          cluster: {r.cluster_id}")
        for reason in r.fusion_reasons:
            print(f"          - {reason}")

    print("\n=== FALLBACK CASES ===")
    fallback = [r for r in summary.results if r.fallback_used]
    if not fallback:
        print("  none")
    for r in fallback:
        name = Path(r.path).name
        print(
            f"  {name:24} status={r.status:7} mode={r.fusion_mode:13} "
            f"missing={','.join(r.missing_modalities)}  fused={r.fused_label or '-'} "
            f"conf={r.fused_confidence:.3f}"
        )

    if skip_adaption:
        return
    print("\n=== ADAPTION REVIEW (independent check) ===")
    if not adaption.is_configured():
        print("  skipped: ADAPTION_API_KEY is not set")
        return
    evaluation = services.evaluate_with_adaption()
    print(
        f"  model={evaluation.model}  total={evaluation.total}  reviewed={evaluation.reviewed}  "
        f"agrees={evaluation.agrees}  disagrees={evaluation.disagrees}  errors={evaluation.errors}"
    )
    results_by_id = {r.observation_id: r for r in summary.results}
    for review in evaluation.reviews:
        r = results_by_id.get(review.observation_id)
        name = Path(r.path).name if r else review.observation_id
        if review.error:
            print(f"  {name:24} ERROR: {review.error}")
        else:
            mark = "agree" if review.agrees else "DISAGREE"
            print(
                f"  {name:24} ours={r.status:7} adaption={review.verdict:7} {mark:8} "
                f"({review.elapsed_ms:.0f} ms)  {review.reason}"
            )


if __name__ == "__main__":
    main()
