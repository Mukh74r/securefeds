"""Run the Ghost Population bonus mission analysis offline.

Usage:
    .venv/bin/python scripts/ghost_population.py

Reads the six CSV files under data/ghost_population and writes all outputs
(probability table, trends, regional summary, bias table, field plan, summary
JSON and a Markdown report) to data/ghost_population/outputs.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import settings  # noqa: E402
from backend.app.ghost import service as ghost_service  # noqa: E402


def main() -> None:
    result = ghost_service.compute(force=True)
    s = result["summary"]
    v = result["validation"]
    p = v["posterior"]
    n = v["naive"]
    g = v["genuine_loss_detection"]

    print("=== THE GHOST POPULATION — analysis complete ===")
    print(f"Sites: {s['sites_total']} ({s['cal_sites']} CAL, {s['blind_sites']} BLIND)")
    print(f"Species: {s['species']} | Waves: {', '.join(s['waves'])}")
    print()
    print("Validation on CAL sites (5-fold, grouped by site):")
    print(f"  Bias-corrected: AUC={p['auc']} Brier={p['brier']} logloss={p['log_loss']}")
    print(f"  Naive baseline: AUC={n['auc']} Brier={n['brier']} logloss={n['log_loss']}")
    print(f"  Loss detection @0.5: precision={g['precision']} recall={g['recall']} "
          f"(naive precision={g['naive_precision']} recall={g['naive_recall']})")
    print()
    print("BLIND sites (no hidden labels used):")
    print(f"  Genuine loss candidates: {s['genuine_losses_blind']}")
    print(f"  Misleading declines: {s['misleading_declines_blind']}")
    print(f"  Hidden losses: {s['hidden_losses_blind']}")
    print(f"  Corrected occupancy W0={s['blind_occ_w0']} -> W3={s['blind_occ_w3']} "
          f"(change {s['corrected_change_blind']})")
    print(f"  Raw detection change: {s['raw_detection_change_pct']}% | "
          f"Effort change: {s['effort_change_pct']}%")
    print()
    print(f"Top priority region: {s['top_priority_region']}")
    print()
    print("Regional priorities (BLIND):")
    for r in result["regions"]:
        print(f"  {r['priority_rank']}. {r['region']}: score={r['priority_score']} "
              f"change={r['occ_change']} [{r['occ_change_ci_low']}, {r['occ_change_ci_high']}] "
              f"losses={r['genuine_losses']} misleading={r['misleading_declines']}")
    print()
    fp = result["field_plan"]
    print(f"Field plan: {fp['n_sites']} sites, cost {fp['budget_used']}/{fp['budget']} "
          f"(remaining {fp['remaining']}), per region {fp['sites_per_region']}")
    for row in fp["selected"]:
        targets = ", ".join(f"{t['species_id']}({t['loss_probability']})" for t in row["targets"])
        print(f"  {row['site_id']} [{row['region']}] cost={row['audit_cost']} "
              f"value={row['priority_value']} targets={targets}")
    print()
    print("Outputs:")
    for key, path in result["outputs"].items():
        print(f"  {key}: {path}")
    print()
    print("Outputs folder:", settings.ghost_outputs_dir)


if __name__ == "__main__":
    main()
