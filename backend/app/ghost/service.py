"""Service layer for the Ghost Population bonus mission.

The heavy analysis is cached in memory. All processing is local and offline:
it reads the six CSV files, fits the occupancy model and writes CSV/JSON/MD
outputs under ``data/ghost_population/outputs``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..config import settings
from .datasets import load_ghost_datasets
from .model import GhostOccupancyModel, PredictionResult

_CACHE: dict[str, Any] | None = None

PROB_COLUMNS = [
    "site_id", "region", "split", "species_id", "guild", "conservation_weight",
    "wave", "posterior_occupancy", "posterior_sd", "posterior_ci_low",
    "posterior_ci_high", "prior_occupancy", "loss_probability",
    "loss_ci_low", "loss_ci_high", "n_surveys", "n_detections",
    "effort_minutes", "naive_presence", "reference_occ",
]


def _py(value: Any) -> Any:
    """Convert numpy/pandas scalars to plain JSON-safe Python values."""
    if value is None:
        return None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if (math.isnan(f) or math.isinf(f)) else f
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    if pd.isna(value) is True:  # type: ignore[comparison-overlap]
        return None
    return value


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [_py(rec) for rec in df.to_dict(orient="records")]


def _write_outputs(result: PredictionResult, quality: dict,
                   summary: dict, validation: dict, regions: list[dict],
                   bias_table: list[dict], field_plan: dict,
                   top_losses: list[dict], top_misleading: list[dict],
                   top_hidden: list[dict], report: str) -> dict[str, str]:
    out_dir = settings.ghost_outputs_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    prob_out = result.probabilities[PROB_COLUMNS].copy()
    p = out_dir / "occupancy_probabilities.csv"
    prob_out.to_csv(p, index=False)
    paths["probabilities"] = str(p)

    p = out_dir / "site_species_trends.csv"
    result.trends.to_csv(p, index=False)
    paths["trends"] = str(p)

    p = out_dir / "regional_summary.csv"
    pd.DataFrame(regions).to_csv(p, index=False)
    paths["regional_summary"] = str(p)

    p = out_dir / "sampling_bias_by_wave.csv"
    pd.DataFrame(bias_table).to_csv(p, index=False)
    paths["bias_by_wave"] = str(p)

    plan_rows = []
    for row in field_plan.get("selected", []):
        plan_rows.append({
            "site_id": row["site_id"],
            "region": row["region"],
            "audit_cost": row["audit_cost"],
            "priority_value": row["priority_value"],
            "expected_conservation_loss": row["expected_conservation_loss"],
            "loss_uncertainty": row["loss_uncertainty"],
            "targets": "; ".join(
                f"{t['species_id']}:{t['loss_probability']}" for t in row["targets"]
            ),
        })
    p = out_dir / "field_verification_plan.csv"
    pd.DataFrame(plan_rows).to_csv(p, index=False)
    paths["field_verification_plan"] = str(p)

    summary_payload = {
        "summary": summary,
        "quality": quality,
        "validation": validation,
        "by_wave": result.bias_table,
        "regions": regions,
        "field_plan": field_plan,
        "top_genuine_losses": top_losses,
        "top_misleading_declines": top_misleading,
        "top_hidden_losses": top_hidden,
        "outputs": paths,
    }
    p = out_dir / "summary.json"
    p.write_text(json.dumps(_py(summary_payload), indent=2), encoding="utf-8")
    paths["summary"] = str(p)

    p = out_dir / "ghost_report.md"
    p.write_text(report, encoding="utf-8")
    paths["report"] = str(p)
    return paths


def _trend_record(row: pd.Series) -> dict[str, Any]:
    keys = [
        "site_id", "region", "split", "species_id", "guild",
        "conservation_weight", "occ_w0", "occ_w1", "occ_w2", "occ_w3",
        "occ_change_w3_w0", "occ_change_ci_low", "occ_change_ci_high",
        "loss_prob", "loss_ci_low", "loss_ci_high", "loss_sd",
        "naive_presence_w0", "naive_presence_w3", "naive_count_w0",
        "naive_count_w3", "naive_count_change", "apparent_decline",
        "genuine_loss", "misleading_decline", "hidden_loss",
        "expected_conservation_loss", "loss_uncertainty", "priority_value",
        "reference_occ_w0", "reference_occ_w3",
    ]
    return {k: _py(row.get(k)) for k in keys}


def _render_report(summary: dict, quality: dict, validation: dict,
                   bias_table: list[dict], regions: list[dict],
                   top_losses: list[dict], top_misleading: list[dict],
                   field_plan: dict) -> str:
    lines: list[str] = []
    lines.append("# The Ghost Population — Sampling-Bias Correction & Ecological Intelligence")
    lines.append("")
    lines.append("Mission directive: **Discover what is truly disappearing, not merely what is no longer being detected.**")
    lines.append("")
    lines.append("## 1. What we did")
    lines.append("")
    lines.append("- Cleaned the six supplementary CSV files and removed duplicate, mixed-case and impossible values.")
    lines.append("- Used only CAL sites (sites in `reference_occupancy.csv`) to fit and validate the model.")
    lines.append("- Treated BLIND sites as unlabelled and inferred their occupancy from survey data only.")
    lines.append("- Corrected for imperfect detection and false positives that depend on effort, weather, modality, firmware, time of day and species detectability.")
    lines.append("- Modelled occupancy as four connected periods (W0 to W3), including extinction and colonisation.")
    lines.append("- Estimated uncertainty with parameter draws from the fitted model.")
    lines.append("- Optimised field verification with exact dynamic programming under the 30-unit budget and at least two sites per region.")
    lines.append("")
    lines.append("## 2. Data quality fixes")
    lines.append("")
    for k, v in quality.get("fixes", {}).items():
        lines.append(f"- {k.replace('_', ' ')}: **{v}**")
    lines.append("")
    cov = quality.get("coverage", {})
    lines.append(
        f"Sites: {cov.get('sites_total')} ({cov.get('cal_sites')} CAL, {cov.get('blind_sites')} BLIND). "
        f"Species: {cov.get('species')}. Waves: {', '.join(cov.get('waves', []))}. "
        f"Site-species-wave units: {cov.get('site_species_wave_units')}."
    )
    lines.append("")
    lines.append("## 3. Model validation on CAL sites")
    lines.append("")
    p = validation.get("posterior", {})
    n = validation.get("naive", {})
    lines.append(
        f"5-fold cross-validation grouped by CAL site ({validation.get('n_units')} held-out units)."
    )
    lines.append("")
    lines.append("| Metric | Bias-corrected model | Naive detections |")
    lines.append("|---|---|---|")
    lines.append(f"| AUC | {p.get('auc')} | {n.get('auc')} |")
    lines.append(f"| Brier score (lower is better) | {p.get('brier')} | {n.get('brier')} |")
    lines.append(f"| Log loss (lower is better) | {p.get('log_loss')} | {n.get('log_loss')} |")
    lines.append(f"| Mean predicted | {p.get('mean_predicted')} | {n.get('mean_predicted')} |")
    lines.append(f"| Mean observed | {p.get('mean_observed')} | {n.get('mean_observed')} |")
    lines.append("")
    gld = validation.get("genuine_loss_detection", {})
    lines.append(
        f"Local loss detection at probability >= {gld.get('threshold')}: "
        f"true losses = {gld.get('true_losses')}, predicted = {gld.get('predicted_losses')}, "
        f"precision = {gld.get('precision')}, recall = {gld.get('recall')}, F1 = {gld.get('f1')}. "
        f"Naive detections get precision = {gld.get('naive_precision')} and recall = {gld.get('naive_recall')}."
    )
    lines.append("")
    lines.append("| Wave | True occupancy (CAL) | Corrected occupancy (CAL) | Naive presence rate |")
    lines.append("|---|---|---|---|")
    for row in validation.get("by_wave", []):
        lines.append(
            f"| {row['wave']} | {row['true_occupancy']} | {row['corrected_occupancy']} | {row['naive_presence_rate']} |"
        )
    lines.append("")
    lines.append("## 4. Sampling bias: naive trends vs corrected trends")
    lines.append("")
    lines.append("| Wave | Raw detections | Active minutes | Detections per 100 min | F2 share | Naive presence | Corrected occupancy (BLIND) |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in bias_table:
        lines.append(
            f"| {row['wave']} | {row['raw_detections']} | {row['active_minutes_total']} | "
            f"{row['detections_per_100_active_minutes']} | {row['firmware_f2_share']} | "
            f"{row['naive_site_species_presence_rate']} | {row['corrected_occupancy_blind']} |"
        )
    lines.append("")
    sb = summary
    lines.append(
        f"From W0 to W3 raw detections changed by {sb.get('raw_detection_change_pct')}%, "
        f"while active survey effort changed by {sb.get('effort_change_pct')}% and firmware changed from F1 to F2 on many sites. "
        f"The bias-corrected occupancy change on BLIND sites is {sb.get('corrected_change_blind')} "
        f"(from {sb.get('blind_occ_w0')} to {sb.get('blind_occ_w3')})."
    )
    lines.append("")
    lines.append("## 5. Regional priorities (BLIND sites, independent of hidden labels)")
    lines.append("")
    lines.append("| Rank | Region | Occupancy W0 | Occupancy W3 | Change (90% interval) | Expected conservation loss | Uncertainty | Priority score | Genuine losses | Misleading declines | Hidden losses |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in regions:
        ci = f"{r['occ_change']} [{r['occ_change_ci_low']}, {r['occ_change_ci_high']}]"
        lines.append(
            f"| {r['priority_rank']} | {r['region']} | {r['mean_occ_w0']} | {r['mean_occ_w3']} | {ci} | "
            f"{r['expected_conservation_loss']} | {r['loss_uncertainty']} | {r['priority_score']} | "
            f"{r['genuine_losses']} | {r['misleading_declines']} | {r['hidden_losses']} |"
        )
    lines.append("")
    lines.append(
        "Priority score = expected conservation-weighted loss + 0.5 x loss uncertainty. "
        "Conservation weights come from `species.csv` (1 to 4)."
    )
    lines.append("")
    lines.append("## 6. Genuine local losses (top BLIND candidates)")
    lines.append("")
    lines.append("| Site | Region | Species | Weight | P(loss) | Occupancy W0 | Occupancy W3 | Naive W0 -> W3 |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in top_losses[:20]:
        lines.append(
            f"| {row['site_id']} | {row['region']} | {row['species_id']} | {row['conservation_weight']} | "
            f"{row['loss_prob']} | {row['occ_w0']} | {row['occ_w3']} | "
            f"{row['naive_presence_w0']} -> {row['naive_presence_w3']} |"
        )
    lines.append("")
    lines.append(
        f"Total genuine loss candidates on BLIND sites: **{sb.get('genuine_losses_blind')}**. "
        f"Hidden losses (naive detections did not show a disappearance): **{sb.get('hidden_losses_blind')}**."
    )
    lines.append("")
    lines.append("## 7. Misleading declines (apparent loss caused by sampling bias)")
    lines.append("")
    lines.append("| Site | Region | Species | P(loss) | Occupancy W3 | Naive count W0 -> W3 | Corrected change |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in top_misleading[:15]:
        lines.append(
            f"| {row['site_id']} | {row['region']} | {row['species_id']} | {row['loss_prob']} | "
            f"{row['occ_w3']} | {row['naive_count_w0']} -> {row['naive_count_w3']} | {row['occ_change_w3_w0']} |"
        )
    lines.append("")
    lines.append(
        f"Total misleading declines on BLIND sites: **{sb.get('misleading_declines_blind')}**. "
        "These look like local disappearances in raw detections, but the corrected model finds the species is still likely present."
    )
    lines.append("")
    lines.append("## 8. Field verification plan")
    lines.append("")
    lines.append(
        f"Budget: {field_plan['budget']} units. Used: {field_plan['budget_used']} units "
        f"({field_plan['n_sites']} BLIND sites). Remaining: {field_plan['remaining']}. "
        f"At least {field_plan['min_per_region']} sites per region: {field_plan['sites_per_region']}."
    )
    lines.append("")
    lines.append("| Site | Region | Cost | Priority value | Top targets |")
    lines.append("|---|---|---|---|---|")
    for row in field_plan["selected"]:
        targets = ", ".join(f"{t['species_id']} ({t['loss_probability']})" for t in row["targets"])
        lines.append(
            f"| {row['site_id']} | {row['region']} | {row['audit_cost']} | {row['priority_value']} | {targets} |"
        )
    lines.append("")
    lines.append("## 9. Reproduce offline")
    lines.append("")
    lines.append("```bash")
    lines.append(".venv/bin/python scripts/ghost_population.py")
    lines.append("```")
    lines.append("")
    lines.append("The script writes all outputs to `data/ghost_population/outputs/`. No network access is needed.")
    lines.append("")
    return "\n".join(lines)


def compute(force: bool = False) -> dict[str, Any]:
    global _CACHE
    if _CACHE is not None and not force:
        return _CACHE
    data = load_ghost_datasets(settings.ghost_dir)
    model = GhostOccupancyModel(data)
    result = model.predict_all(n_draws=settings.ghost_draws, seed=42)
    trends = result.trends
    blind = trends[trends["split"] == "BLIND"]
    prob = result.probabilities
    p_blind = prob[prob["split"] == "BLIND"]

    bias = result.bias_table
    w0, w3 = bias[0], bias[-1]
    raw_change = (w3["raw_detections"] - w0["raw_detections"]) / w0["raw_detections"] * 100 if w0["raw_detections"] else 0.0
    effort_change = (w3["active_minutes_total"] - w0["active_minutes_total"]) / w0["active_minutes_total"] * 100 if w0["active_minutes_total"] else 0.0
    blind_occ_w0 = float(blind["occ_w0"].mean())
    blind_occ_w3 = float(blind["occ_w3"].mean())
    corrected_change = blind_occ_w3 - blind_occ_w0
    top_region = result.regions[0]["region"] if result.regions else None

    summary = {
        "mission": "The Ghost Population — Sampling-Bias Correction & Ecological Intelligence",
        "scope_note": "CAL sites are used for labelled development and validation. BLIND sites are inferred without hidden labels.",
        "sites_total": int(data.sites["site_id"].nunique()),
        "cal_sites": int(data.sites["is_cal"].sum()),
        "blind_sites": int((~data.sites["is_cal"]).sum()),
        "species": int(data.species["species_id"].nunique()),
        "waves": ["W0", "W1", "W2", "W3"],
        "genuine_losses_blind": int(blind["genuine_loss"].sum()),
        "misleading_declines_blind": int(blind["misleading_decline"].sum()),
        "hidden_losses_blind": int(blind["hidden_loss"].sum()),
        "apparent_declines_blind": int(blind["apparent_decline"].sum()),
        "genuine_losses_all": int(trends["genuine_loss"].sum()),
        "misleading_declines_all": int(trends["misleading_decline"].sum()),
        "blind_occ_w0": round(blind_occ_w0, 4),
        "blind_occ_w3": round(blind_occ_w3, 4),
        "corrected_change_blind": round(corrected_change, 4),
        "raw_detection_change_pct": round(raw_change, 2),
        "effort_change_pct": round(effort_change, 2),
        "top_priority_region": top_region,
        "field_plan_budget": result.field_plan["budget"],
        "field_plan_used": result.field_plan["budget_used"],
        "field_plan_sites": result.field_plan["n_sites"],
        "validation_auc": result.validation["posterior"]["auc"],
        "validation_brier": result.validation["posterior"]["brier"],
        "validation_loss_precision": result.validation["genuine_loss_detection"]["precision"],
        "validation_loss_recall": result.validation["genuine_loss_detection"]["recall"],
        "n_draws": result.n_draws,
    }

    top_losses = [
        _trend_record(row)
        for _, row in blind[blind["genuine_loss"]]
        .sort_values(["conservation_weight", "loss_prob"], ascending=[False, False])
        .head(30).iterrows()
    ]
    top_misleading = [
        _trend_record(row)
        for _, row in blind[blind["misleading_decline"]]
        .sort_values(["naive_count_change", "conservation_weight"], ascending=[True, False])
        .head(20).iterrows()
    ]
    top_hidden = [
        _trend_record(row)
        for _, row in blind[blind["hidden_loss"]]
        .sort_values(["conservation_weight", "loss_prob"], ascending=[False, False])
        .head(20).iterrows()
    ]

    report = _render_report(
        summary, data.quality, result.validation, result.bias_table,
        result.regions, top_losses, top_misleading, result.field_plan,
    )
    outputs = _write_outputs(
        result, data.quality, summary, result.validation, result.regions,
        result.bias_table, result.field_plan, top_losses, top_misleading,
        top_hidden, report,
    )
    summary["outputs"] = outputs
    _CACHE = {
        "summary": summary,
        "quality": data.quality,
        "validation": result.validation,
        "by_wave": result.bias_table,
        "regions": result.regions,
        "field_plan": result.field_plan,
        "top_genuine_losses": top_losses,
        "top_misleading_declines": top_misleading,
        "top_hidden_losses": top_hidden,
        "report": report,
        "outputs": outputs,
        "probabilities": result.probabilities,
        "trends": result.trends,
    }
    return _CACHE


def analyze() -> dict[str, Any]:
    """Recompute from disk and return the overview."""
    return overview(force=True)


def _load_saved_overview() -> dict[str, Any] | None:
    """Read the last analysis from disk so the dashboard loads without recomputing."""
    out_dir = settings.ghost_outputs_dir
    summary_file = out_dir / "summary.json"
    report_file = out_dir / "ghost_report.md"
    if not summary_file.is_file() or not report_file.is_file():
        return None
    try:
        payload = json.loads(summary_file.read_text(encoding="utf-8"))
        report = report_file.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    summary = payload.get("summary")
    if not isinstance(summary, dict):
        return None
    summary.setdefault("outputs", payload.get("outputs", {}))
    payload["report"] = report
    return _py(payload)


def overview(force: bool = False) -> dict[str, Any]:
    if not force and _CACHE is None:
        saved = _load_saved_overview()
        if saved is not None:
            return saved
    cache = compute(force=force)
    return _py({k: v for k, v in cache.items()
                if k not in ("probabilities", "trends")})


def probabilities(site_id: str | None = None, species_id: str | None = None,
                  wave: str | None = None, split: str | None = None) -> list[dict]:
    df = compute()["probabilities"][PROB_COLUMNS].copy()
    if site_id:
        df = df[df["site_id"] == site_id.strip().upper()]
    if species_id:
        df = df[df["species_id"] == species_id.strip().upper()]
    if wave:
        df = df[df["wave"] == wave.strip().upper()]
    if split:
        df = df[df["split"] == split.strip().upper()]
    return records(df)


def trends(site_id: str | None = None, region: str | None = None,
           split: str | None = None) -> list[dict]:
    df = compute()["trends"]
    if site_id:
        df = df[df["site_id"] == site_id.strip().upper()]
    if region:
        df = df[df["region"] == region.strip().upper()]
    if split:
        df = df[df["split"] == split.strip().upper()]
    return records(df)


def regional_summary() -> list[dict]:
    return _py(compute()["regions"])


def field_plan() -> dict:
    return _py(compute()["field_plan"])


def report_text() -> str:
    return compute()["report"]


def output_paths() -> dict:
    return compute()["outputs"]
