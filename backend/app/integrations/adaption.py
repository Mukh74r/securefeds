"""Adaption AI review of fused decisions.

The reviewer is an Adaption-hosted language model. We send it the evidence
and the decision rules for one observation (without our final status), and
ask it for its own verdict: known, unknown or noise. Then we compare its
verdict with ours. This gives an independent second opinion on every result.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from ..config import settings
from ..schemas import AdaptionReview, AnalysisResult


def system_prompt() -> str:
    return (
        "You are an ecology reviewer. You check how a biodiversity monitoring "
        "system classifies one observation: 'known' (belongs to a known species), "
        "'unknown' (does not match a known species) or 'noise' (no usable signal).\n"
        "Use only the evidence and these rules:\n"
        "1. If the noise gate rejected the content, the status is 'noise'. Metadata "
        "never overrides a noise rejection.\n"
        "2. Otherwise the status is 'known' only when the fused confidence is at "
        f"least {settings.fusion_min_confidence} and a fused species label exists. "
        "If the fused confidence is below that limit, the status is 'unknown'.\n"
        "3. Content similarity below "
        f"{1 - settings.known_max_distance:.3f} to a known example is too far to support that species.\n"
        "4. A metadata label without content support gives a low fused confidence. "
        "A metadata site/habitat hint is weak evidence only.\n"
        "5. A missing modality lowers confidence (fallback).\n"
        "Do not use outside knowledge about species. Answer with JSON only, no other "
        "text, in this exact shape: {\"status\": \"known|unknown|noise\", "
        "\"reason\": \"one short sentence\"}. Write the reason in simple English, "
        "at most 20 words."
    )


def is_configured() -> bool:
    return bool(settings.adaption_api_key)


def make_client():
    from adaption import Adaption

    return Adaption(
        api_key=settings.adaption_api_key,
        timeout=settings.adaption_timeout,
        max_retries=1,
    )


def build_evidence_text(result: AnalysisResult) -> str:
    """Plain-text evidence for one observation. The final status is left out."""
    name = os.path.basename(result.path)
    content_evidence = [e for e in result.evidence if e.kind == "model"]
    noise_rejected = bool(result.noise) and not content_evidence
    lines = [
        f"Observation file: {name}",
        f"Source type: {result.source_type}",
        f"Noise gate rejected content: {'yes' if noise_rejected else 'no'}",
    ]
    if result.noise:
        lines.append(f"Noise measurements: {json.dumps(result.noise, sort_keys=True)}")
    if result.predicted_label is not None:
        lines.append(
            f"Model top label: {result.predicted_label} "
            f"(confidence {result.confidence:.3f}, entropy {result.entropy:.3f})"
        )
    if result.reference_similarity is not None:
        lines.append(f"Similarity to nearest known example: {result.reference_similarity:.3f}")
    lines.append(f"Novelty score: {result.novelty_score:.3f} (0 looks known, 1 looks new)")
    for item in result.evidence:
        lines.append(
            f"Evidence [{item.source}/{item.kind}] label={item.label} "
            f"score={item.score:.3f}: {item.detail}"
        )
    lines.append(f"Fusion mode: {result.fusion_mode}")
    lines.append(f"Fused confidence: {result.fused_confidence:.3f}")
    if result.suggested_label:
        lines.append(f"Best candidate species: {result.suggested_label}")
    lines.append(f"Available modalities: {', '.join(result.present_modalities) or 'none'}")
    if result.missing_modalities:
        lines.append(f"Missing modalities: {', '.join(result.missing_modalities)}")
    return "\n".join(lines)


def _parse_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("no JSON object in reviewer reply")
    data = json.loads(cleaned[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("reviewer reply is not a JSON object")
    return data


def review_result(result: AnalysisResult, client=None) -> AdaptionReview:
    """Ask the Adaption-hosted reviewer for its own verdict on one observation."""
    model = settings.adaption_model
    start = time.perf_counter()
    try:
        client = client or make_client()
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": build_evidence_text(result)},
            ],
            max_tokens=600,
            temperature=0.0,
        )
        text = response.choices[0].message.content or ""
        data = _parse_json(text)
        verdict = str(data.get("status", "")).strip().lower()
        if verdict not in {"known", "unknown", "noise"}:
            raise ValueError(f"reviewer gave an invalid status: {verdict!r}")
        reason = " ".join(str(data.get("reason", "")).split())[:300]
        return AdaptionReview(
            observation_id=result.observation_id,
            model=model,
            verdict=verdict,
            agrees=verdict == result.status,
            reason=reason,
            elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        )
    except Exception as exc:  # noqa: BLE001
        return AdaptionReview(
            observation_id=result.observation_id,
            model=model,
            error=str(exc)[:300],
            elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        )
