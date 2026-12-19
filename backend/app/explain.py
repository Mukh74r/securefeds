"""Plain-language explanations for analysis results.

This module turns the structured signals, evidence and rules into one short
paragraph a human can read. It does not change any decision; it only
describes it.
"""

from __future__ import annotations

from pathlib import Path

from .schemas import AdaptionReview, AnalysisResult, Cluster, Observation


def _basename(path: str) -> str:
    return Path(path).name


def build_explanation(
    result: AnalysisResult,
    observation: Observation | None = None,
    cluster: Cluster | None = None,
    review: AdaptionReview | None = None,
) -> str:
    """Build a plain-language paragraph explaining the result."""
    name = _basename(result.path)
    sentences: list[str] = []

    if result.status == "noise":
        sentences.append(f"{name} was rejected as noise, so no species label was assigned.")
        if result.reasons:
            sentences.append("Reasons: " + "; ".join(result.reasons) + ".")
        if result.noise:
            measurements = ", ".join(f"{key}={value}" for key, value in list(result.noise.items())[:6])
            sentences.append(f"Measurements: {measurements}.")
    elif result.status == "known":
        label = result.fused_label or result.predicted_label
        sentences.append(
            f"{name} was classified as the known species '{label}' "
            f"with fused confidence {result.fused_confidence:.2f}."
        )
        sentences.append(
            f"Signals: model confidence {result.confidence:.2f}, "
            f"entropy {result.entropy:.2f}, "
            f"novelty score {result.novelty_score:.2f}."
        )
        if result.reference_similarity is not None:
            sentences.append(
                f"Similarity to the nearest known example: {result.reference_similarity:.2f}."
            )
    else:
        sentences.append(f"{name} does not match any known species, so it is marked unknown.")
        if result.suggested_label:
            sentences.append(
                f"Best weak candidate: '{result.suggested_label}' "
                f"(fused confidence {result.fused_confidence:.2f})."
            )
        if result.reasons:
            sentences.append("Why: " + "; ".join(result.reasons) + ".")

    if result.present_modalities:
        sentences.append("Evidence used: " + ", ".join(result.present_modalities) + ".")
    if result.missing_modalities:
        sentences.append("Missing modalities: " + ", ".join(result.missing_modalities) + ".")
    if result.fallback_used:
        sentences.append("A modality was missing, so confidence was scaled down (fallback).")
    if result.fusion_mode and result.fusion_mode != "none":
        sentences.append(f"Fusion mode: {result.fusion_mode}.")

    if result.cluster_id:
        if cluster is not None:
            sentences.append(
                f"It was grouped with {cluster.size - 1} similar unknown observation(s) "
                f"in cluster '{cluster.id}' (coherence {cluster.coherence:.2f})."
            )
        else:
            sentences.append(f"It belongs to cluster '{result.cluster_id}'.")

    if review is not None:
        if review.error:
            sentences.append(f"Adaption reviewer could not respond ({review.error}).")
        else:
            agree_word = "agrees" if review.agrees else "disagrees"
            sentences.append(f"Adaption reviewer verdict: {review.verdict} ({agree_word}). {review.reason}".strip())

    return " ".join(sentence for sentence in sentences if sentence)
