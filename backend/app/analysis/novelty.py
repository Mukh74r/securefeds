"""Open-set novelty detection.

Three signals decide whether an observation belongs to a known species:

1. Model confidence: top-1 softmax probability. Low confidence means the
   classifier does not recognise the signal.
2. Normalised entropy: 0 is one sure label, 1 is a totally flat distribution.
3. Reference distance: cosine distance between the observation embedding and
   the nearest labelled (known species) example of the same source type.

The novelty score blends these into one number from 0 (looks known) to 1
(looks new). An observation becomes "unknown" when any rule fires. It is
never forced into a species label it does not match.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import settings
from ..schemas import FeatureRecord


@dataclass
class Reference:
    observation_id: str
    species: str
    embedding: np.ndarray


@dataclass
class NoveltyResult:
    status: str
    predicted_label: str | None
    confidence: float
    entropy: float
    reference_similarity: float | None
    novelty_score: float
    reasons: list[str] = field(default_factory=list)


def _unit(vector: list[float] | np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr)) or 1.0
    return arr / norm


def nearest_reference(feature: FeatureRecord, references: list[Reference]) -> tuple[float | None, str | None]:
    """Return (best cosine similarity, species) against other known examples."""
    if not references:
        return None, None
    query = _unit(feature.embedding)
    best_sim, best_species = None, None
    for ref in references:
        if ref.observation_id == feature.observation_id:
            continue
        sim = float(np.dot(query, ref.embedding))
        if best_sim is None or sim > best_sim:
            best_sim, best_species = sim, ref.species
    return best_sim, best_species


def score_novelty(feature: FeatureRecord, references: list[Reference]) -> NoveltyResult:
    top = feature.top_k[0] if feature.top_k else None
    confidence = float(top.confidence) if top else 0.0
    label = top.label if top else None
    entropy = float(feature.entropy)
    sim, ref_species = nearest_reference(feature, references)

    reasons: list[str] = []
    flags: list[str] = []

    if confidence < settings.known_min_confidence:
        flags.append("low_confidence")
        reasons.append(f"low model confidence ({confidence:.3f} < {settings.known_min_confidence})")
    if entropy > settings.known_max_entropy:
        flags.append("high_entropy")
        reasons.append(f"flat label distribution (entropy {entropy:.3f} > {settings.known_max_entropy})")
    distance_term = None
    if sim is not None:
        distance = max(0.0, 1.0 - sim)
        distance_term = min(1.0, distance)
        if distance > settings.known_max_distance:
            flags.append("far_from_known")
            reasons.append(
                f"far from known '{ref_species}' examples (cosine similarity {sim:.3f} < "
                f"{1 - settings.known_max_distance:.3f})"
            )

    terms = [(1.0 - confidence, 0.5), (entropy, 0.25)]
    if distance_term is not None:
        terms.append((distance_term, 0.25))
    total_weight = sum(w for _, w in terms)
    novelty_score = sum(v * w for v, w in terms) / total_weight
    novelty_score = round(float(min(1.0, max(0.0, novelty_score))), 4)

    if novelty_score >= settings.novelty_threshold:
        flags.append("high_novelty_score")
        reasons.append(f"high novelty score ({novelty_score:.3f} >= {settings.novelty_threshold})")

    if flags:
        status = "unknown"
    else:
        status = "known"
        reasons.insert(0, f"confident prediction '{label}' ({confidence:.3f})")
        if sim is not None:
            reasons.append(f"close to known '{ref_species}' example (cosine similarity {sim:.3f})")

    return NoveltyResult(
        status=status,
        predicted_label=label,
        confidence=round(confidence, 4),
        entropy=round(entropy, 4),
        reference_similarity=round(sim, 4) if sim is not None else None,
        novelty_score=novelty_score,
        reasons=reasons,
    )
