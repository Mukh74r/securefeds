"""Evidence fusion across audio, image and metadata.

One observation can give two kinds of evidence:

1. Content evidence: the audio or image model. We ask how well the content
   matches the known examples of a species (cosine similarity), or use the
   model label and its confidence when there is no match.
2. Metadata evidence: the field record label (species column), or a weaker
   context hint from labelled observations at the same site or habitat.

The sources are weighted and combined into one confidence for the best
candidate species. If one modality is missing (no metadata, or content
rejected by the noise gate / unreadable), the remaining modality still works
as a fallback. Fallback confidence is scaled down. The noise gate always
wins: a rejected signal stays ``noise``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..config import settings
from ..schemas import EvidenceItem, FeatureRecord, Observation
from .novelty import NoveltyResult, Reference, _unit, nearest_reference


@dataclass
class ContextExample:
    """Metadata of a labelled observation, used as a context hint."""

    observation_id: str
    species: str
    source_type: str
    site: str | None = None
    habitat: str | None = None


@dataclass
class FusionResult:
    status: str
    fused_label: str | None
    suggested_label: str | None
    fused_confidence: float
    mode: str
    fallback_used: bool
    present_modalities: list[str] = field(default_factory=list)
    missing_modalities: list[str] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


def _similarity_support(similarity: float) -> float:
    """Map a cosine similarity to a 0..1 support score.

    Similarity 1.0 gives 1.0. At the known-species distance limit the score is
    0.5. Two times that distance (or more) gives 0.0.
    """
    limit = max(settings.known_max_distance, 1e-6)
    low = 1.0 - 2.0 * limit
    return float(np.clip((similarity - low) / (2.0 * limit), 0.0, 1.0))


def _content_support(
    species: str,
    feature: FeatureRecord,
    references: list[Reference],
    top_label: str | None,
    top_confidence: float,
) -> tuple[float, str]:
    """How much the model content supports one species label."""
    refs = [r for r in references if r.species == species and r.observation_id != feature.observation_id]
    if refs:
        query = _unit(feature.embedding)
        best = max(float(np.dot(query, r.embedding)) for r in refs)
        support = _similarity_support(best)
        return support, f"content similarity to known '{species}' examples is {best:.3f}"
    if top_label is not None and top_label.lower() == species:
        return float(top_confidence), f"model top label is '{top_label}' ({top_confidence:.3f})"
    return 0.0, f"content does not match known '{species}' examples"


def _best_context(observation: Observation, context: list[ContextExample]) -> tuple[str, float, str] | None:
    """Find the labelled species with the closest site/habitat to this observation."""
    site = (observation.meta.site or "").strip().lower()
    habitat = (observation.meta.habitat or "").strip().lower()
    if not site and not habitat:
        return None
    matches: dict[str, dict] = {}
    for example in context:
        if example.observation_id == observation.id or not example.species:
            continue
        ex_site = (example.site or "").strip().lower()
        ex_habitat = (example.habitat or "").strip().lower()
        site_match = bool(site and ex_site and site == ex_site)
        habitat_match = bool(habitat and ex_habitat and habitat == ex_habitat)
        if not (site_match or habitat_match):
            continue
        level = 1.0 if (site_match and habitat_match) else 0.5
        same_type = example.source_type == observation.source_type
        entry = matches.setdefault(
            example.species,
            {"level": 0.0, "same_type": False, "count": 0, "site": False, "habitat": False},
        )
        entry["level"] = max(entry["level"], level)
        entry["same_type"] = entry["same_type"] or same_type
        entry["site"] = entry["site"] or site_match
        entry["habitat"] = entry["habitat"] or habitat_match
        entry["count"] += 1
    if not matches:
        return None
    species, entry = sorted(
        matches.items(),
        key=lambda item: (-item[1]["level"], -int(item[1]["same_type"]), item[0]),
    )[0]
    where = []
    if entry["site"]:
        where.append("same site")
    if entry["habitat"]:
        where.append("same habitat")
    places = " and ".join(where)
    detail = (
        f"{places} as {entry['count']} labelled '{species}' example(s), "
        f"used as a weak context hint"
    )
    return species, float(entry["level"]), detail


def fuse(
    observation: Observation,
    feature: FeatureRecord | None,
    novelty: NoveltyResult | None,
    references: list[Reference],
    context: list[ContextExample],
    content_note: str | None = None,
) -> FusionResult:
    """Combine content and metadata evidence for one observation."""
    source = observation.source_type
    noise_flags = list(feature.noise_flags) if feature is not None else []
    is_noise = bool(noise_flags)
    usable_content = feature is not None and not is_noise and bool(feature.top_k)
    top = feature.top_k[0] if usable_content and feature.top_k else None
    top_label = top.label if top else None
    top_confidence = float(top.confidence) if top else 0.0

    evidence: list[EvidenceItem] = []
    content_candidates: set[str] = set()
    reference_species: str | None = None
    reference_similarity: float | None = None

    w_content = settings.fusion_weight_content if usable_content else 0.0
    if usable_content and feature is not None:
        nearest_sim, reference_species = nearest_reference(feature, references)
        reference_similarity = nearest_sim
        if reference_species is not None and nearest_sim is not None:
            reference_detail = f"nearest known species in content is '{reference_species}' (similarity {nearest_sim:.3f})"
            if (1.0 - nearest_sim) <= settings.known_max_distance:
                content_candidates.add(reference_species)
        else:
            reference_detail = "no known-species reference examples for this source type"
        if top_label is not None:
            content_candidates.add(top_label)
        evidence.append(
            EvidenceItem(
                source=source,
                kind="model",
                label=top_label,
                score=round(top_confidence, 4),
                weight=round(w_content, 4),
                detail=f"model top label '{top_label}' (confidence {top_confidence:.3f}); {reference_detail}",
            )
        )

    # Metadata: a direct field label is strong evidence; site/habitat context is weak.
    metadata_candidates: dict[str, tuple[float, str]] = {}
    metadata_present = False
    direct_label = observation.meta.species
    w_metadata = 0.0
    if direct_label:
        metadata_present = True
        w_metadata = settings.fusion_weight_metadata
        metadata_candidates[direct_label] = (1.0, "label")
        evidence.append(
            EvidenceItem(
                source="metadata",
                kind="label",
                label=direct_label,
                score=1.0,
                weight=round(w_metadata, 4),
                detail=f"field record label is '{direct_label}'",
            )
        )
    else:
        context_match = _best_context(observation, context)
        if context_match is not None:
            species, level, detail = context_match
            metadata_present = True
            w_metadata = settings.fusion_weight_metadata
            score = settings.fusion_context_scale * level
            metadata_candidates[species] = (score, "context")
            evidence.append(
                EvidenceItem(
                    source="metadata",
                    kind="context",
                    label=species,
                    score=round(score, 4),
                    weight=round(w_metadata, 4),
                    detail=detail,
                )
            )

    if usable_content and metadata_present:
        mode = "full"
    elif usable_content:
        mode = "content_only"
    elif metadata_present:
        mode = "metadata_only"
    else:
        mode = "none"

    present = ([source] if usable_content else []) + (["metadata"] if metadata_present else [])
    missing = ([source] if not usable_content else []) + (["metadata"] if not metadata_present else [])

    reasons: list[str] = []
    if content_note:
        reasons.append(content_note)
    if usable_content and novelty is not None:
        if novelty.status == "known":
            reasons.append(f"content model looks sure ({novelty.reasons[0]})")
        else:
            reasons.append(f"content model is not sure ({novelty.reasons[0]})")
    if reference_species is not None and reference_similarity is not None and usable_content:
        reasons.append(
            f"nearest known species in content is '{reference_species}' "
            f"(cosine similarity {reference_similarity:.3f})"
        )
    if direct_label:
        reasons.append(f"metadata label '{direct_label}' supports species identification")
    elif metadata_present and evidence:
        last = evidence[-1]
        reasons.append(f"metadata suggests '{last.label}': {last.detail}")
    if is_noise:
        reasons.append("content was rejected by the noise gate, so the observation stays noise")
    if mode != "full":
        if mode == "none":
            reasons.append("no usable modality: content and metadata are both missing")
        else:
            reasons.append(
                f"fallback: {', '.join(missing)} missing, using {', '.join(present)} only "
                f"(confidence multiplied by {settings.fusion_fallback_scale})"
            )

    candidates: dict[str, tuple[float, float, float]] = {}
    total_weight = w_content + w_metadata
    if total_weight > 0:
        labels = set(content_candidates) | set(metadata_candidates)
        for label in labels:
            if usable_content and feature is not None:
                content_score, _ = _content_support(label, feature, references, top_label, top_confidence)
            else:
                content_score = 0.0
            metadata_score = metadata_candidates.get(label, (0.0, ""))[0] if metadata_present else 0.0
            confidence = (w_content * content_score + w_metadata * metadata_score) / total_weight
            if mode != "full":
                confidence *= settings.fusion_fallback_scale
            candidates[label] = (float(confidence), float(content_score), float(metadata_score))

    best_label: str | None = None
    best_confidence = 0.0
    if candidates:
        best_label = sorted(
            candidates.items(),
            key=lambda item: (-item[1][0], -item[1][2], -item[1][1], item[0]),
        )[0][0]
        best_confidence = candidates[best_label][0]
        # Conflicting strong metadata label lowers the fused confidence.
        if (
            mode == "full"
            and direct_label
            and best_label != direct_label
            and candidates.get(direct_label, (0.0, 0.0, 0.0))[0] > 0
        ):
            best_confidence *= settings.fusion_conflict_penalty
            reasons.append(
                f"metadata label '{direct_label}' conflicts with content candidate "
                f"'{best_label}', so confidence is multiplied by {settings.fusion_conflict_penalty}"
            )

    best_confidence = round(float(min(1.0, max(0.0, best_confidence))), 4)

    if is_noise:
        status = "noise"
        fused_label = None
        suggested_label = None
        reasons.append(f"noise gate fired: {'; '.join(noise_flags)}")
    elif best_label is not None and best_confidence >= settings.fusion_min_confidence:
        status = "known"
        fused_label = best_label
        suggested_label = best_label
        reasons.append(
            f"fused confidence {best_confidence:.3f} for '{best_label}' from "
            f"{' + '.join(present) if present else 'no modality'} (threshold {settings.fusion_min_confidence})"
        )
    else:
        status = "unknown"
        fused_label = None
        suggested_label = best_label if best_confidence > 0 else None
        if best_label is not None:
            reasons.append(
                f"best candidate '{best_label}' has fused confidence {best_confidence:.3f}, "
                f"below the {settings.fusion_min_confidence} threshold, so the observation is unknown"
            )
        else:
            reasons.append("no candidate species from any modality, so the observation is unknown")

    return FusionResult(
        status=status,
        fused_label=fused_label,
        suggested_label=suggested_label,
        fused_confidence=best_confidence,
        mode=mode,
        fallback_used=mode != "full",
        present_modalities=present,
        missing_modalities=missing,
        evidence=evidence,
        reasons=reasons,
    )
