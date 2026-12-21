"""Glue between the API, the ingestion pipeline, the models and the store."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .analysis.cluster import cluster_embeddings, coherence_of
from .analysis.fusion import ContextExample, fuse
from .explain import build_explanation
from .analysis.novelty import Reference, _unit, score_novelty
from .config import settings
from .ingest.pipeline import scan_directory
from .integrations import adaption
from .ml.audio_model import AudioClassifier
from .ml.features import extract_audio, extract_image, refresh_noise_flags
from .ml.image_model import ImageClassifier
from .schemas import (
    AdaptionReview,
    AnalysisResult,
    AnalysisSummary,
    Explanation,
    Cluster,
    ClusterMember,
    ExpertReview,
    EvaluationSummary,
    FeatureRecord,
    IngestResult,
    Observation,
    Prediction,
)
from .store import Store

_lock = threading.Lock()
_audio: AudioClassifier | None = None
_image: ImageClassifier | None = None


def get_store() -> Store:
    return Store()


def get_audio_model() -> AudioClassifier:
    global _audio
    with _lock:
        if _audio is None:
            _audio = AudioClassifier()
    return _audio


def get_image_model() -> ImageClassifier:
    global _image
    with _lock:
        if _image is None:
            _image = ImageClassifier()
    return _image


def ingest(directory: Path | None = None) -> IngestResult:
    directory = Path(directory) if directory else settings.samples_dir
    if not directory.exists():
        raise FileNotFoundError(f"directory not found: {directory}")
    result = scan_directory(directory)
    store = get_store()
    store.save_observations(result.observations)
    store.save_report(result.report)
    store.delete_features_except({o.id for o in store.list_observations()})
    return result


def predict_observation(obs_id: str, top_k: int | None = None) -> Prediction:
    store = get_store()
    obs = store.get_observation(obs_id)
    if obs is None:
        raise KeyError(obs_id)
    if obs.source_type == "audio":
        prediction = get_audio_model().predict(obs.path, top_k=top_k, observation_id=obs.id)
    else:
        prediction = get_image_model().predict(obs.path, top_k=top_k, observation_id=obs.id)
    store.save_prediction(prediction)
    return prediction


# --- Step 2: open-set novelty, noise gate and clustering ---


def _get_or_build_feature(obs: Observation, store: Store) -> FeatureRecord:
    cached = store.get_feature(obs.id)
    if cached is not None:
        return refresh_noise_flags(cached)
    if obs.source_type == "audio":
        feature = extract_audio(obs, get_audio_model())
    else:
        feature = extract_image(obs, get_image_model())
    store.save_feature(feature)
    return feature


def analyze() -> AnalysisSummary:
    """Run noise gate, open-set novelty, fusion and unknown clustering on all observations."""
    store = get_store()
    observations = store.list_observations()
    obs_by_id = {o.id: o for o in observations}
    expert_labels = store.list_expert_labels()

    def _effective_species(obs: Observation) -> str | None:
        return expert_labels.get(obs.id) or obs.meta.species

    features: dict[str, FeatureRecord | None] = {}
    content_notes: dict[str, str] = {}
    for obs in observations:
        try:
            features[obs.id] = _get_or_build_feature(obs, store)
        except Exception as exc:  # noqa: BLE001 - missing content falls back to metadata
            features[obs.id] = None
            content_notes[obs.id] = f"content unavailable ({type(exc).__name__}: {exc}); using metadata fallback"

    # Labelled observations become reference examples of known species.
    references: dict[str, list[Reference]] = {"audio": [], "image": []}
    context: list[ContextExample] = []
    for obs in observations:
        species = _effective_species(obs)
        if not species:
            continue
        context.append(
            ContextExample(
                observation_id=obs.id,
                species=species,
                source_type=obs.source_type,
                site=obs.meta.site,
                habitat=obs.meta.habitat,
            )
        )
        feature = features[obs.id]
        if feature is not None:
            references[feature.source_type].append(
                Reference(observation_id=obs.id, species=species, embedding=_unit(feature.embedding))
            )

    results: list[AnalysisResult] = []
    for obs in observations:
        feature = features[obs.id]
        novelty = (
            score_novelty(feature, references[feature.source_type])
            if feature is not None
            else None
        )
        fusion = fuse(
            observation=obs,
            feature=feature,
            novelty=novelty,
            references=references[obs.source_type],
            context=context,
            content_note=content_notes.get(obs.id),
        )
        status = fusion.status
        reasons = (
            [f"noise: {flag}" for flag in feature.noise_flags]
            if feature is not None and feature.noise_flags
            else (list(novelty.reasons) if novelty is not None else [])
        )
        predicted_label = None if status == "noise" else (novelty.predicted_label if novelty else None)
        results.append(
            AnalysisResult(
                observation_id=obs.id,
                path=obs.path,
                source_type=obs.source_type,
                status=status,
                predicted_label=predicted_label,
                confidence=novelty.confidence if novelty else 0.0,
                entropy=novelty.entropy if novelty else 0.0,
                reference_similarity=novelty.reference_similarity if novelty else None,
                novelty_score=novelty.novelty_score if novelty else 0.0,
                noise=feature.noise if feature else {},
                reasons=reasons,
                fused_label=fusion.fused_label,
                suggested_label=fusion.suggested_label,
                fused_confidence=fusion.fused_confidence,
                fusion_mode=fusion.mode,
                fallback_used=fusion.fallback_used,
                present_modalities=fusion.present_modalities,
                missing_modalities=fusion.missing_modalities,
                evidence=fusion.evidence,
                fusion_reasons=fusion.reasons,
            )
        )

    # Cluster unknown observations, separately for each source type.
    clusters: list[Cluster] = []
    for source_type in ("audio", "image"):
        unknown = [r for r in results if r.status == "unknown" and r.source_type == source_type]
        if len(unknown) < settings.cluster_min_size:
            continue
        ids = [r.observation_id for r in unknown]
        vectors = np.asarray([features[i].embedding for i in ids], dtype=np.float32)
        distance = settings.cluster_distance_audio if source_type == "audio" else settings.cluster_distance_image
        groups = cluster_embeddings(ids, vectors, distance, settings.cluster_min_size)
        index = {obs_id: pos for pos, obs_id in enumerate(ids)}
        for number, members in enumerate(groups, start=1):
            cluster_id = f"{source_type}-unknown-{number}"
            for obs_id in members:
                next(r for r in results if r.observation_id == obs_id).cluster_id = cluster_id
            group_vectors = vectors[[index[m] for m in members]]
            clusters.append(
                Cluster(
                    id=cluster_id,
                    label=f"Unknown {source_type} group {number}",
                    source_type=source_type,
                    size=len(members),
                    coherence=coherence_of(group_vectors),
                    members=[
                        ClusterMember(
                            observation_id=m,
                            path=obs_by_id[m].path,
                            confidence=features[m].top_k[0].confidence if features[m].top_k else 0.0,
                        )
                        for m in members
                    ],
                )
            )

    cluster_by_id = {c.id: c for c in clusters}
    for r in results:
        r.explanation = build_explanation(r, cluster=cluster_by_id.get(r.cluster_id))

    store.save_analysis(results)
    store.save_clusters(clusters)
    return AnalysisSummary(
        total=len(results),
        known=sum(1 for r in results if r.status == "known"),
        unknown=sum(1 for r in results if r.status == "unknown"),
        noise=sum(1 for r in results if r.status == "noise"),
        fallback=sum(1 for r in results if r.fallback_used),
        clusters=clusters,
        results=results,
    )


# --- Expert review loop: confirm/reject unknown clusters ---


def review_cluster(cluster_id: str, decision: str, label: str | None = None,
                  reviewer: str | None = None) -> ExpertReview:
    """Record an expert decision on a cluster.

    On ``confirm`` with a label, every member observation is saved as a new
    known example with that species, so the next analysis run treats them as
    references.
    """
    store = get_store()
    cluster = next((c for c in store.list_clusters() if c.id == cluster_id), None)
    if cluster is None:
        raise KeyError(cluster_id)
    if decision not in ("confirm", "reject"):
        raise ValueError("decision must be 'confirm' or 'reject'")
    if decision == "confirm" and not label:
        raise ValueError("a label is required when confirming a cluster")
    review = ExpertReview(cluster_id=cluster_id, decision=decision, label=label,
                         reviewer=reviewer)
    store.save_expert_review(review)
    if decision == "confirm" and label:
        for member in cluster.members:
            store.save_expert_label(member.observation_id, label)
    return review


def list_expert_reviews() -> list[ExpertReview]:
    return get_store().list_expert_reviews()


def list_expert_labels() -> dict[str, str]:
    return get_store().list_expert_labels()


def export_labels() -> list[dict]:
    """Export expert-validated labels joined with observation and analysis data.

    Each row is one confirmed observation, ready to become training data.
    """
    store = get_store()
    expert_labels = store.list_expert_labels()
    observations = {o.id: o for o in store.list_observations()}
    analysis = {r.observation_id: r for r in store.list_analysis()}
    reviews = {r.observation_id: r for r in store.list_reviews()}
    rows: list[dict] = []
    for obs_id, species in expert_labels.items():
        obs = observations.get(obs_id)
        result = analysis.get(obs_id)
        review = reviews.get(obs_id)
        rows.append(
            {
                "observation_id": obs_id,
                "species": species,
                "source_type": obs.source_type if obs else None,
                "path": obs.path if obs else None,
                "site": obs.meta.site if obs else None,
                "habitat": obs.meta.habitat if obs else None,
                "recorded_at": obs.meta.recorded_at if obs else None,
                "predicted_label": result.predicted_label if result else None,
                "fused_label": result.fused_label if result else None,
                "suggested_label": result.suggested_label if result else None,
                "fused_confidence": result.fused_confidence if result else None,
                "status": result.status if result else None,
                "adaption_verdict": review.verdict if review else None,
                "adaption_agrees": review.agrees if review else None,
            }
        )
    return rows


def save_last_upload(ids: list[str]) -> None:
    get_store().save_last_upload(ids)


def get_last_upload() -> list[str] | None:
    return get_store().get_last_upload()


def clear_last_upload() -> None:
    get_store().clear_last_upload()


def clear_results() -> None:
    """Clear all saved observations, analysis, clusters, reviews and labels."""
    get_store().clear_all()


# --- Step 3: independent review with an Adaption-hosted model ---


def evaluate_with_adaption() -> EvaluationSummary:
    """Ask the Adaption reviewer for a verdict on every saved analysis result."""
    if not adaption.is_configured():
        raise RuntimeError("ADAPTION_API_KEY is not set")
    store = get_store()
    results = store.list_analysis()
    if not results:
        raise ValueError("no analysis yet; run POST /analyze first")
    client = adaption.make_client()
    workers = max(1, min(settings.adaption_workers, len(results)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        reviews: list[AdaptionReview] = list(pool.map(lambda r: adaption.review_result(r, client), results))
    # Retry temporary failures (rate limit 429, timeout) with backoff.
    by_id = {r.observation_id: r for r in results}
    retryable = ("429", "rate limit", "rate_limit", "timeout", "timed out")
    for wait_s in (8, 20):
        failed = [
            r.observation_id for r in reviews
            if r.error and any(token in r.error.lower() for token in retryable)
        ]
        if not failed:
            break
        time.sleep(wait_s)
        with ThreadPoolExecutor(max_workers=min(workers, len(failed))) as pool:
            again = list(pool.map(
                lambda obs_id: adaption.review_result(by_id[obs_id], client), failed
            ))
        replacements = {r.observation_id: r for r in again}
        reviews = [replacements.get(r.observation_id, r) for r in reviews]
    store.save_reviews(reviews)
    return _summarize_reviews(reviews)


def list_reviews() -> list[AdaptionReview]:
    return get_store().list_reviews()


def explain_observation(obs_id: str) -> Explanation:
    """Build a full, plain-language explanation for one observation."""
    store = get_store()
    result = store.get_analysis(obs_id)
    if result is None:
        raise KeyError(obs_id)
    clusters = {c.id: c for c in store.list_clusters()}
    reviews = {r.observation_id: r for r in store.list_reviews()}
    cluster = clusters.get(result.cluster_id) if result.cluster_id else None
    review = reviews.get(obs_id)
    obs = store.get_observation(obs_id)
    text = build_explanation(result, observation=obs, cluster=cluster, review=review)
    result.explanation = text
    return Explanation(
        observation_id=obs_id,
        explanation=text,
        signals={
            "predicted_label": result.predicted_label,
            "model_confidence": result.confidence,
            "entropy": result.entropy,
            "reference_similarity": result.reference_similarity,
            "novelty_score": result.novelty_score,
            "fused_label": result.fused_label,
            "fused_confidence": result.fused_confidence,
            "fusion_mode": result.fusion_mode,
            "fallback_used": result.fallback_used,
            "noise": result.noise,
        },
        reasons=result.reasons,
        fusion_reasons=result.fusion_reasons,
        evidence=result.evidence,
        cluster=cluster,
        adaption_review=review,
    )


def _summarize_reviews(reviews: list[AdaptionReview]) -> EvaluationSummary:
    return EvaluationSummary(
        model=settings.adaption_model,
        total=len(reviews),
        reviewed=sum(1 for r in reviews if r.error is None),
        agrees=sum(1 for r in reviews if r.agrees is True),
        disagrees=sum(1 for r in reviews if r.agrees is False),
        errors=sum(1 for r in reviews if r.error is not None),
        reviews=reviews,
    )
