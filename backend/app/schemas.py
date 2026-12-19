"""Data shapes shared by ingestion, models and the API."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SourceType = Literal["audio", "image", "metadata"]


class Metadata(BaseModel):
    file_name: str | None = None
    species: str | None = None
    scientific_name: str | None = None
    recorded_at: str | None = None
    site: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    habitat: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    id: str
    source_type: SourceType
    path: str
    content_hash: str | None = None
    meta: Metadata = Field(default_factory=Metadata)
    file_meta: dict[str, Any] = Field(default_factory=dict)


class Issue(BaseModel):
    path: str
    kind: str
    detail: str


class QualityReport(BaseModel):
    total_files: int = 0
    audio_files: int = 0
    image_files: int = 0
    metadata_rows: int = 0
    duplicates: int = 0
    missing_metadata: int = 0
    unreadable: int = 0
    issues: list[Issue] = Field(default_factory=list)


class IngestResult(BaseModel):
    observations: list[Observation]
    report: QualityReport


class ClassScore(BaseModel):
    label: str
    confidence: float


class Prediction(BaseModel):
    observation_id: str | None = None
    path: str
    source_type: SourceType
    model: str
    top_k: list[ClassScore]
    elapsed_ms: float


# --- Step 2: open-set novelty, noise gate, clustering ---

Status = Literal["known", "unknown", "noise"]


class FeatureRecord(BaseModel):
    """Cached model output for one observation: labels, embedding, noise checks."""

    observation_id: str
    source_type: SourceType
    model: str
    top_k: list[ClassScore]
    entropy: float = 0.0
    embedding: list[float]
    noise: dict[str, Any] = Field(default_factory=dict)
    noise_flags: list[str] = Field(default_factory=list)


FusionMode = Literal["full", "content_only", "metadata_only", "none"]


class EvidenceItem(BaseModel):
    """One piece of evidence from a modality: a model output, label or context hint."""

    source: str
    kind: str
    label: str | None = None
    score: float = 0.0
    weight: float = 0.0
    detail: str = ""


class AnalysisResult(BaseModel):
    observation_id: str
    path: str
    source_type: SourceType
    status: Status
    predicted_label: str | None = None
    confidence: float = 0.0
    entropy: float = 0.0
    reference_similarity: float | None = None
    novelty_score: float = 0.0
    noise: dict[str, Any] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)
    cluster_id: str | None = None
    explanation: str = ""
    # Step 3: evidence fusion and missing-modality fallback
    fused_label: str | None = None
    suggested_label: str | None = None
    fused_confidence: float = 0.0
    fusion_mode: FusionMode = "none"
    fallback_used: bool = False
    present_modalities: list[str] = Field(default_factory=list)
    missing_modalities: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    fusion_reasons: list[str] = Field(default_factory=list)


class AdaptionReview(BaseModel):
    """Independent verdict from the Adaption-hosted reviewer model."""

    observation_id: str
    model: str
    verdict: str | None = None
    agrees: bool | None = None
    reason: str = ""
    elapsed_ms: float = 0.0
    error: str | None = None


class EvaluationSummary(BaseModel):
    model: str
    total: int = 0
    reviewed: int = 0
    agrees: int = 0
    disagrees: int = 0
    errors: int = 0
    reviews: list[AdaptionReview] = Field(default_factory=list)


class Explanation(BaseModel):
    """Plain-language explanation of one analysis result."""

    observation_id: str
    explanation: str = ""
    signals: dict[str, Any] = Field(default_factory=dict)
    reasons: list[str] = Field(default_factory=list)
    fusion_reasons: list[str] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    cluster: Cluster | None = None
    adaption_review: AdaptionReview | None = None


class ClusterMember(BaseModel):
    observation_id: str
    path: str
    confidence: float


class ExpertReview(BaseModel):
    """A reviewer's decision on an unknown cluster."""

    cluster_id: str
    decision: Literal["confirm", "reject"]
    label: str | None = None
    reviewer: str | None = None
    reviewed_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class Cluster(BaseModel):
    """A group of unknown observations that look or sound alike."""

    id: str
    label: str
    source_type: SourceType
    size: int
    coherence: float
    members: list[ClusterMember]


class AnalysisSummary(BaseModel):
    total: int = 0
    known: int = 0
    unknown: int = 0
    noise: int = 0
    fallback: int = 0
    clusters: list[Cluster] = Field(default_factory=list)
    results: list[AnalysisResult] = Field(default_factory=list)
