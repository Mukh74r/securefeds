"""Tests for evidence fusion and missing-modality fallback."""

from __future__ import annotations

import numpy as np

from backend.app.analysis.fusion import ContextExample, fuse
from backend.app.analysis.novelty import Reference
from backend.app.schemas import FeatureRecord, Metadata, Observation


def _obs(obs_id, source_type="audio", species=None, site=None, habitat=None):
    return Observation(
        id=obs_id,
        source_type=source_type,
        path=f"/tmp/{obs_id}.wav",
        meta=Metadata(species=species, site=site, habitat=habitat),
    )


def _feature(obs_id, source_type="audio", top_label="Sparrow", top_conf=0.9,
             embedding=None, noise_flags=None, entropy=0.1):
    if embedding is None:
        embedding = [1.0, 0.0]
    return FeatureRecord(
        observation_id=obs_id,
        source_type=source_type,
        model="m",
        top_k=[{"label": top_label, "confidence": top_conf}],
        entropy=entropy,
        embedding=embedding,
        noise={},
        noise_flags=list(noise_flags or []),
    )


def _ref(obs_id, species, embedding=None):
    if embedding is None:
        embedding = np.array([1.0, 0.0], dtype=np.float32)
    return Reference(observation_id=obs_id, species=species, embedding=embedding)


def test_noise_gate_overrides_even_with_metadata():
    obs = _obs("t1", species="Sparrow")
    feat = _feature("t1", noise_flags=["low_rms"])
    result = fuse(observation=obs, feature=feat, novelty=None, references=[], context=[])
    assert result.status == "noise"
    assert result.fused_label is None
    assert result.suggested_label is None
    assert "noise gate fired" in " ".join(result.reasons)


def test_full_mode_agreeing_content_and_metadata_is_known():
    obs = _obs("t1", species="Sparrow")
    feat = _feature("t1", top_label="Sparrow", embedding=[1.0, 0.0])
    refs = [_ref("ref1", "Sparrow", np.array([1.0, 0.0], dtype=np.float32))]
    result = fuse(observation=obs, feature=feat, novelty=None, references=refs, context=[])
    assert result.mode == "full"
    assert result.fallback_used is False
    assert result.status == "known"
    assert result.fused_label == "Sparrow"
    assert result.fused_confidence >= 0.55
    assert "metadata" in result.present_modalities
    # audio source type present
    assert "audio" in result.present_modalities


def test_content_only_fallback():
    obs = _obs("t1")  # no species, no context
    feat = _feature("t1", top_label="Sparrow", embedding=[1.0, 0.0])
    refs = [_ref("ref1", "Sparrow", np.array([1.0, 0.0], dtype=np.float32))]
    result = fuse(observation=obs, feature=feat, novelty=None, references=refs, context=[])
    assert result.mode == "content_only"
    assert result.fallback_used is True
    assert "metadata" in result.missing_modalities
    assert result.status in ("known", "unknown")
    # confidence scaled by fallback factor
    assert result.fused_confidence <= 1.0


def test_metadata_only_fallback():
    obs = _obs("t1", species="Sparrow")
    result = fuse(observation=obs, feature=None, novelty=None, references=[], context=[])
    assert result.mode == "metadata_only"
    assert result.fallback_used is True
    assert "audio" in result.missing_modalities
    assert result.status == "known"
    assert result.fused_label == "Sparrow"


def test_none_mode_unknown():
    obs = _obs("t1")
    result = fuse(observation=obs, feature=None, novelty=None, references=[], context=[])
    assert result.mode == "none"
    assert result.fallback_used is True
    assert result.status == "unknown"
    assert result.fused_label is None
    assert result.fused_confidence == 0.0


def test_conflict_penalty_lowers_confidence():
    obs = _obs("t1", species="Sparrow")
    # content points to Robin, metadata says Sparrow
    feat = _feature("t1", top_label="Robin", embedding=[0.0, 1.0])
    refs = [_ref("ref1", "Robin", np.array([0.0, 1.0], dtype=np.float32))]
    result = fuse(observation=obs, feature=feat, novelty=None, references=refs, context=[])
    assert result.mode == "full"
    # best candidate should be Robin (content), conflicting with metadata Sparrow
    assert result.suggested_label == "Robin"
    # conflict reason recorded
    reasons = " ".join(result.reasons)
    assert "conflicts" in reasons
    # confidence below threshold due to penalty -> unknown
    assert result.status == "unknown"


def test_context_hint_metadata():
    obs = _obs("t1", site="Lake", habitat="Forest")
    example = ContextExample(
        observation_id="ref1", species="Sparrow", source_type="audio",
        site="Lake", habitat="Forest",
    )
    feat = _feature("t1", top_label="Sparrow", embedding=[1.0, 0.0])
    refs = [_ref("ref2", "Sparrow", np.array([1.0, 0.0], dtype=np.float32))]
    result = fuse(observation=obs, feature=feat, novelty=None, references=refs, context=[example])
    assert result.mode == "full"
    assert result.status == "known"
    # context evidence present
    kinds = [e.kind for e in result.evidence]
    assert "context" in kinds or "label" in kinds


def test_evidence_list_populated():
    obs = _obs("t1", species="Sparrow")
    feat = _feature("t1", top_label="Sparrow")
    result = fuse(observation=obs, feature=feat, novelty=None, references=[], context=[])
    assert len(result.evidence) >= 1
    # model evidence has top label
    model_items = [e for e in result.evidence if e.kind == "model"]
    assert model_items and model_items[0].label == "Sparrow"


def test_present_missing_modalities_consistency():
    obs = _obs("t1", species="Sparrow")
    feat = _feature("t1")
    result = fuse(observation=obs, feature=feat, novelty=None, references=[], context=[])
    assert set(result.present_modalities) | set(result.missing_modalities) == {"audio", "metadata"}
    assert not (set(result.present_modalities) & set(result.missing_modalities))
