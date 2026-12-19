"""Turn one observation into a cached feature record: labels, embedding, noise checks."""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..analysis.noise import (
    audio_noise_metrics,
    image_noise_metrics,
    judge_audio_noise,
    judge_image_noise,
)
from ..config import settings
from ..ingest.audio import load_audio
from ..schemas import FeatureRecord, Observation
from .audio_model import AudioClassifier
from .image_model import ImageClassifier


def refresh_noise_flags(feature: FeatureRecord) -> FeatureRecord:
    """Re-apply the current noise thresholds to cached metrics (they may have changed)."""
    judge = judge_audio_noise if feature.source_type == "audio" else judge_image_noise
    feature.noise_flags = judge(feature.noise)
    return feature


def extract_audio(obs: Observation, model: AudioClassifier, top_k: int | None = None) -> FeatureRecord:
    waveform = load_audio(Path(obs.path), settings.audio_sample_rate, settings.max_audio_seconds)
    if waveform.size == 0:
        raise ValueError("audio file is empty")
    noise = audio_noise_metrics(waveform, settings.audio_sample_rate)
    flags = judge_audio_noise(noise)
    scores, embedding, entropy = model.analyze_waveform(waveform, top_k)
    return FeatureRecord(
        observation_id=obs.id,
        source_type="audio",
        model=model.model_name,
        top_k=scores,
        entropy=entropy,
        embedding=embedding.tolist(),
        noise=noise,
        noise_flags=flags,
    )


def extract_image(obs: Observation, model: ImageClassifier, top_k: int | None = None) -> FeatureRecord:
    with Image.open(obs.path) as image:
        image.load()
        noise = image_noise_metrics(image)
        flags = judge_image_noise(noise)
        scores, embedding, entropy = model.analyze_image(image, top_k)
    return FeatureRecord(
        observation_id=obs.id,
        source_type="image",
        model=model.model_name,
        top_k=scores,
        entropy=entropy,
        embedding=embedding.tolist(),
        noise=noise,
        noise_flags=flags,
    )
