"""Audio species-signal classifier.

Uses a pretrained Audio Spectrogram Transformer (AudioSet labels). It returns
top-k labels with confidence. Labels cover broad groups such as "Bird" or
"Frog" plus many specific animal classes. A wildlife-specific model
(e.g. BirdNET or Perch) can be swapped in by replacing this class.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from transformers import ASTFeatureExtractor, ASTForAudioClassification

from ..config import settings
from ..ingest.audio import load_audio
from ..schemas import ClassScore, Prediction


class AudioClassifier:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or settings.audio_model
        self.device = device or resolve_device(settings.device)
        self._processor: ASTFeatureExtractor | None = None
        self._model: ASTForAudioClassification | None = None

    def _load(self) -> None:
        if self._model is None:
            self._processor = ASTFeatureExtractor.from_pretrained(self.model_name)
            self._model = ASTForAudioClassification.from_pretrained(self.model_name).to(self.device).eval()
            self._model.eval()

    @torch.inference_mode()
    def analyze_waveform(self, waveform: np.ndarray, top_k: int | None = None) -> tuple[list[ClassScore], np.ndarray, float]:
        """Return top-k labels, a mean-pooled embedding and normalised entropy."""
        self._load()
        k = top_k or settings.top_k
        inputs = self._processor(waveform, sampling_rate=settings.audio_sample_rate, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self._model(**inputs, output_hidden_states=True)
        temperature = max(float(settings.audio_temperature), 1e-3)
        probs = torch.softmax(outputs.logits[0] / temperature, dim=-1)
        values, indices = torch.topk(probs, k=min(k, probs.shape[-1]))
        id2label = self._model.config.id2label
        scores = [
            ClassScore(label=id2label[int(i)], confidence=round(float(v), 4))
            for v, i in zip(values.tolist(), indices.tolist())
        ]
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum() / np.log(probs.shape[-1]))
        hidden = outputs.hidden_states[-1]  # (1, tokens, hidden)
        embedding = hidden.mean(dim=1)[0].float().cpu().numpy()
        norm = float(np.linalg.norm(embedding)) or 1.0
        return scores, (embedding / norm).astype(np.float32), round(entropy, 4)

    def predict_waveform(self, waveform: np.ndarray, top_k: int | None = None) -> list[ClassScore]:
        scores, _, _ = self.analyze_waveform(waveform, top_k)
        return scores

    def predict(self, path: str | Path, top_k: int | None = None, observation_id: str | None = None) -> Prediction:
        start = time.perf_counter()
        waveform = load_audio(Path(path), settings.audio_sample_rate, settings.max_audio_seconds)
        if waveform.size == 0:
            raise ValueError("audio file is empty")
        scores = self.predict_waveform(waveform, top_k)
        return Prediction(
            observation_id=observation_id,
            path=str(path),
            source_type="audio",
            model=self.model_name,
            top_k=scores,
            elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        )


def resolve_device(mode: str) -> str:
    if mode == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return mode
