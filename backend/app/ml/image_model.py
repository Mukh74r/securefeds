"""Camera-trap image classifier using a pretrained Vision Transformer.

Returns top-k ImageNet labels with confidence. ImageNet has many animal and
bird classes, so it is a working baseline until a camera-trap species model
(e.g. SpeciesNet or an iNaturalist model) is added.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image
from transformers import ViTForImageClassification, ViTImageProcessor

from ..config import settings
from ..schemas import ClassScore, Prediction
from .audio_model import resolve_device


class ImageClassifier:
    def __init__(self, model_name: str | None = None, device: str | None = None):
        self.model_name = model_name or settings.image_model
        self.device = device or resolve_device(settings.device)
        self._processor: ViTImageProcessor | None = None
        self._model: ViTForImageClassification | None = None

    def _load(self) -> None:
        if self._model is None:
            self._processor = ViTImageProcessor.from_pretrained(self.model_name)
            self._model = ViTForImageClassification.from_pretrained(self.model_name).to(self.device).eval()

    @torch.inference_mode()
    def analyze_image(self, image: Image.Image, top_k: int | None = None) -> tuple[list[ClassScore], np.ndarray, float]:
        """Return top-k labels, the CLS embedding and normalised entropy."""
        import numpy as np

        self._load()
        k = top_k or settings.top_k
        inputs = self._processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        outputs = self._model(**inputs, output_hidden_states=True)
        temperature = max(float(settings.image_temperature), 1e-3)
        probs = torch.softmax(outputs.logits[0] / temperature, dim=-1)
        values, indices = torch.topk(probs, k=min(k, probs.shape[-1]))
        id2label = self._model.config.id2label
        scores = [
            ClassScore(label=id2label[int(i)], confidence=round(float(v), 4))
            for v, i in zip(values.tolist(), indices.tolist())
        ]
        entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum() / np.log(probs.shape[-1]))
        hidden = outputs.hidden_states[-1]  # (1, tokens, hidden)
        embedding = hidden[0, 0].float().cpu().numpy()  # CLS token
        norm = float(np.linalg.norm(embedding)) or 1.0
        return scores, (embedding / norm).astype(np.float32), round(entropy, 4)

    def predict_image(self, image: Image.Image, top_k: int | None = None) -> list[ClassScore]:
        scores, _, _ = self.analyze_image(image, top_k)
        return scores

    def predict(self, path: str | Path, top_k: int | None = None, observation_id: str | None = None) -> Prediction:
        start = time.perf_counter()
        with Image.open(path) as image:
            image.load()
            scores = self.predict_image(image, top_k)
        return Prediction(
            observation_id=observation_id,
            path=str(path),
            source_type="image",
            model=self.model_name,
            top_k=scores,
            elapsed_ms=round((time.perf_counter() - start) * 1000, 1),
        )
