"""App settings loaded from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env into the environment if not already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("SECUREFEDS_DATA_DIR", PROJECT_ROOT / "data")))
    audio_model: str = os.getenv("SECUREFEDS_AUDIO_MODEL", "MIT/ast-finetuned-audioset-10-10-0.4593")
    image_model: str = os.getenv("SECUREFEDS_IMAGE_MODEL", "google/vit-base-patch16-224")
    device: str = os.getenv("SECUREFEDS_DEVICE", "auto")
    # Confidence calibration: divide logits by this temperature before softmax.
    # 1.0 means no change. Fit on labelled field data.
    audio_temperature: float = float(os.getenv("SECUREFEDS_AUDIO_TEMPERATURE", "1.0"))
    image_temperature: float = float(os.getenv("SECUREFEDS_IMAGE_TEMPERATURE", "1.0"))
    top_k: int = int(os.getenv("SECUREFEDS_TOP_K", "5"))
    audio_sample_rate: int = 16000
    max_audio_seconds: float = 10.0
    adaption_api_key: str | None = os.getenv("ADAPTION_API_KEY")
    adaption_model: str = os.getenv("SECUREFEDS_ADAPTION_MODEL", "gemma-4-31b-it")
    adaption_timeout: float = float(os.getenv("SECUREFEDS_ADAPTION_TIMEOUT", "60"))
    adaption_workers: int = int(os.getenv("SECUREFEDS_ADAPTION_WORKERS", "2"))

    # Step 2: open-set novelty, noise gate and clustering
    # Defaults fit the current AST / ViT embeddings. Re-tune them for other models.
    known_min_confidence: float = float(os.getenv("SECUREFEDS_KNOWN_MIN_CONFIDENCE", "0.25"))
    known_max_entropy: float = float(os.getenv("SECUREFEDS_KNOWN_MAX_ENTROPY", "0.85"))
    known_max_distance: float = float(os.getenv("SECUREFEDS_KNOWN_MAX_DISTANCE", "0.04"))
    novelty_threshold: float = float(os.getenv("SECUREFEDS_NOVELTY_THRESHOLD", "0.55"))
    cluster_distance_audio: float = float(os.getenv("SECUREFEDS_CLUSTER_DISTANCE_AUDIO", "0.03"))
    cluster_distance_image: float = float(os.getenv("SECUREFEDS_CLUSTER_DISTANCE_IMAGE", "0.40"))
    cluster_min_size: int = int(os.getenv("SECUREFEDS_CLUSTER_MIN_SIZE", "2"))
    noise_min_rms: float = float(os.getenv("SECUREFEDS_NOISE_MIN_RMS", "0.005"))
    noise_max_flatness: float = float(os.getenv("SECUREFEDS_NOISE_MAX_FLATNESS", "0.2"))
    noise_max_clipping: float = float(os.getenv("SECUREFEDS_NOISE_MAX_CLIPPING", "0.05"))
    image_min_brightness: float = float(os.getenv("SECUREFEDS_IMAGE_MIN_BRIGHTNESS", "10"))
    image_max_brightness: float = float(os.getenv("SECUREFEDS_IMAGE_MAX_BRIGHTNESS", "245"))
    image_min_contrast: float = float(os.getenv("SECUREFEDS_IMAGE_MIN_CONTRAST", "10"))
    image_min_sharpness: float = float(os.getenv("SECUREFEDS_IMAGE_MIN_SHARPNESS", "15"))
    image_max_clipped_fraction: float = float(os.getenv("SECUREFEDS_IMAGE_MAX_CLIPPED", "0.5"))

    # Step 3: evidence fusion across content (audio / image) and metadata
    fusion_weight_content: float = float(os.getenv("SECUREFEDS_FUSION_WEIGHT_CONTENT", "0.6"))
    fusion_weight_metadata: float = float(os.getenv("SECUREFEDS_FUSION_WEIGHT_METADATA", "0.4"))
    fusion_context_scale: float = float(os.getenv("SECUREFEDS_FUSION_CONTEXT_SCALE", "0.5"))
    fusion_min_confidence: float = float(os.getenv("SECUREFEDS_FUSION_MIN_CONFIDENCE", "0.55"))
    fusion_fallback_scale: float = float(os.getenv("SECUREFEDS_FUSION_FALLBACK_SCALE", "0.6"))
    fusion_conflict_penalty: float = float(os.getenv("SECUREFEDS_FUSION_CONFLICT_PENALTY", "0.5"))

    @property
    def samples_dir(self) -> Path:
        return self.data_dir / "samples"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    # Bonus Mission 02: Ghost Population sampling-bias correction
    ghost_draws: int = int(os.getenv("SECUREFEDS_GHOST_DRAWS", "80"))

    @property
    def db_path(self) -> Path:
        return self.data_dir / "securefeds.db"

    @property
    def ghost_dir(self) -> Path:
        return self.data_dir / "ghost_population"

    @property
    def ghost_outputs_dir(self) -> Path:
        return self.ghost_dir / "outputs"


settings = Settings()
