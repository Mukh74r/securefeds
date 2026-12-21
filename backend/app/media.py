"""Serve local observation files and build spectrogram images for the dashboard."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import settings
from .schemas import Observation


def resolve_observation_file(obs: Observation) -> Path:
    """Return the real path of an observation file, restricted to the data folder."""
    raw = Path(obs.path)
    if not raw.is_absolute():
        raw = settings.data_dir.parent / raw
    raw = raw.resolve()
    base = settings.data_dir.resolve()
    if raw != base and base not in raw.parents:
        raise FileNotFoundError(f"file is outside the data folder: {obs.path}")
    if not raw.is_file():
        raise FileNotFoundError(f"file not found: {obs.path}")
    return raw


def spectrogram_path(obs: Observation) -> Path:
    """Build (or reuse) a spectrogram PNG for an audio observation."""
    cache_dir = settings.data_dir / "cache" / "spectrograms"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{obs.id}.png"
    if out.is_file():
        return out
    source = resolve_observation_file(obs)
    from .ingest.audio import load_audio

    waveform = load_audio(source, settings.audio_sample_rate, settings.max_audio_seconds)
    if waveform.size == 0:
        raise ValueError("audio file is empty")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.0, 2.4), dpi=110)
    fig.patch.set_facecolor("#0b1220")
    ax.set_facecolor("#070d18")
    ax.specgram(waveform, NFFT=1024, Fs=settings.audio_sample_rate, noverlap=768,
                cmap="magma", scale="dB")
    ax.set_ylabel("Frequency (Hz)", color="#94a3b8", fontsize=8)
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7)
    for spine in ax.spines.values():
        spine.set_color("#2a3650")
    ax.set_title(source.name, color="#e6edf7", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
