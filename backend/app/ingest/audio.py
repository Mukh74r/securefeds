"""Audio probing and loading. All audio becomes mono float32 at 16 kHz."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

AUDIO_SUFFIXES = {".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".aif", ".aiff"}


def content_hash(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ffmpeg_decode(path: Path, sample_rate: int) -> np.ndarray:
    """Fallback decoder for formats soundfile cannot read."""
    cmd = [
        "ffmpeg", "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(sample_rate), "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip() or "ffmpeg decode failed")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def probe_audio(path: Path) -> dict:
    """Return duration and sample rate, or raise if the file cannot be read."""
    try:
        info = sf.info(str(path))
        return {"duration_s": round(info.frames / info.samplerate, 3), "sample_rate": info.samplerate, "channels": info.channels}
    except Exception:  # noqa: BLE001 - fall back to ffmpeg for m4a/aac/etc.
        cmd = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)]
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip() or "ffprobe failed")
        duration = float(proc.stdout.decode("utf-8", "replace").strip() or 0)
        return {"duration_s": round(duration, 3), "sample_rate": 16000, "channels": 1}


def load_audio(path: Path, sample_rate: int = 16000, max_seconds: float | None = None) -> np.ndarray:
    """Decode to mono float32 at the target sample rate."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except Exception:  # noqa: BLE001
        mono = _ffmpeg_decode(path, sample_rate)
        sr = sample_rate

    if sr != sample_rate and mono.size:
        from math import gcd

        g = gcd(int(sr), int(sample_rate))
        mono = resample_poly(mono, sample_rate // g, int(sr) // g).astype(np.float32)

    if max_seconds and mono.size > int(max_seconds * sample_rate):
        mono = mono[: int(max_seconds * sample_rate)]
    return mono.astype(np.float32)
