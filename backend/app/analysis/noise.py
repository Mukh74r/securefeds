"""Noise rejection gate for audio and image observations.

The gate uses simple signal measurements (not a neural network) so the
reason for a rejection is easy to explain:

Audio
  - rms: loudness. Very quiet clips are empty recordings.
  - spectral_flatness: 0 is a pure tone, 1 is white noise. Wind, rain and
    static have high flatness and no clear call.
  - spectral_concentration: share of energy in the strongest 1% of bins.
    Animal calls are concentrated; noise is spread out.
  - clipping_fraction: share of samples at full scale (broken recording).

Images
  - brightness, contrast, clipping fractions: too dark, too bright or blank.
  - sharpness: variance of the Laplacian. Low values mean a blurry frame
    (lens fog, motion, out of focus).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve
from scipy.signal import welch

from ..config import settings


def audio_noise_metrics(waveform: np.ndarray, sample_rate: int) -> dict:
    x = np.asarray(waveform, dtype=np.float64)
    if x.size == 0:
        return {"rms": 0.0, "peak": 0.0, "duration_s": 0.0, "clipping_fraction": 0.0,
                "spectral_flatness": 1.0, "spectral_concentration": 0.0, "zcr": 0.0}
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    clipping = float(np.mean(np.abs(x) >= 0.98))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    nperseg = min(2048, x.size)
    freqs, pxx = welch(x, fs=sample_rate, nperseg=nperseg)
    band = (freqs >= 100) & (freqs <= 7800)
    power = pxx[band] + 1e-18
    if power.size and power.sum() > 0:
        flatness = float(np.exp(np.mean(np.log(power))) / np.mean(power))
        order = np.sort(power)[::-1]
        top = max(1, int(0.01 * power.size))
        concentration = float(order[:top].sum() / power.sum())
    else:
        flatness, concentration = 1.0, 0.0
    return {
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "duration_s": round(x.size / sample_rate, 3),
        "clipping_fraction": round(clipping, 5),
        "spectral_flatness": round(flatness, 4),
        "spectral_concentration": round(concentration, 4),
        "zcr": round(zcr, 4),
    }


def judge_audio_noise(metrics: dict) -> list[str]:
    """Return a list of noise reasons. Empty list means the clip passes the gate."""
    flags: list[str] = []
    if metrics.get("duration_s", 0.0) < 0.2:
        flags.append("too short (< 0.2 s)")
    elif metrics.get("rms", 0.0) < settings.noise_min_rms:
        flags.append(f"too quiet (rms {metrics.get('rms', 0.0)} < {settings.noise_min_rms})")
    if metrics.get("clipping_fraction", 0.0) > settings.noise_max_clipping:
        flags.append(f"clipped samples ({metrics.get('clipping_fraction')})")
    if metrics.get("spectral_flatness", 0.0) > settings.noise_max_flatness:
        flags.append(
            f"noise-like spectrum (flatness {metrics.get('spectral_flatness')} > {settings.noise_max_flatness})"
        )
    return flags


def image_noise_metrics(image) -> dict:
    """Measure brightness, contrast, clipping and sharpness of a PIL image."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    gray = np.asarray(image.convert("L"), dtype=np.float64)
    laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    sharpness = float(np.var(convolve(gray, laplacian, mode="reflect")))
    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "sharpness": round(sharpness, 2),
        "dark_fraction": round(float(np.mean(gray <= 5)), 4),
        "bright_fraction": round(float(np.mean(gray >= 250)), 4),
    }


def judge_image_noise(metrics: dict) -> list[str]:
    flags: list[str] = []
    brightness = metrics.get("brightness", 0.0)
    if brightness < settings.image_min_brightness:
        flags.append(f"too dark (brightness {brightness} < {settings.image_min_brightness})")
    elif brightness > settings.image_max_brightness:
        flags.append(f"too bright (brightness {brightness} > {settings.image_max_brightness})")
    if metrics.get("contrast", 0.0) < settings.image_min_contrast:
        flags.append(f"blank frame (contrast {metrics.get('contrast')} < {settings.image_min_contrast})")
    if metrics.get("sharpness", 0.0) < settings.image_min_sharpness:
        flags.append(f"blurry frame (sharpness {metrics.get('sharpness')} < {settings.image_min_sharpness})")
    if metrics.get("dark_fraction", 0.0) > settings.image_max_clipped_fraction:
        flags.append(f"mostly black ({metrics.get('dark_fraction')})")
    if metrics.get("bright_fraction", 0.0) > settings.image_max_clipped_fraction:
        flags.append(f"over-exposed ({metrics.get('bright_fraction')})")
    return flags
