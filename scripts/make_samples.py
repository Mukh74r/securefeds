"""Create a small sample dataset in data/samples.

Audio clips are synthetic (chirps, frog-like pulses, noise). Images should be
placed in data/samples/images; if they are missing, simple generated images
are used so the pipeline can still be tested.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"
SR = 22050


def _write(name: str, x: np.ndarray, sr: int = SR) -> None:
    path = SAMPLES / "audio" / name
    sf.write(path, np.clip(x, -1, 1).astype(np.float32), sr)


def bird_chirp(duration: float = 4.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * duration)) / SR
    x = np.zeros_like(t)
    for start in np.arange(0.2, duration - 0.4, 0.55):
        length = rng.uniform(0.08, 0.16)
        mask = (t >= start) & (t < start + length)
        lt = t[mask] - start
        f0 = rng.uniform(2200, 3400)
        sweep = f0 + rng.uniform(800, 1800) * (lt / length)
        phase = 2 * np.pi * np.cumsum(sweep) / SR
        env = np.sin(np.pi * lt / length) ** 2
        x[mask] += env * np.sin(phase) * 0.6
    return x + 0.002 * rng.standard_normal(t.size)


def frog_pulses(duration: float = 4.0, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * duration)) / SR
    x = np.zeros_like(t)
    for start in np.arange(0.1, duration - 0.2, 0.22):
        length = 0.08
        mask = (t >= start) & (t < start + length)
        lt = t[mask] - start
        env = np.sin(np.pi * lt / length) ** 2
        x[mask] += env * np.sin(2 * np.pi * 420 * lt + 0.1 * np.sin(2 * np.pi * 30 * lt))
    return x * 0.8 + 0.002 * rng.standard_normal(t.size)


def noise(duration: float = 4.0, seed: int = 2) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(SR * duration)
    white = rng.standard_normal(n)
    # Light smoothing to sound like wind / rain.
    kernel = np.ones(24) / 24
    return 0.08 * np.convolve(white, kernel, mode="same")


def insect_buzz(duration: float = 4.0, seed: int = 3) -> np.ndarray:
    """A steady high buzz with strong amplitude modulation (cicada-like)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(SR * duration)) / SR
    freq = 5200 + 90 * np.sin(2 * np.pi * 3.0 * t)
    carrier = np.sin(2 * np.pi * np.cumsum(freq) / SR)
    am = 0.55 + 0.45 * np.sin(2 * np.pi * 55 * t)
    return 0.45 * am * carrier + 0.01 * rng.standard_normal(t.size)


def make_audio() -> None:
    (SAMPLES / "audio").mkdir(parents=True, exist_ok=True)
    _write("bird_chirp_01.wav", bird_chirp(4.0, seed=0))
    _write("bird_chirp_02.wav", bird_chirp(4.0, seed=5))
    _write("frog_pulses_01.wav", frog_pulses(4.0, seed=1))
    _write("frog_pulses_02.wav", frog_pulses(4.0, seed=7))
    _write("frog_pulses_03.wav", frog_pulses(4.0, seed=11))
    _write("insect_buzz_01.wav", insect_buzz(4.0, seed=3))
    _write("insect_buzz_02.wav", insect_buzz(4.0, seed=9))
    _write("wind_noise_01.wav", noise(4.0, seed=2))
    # Step 3 sample cases: a call with no metadata row (content-only fallback),
    # and a very quiet call with a metadata label (metadata-only fallback).
    _write("bird_chirp_03.wav", bird_chirp(4.0, seed=13))
    _write("bird_chirp_04_quiet.wav", bird_chirp(4.0, seed=17) * 0.02)


def _shape_image(bg: tuple[int, int, int], fg: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (320, 240), bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse((90, 60, 230, 190), fill=fg)
    draw.rectangle((40, 200, 280, 240), fill=(70, 50, 40))
    return img


def make_images() -> None:
    folder = SAMPLES / "images"
    folder.mkdir(parents=True, exist_ok=True)
    shapes = [((120, 170, 220), (40, 60, 30)), ((90, 130, 80), (200, 180, 90))]
    if not any(folder.glob("*")):
        for i, (bg, fg) in enumerate(shapes):
            _shape_image(bg, fg).save(folder / f"frame_0{i + 1}.jpg", quality=90)

    # Step 2 sample cases: an unknown third frame, a nearly black frame and a blurry frame.
    extra = {
        "frame_05.jpg": lambda: _shape_image((180, 150, 120), (30, 40, 70)),
        "frame_03_dark.jpg": lambda: Image.new("RGB", (320, 240), (4, 4, 5)),
        "frame_04_blurry.jpg": lambda: _shape_image(*shapes[0]).filter(ImageFilter.GaussianBlur(9)),
    }
    for name, builder in extra.items():
        if not (folder / name).exists():
            builder().save(folder / name, quality=90)


def make_metadata() -> None:
    rows = [
        # Mixed header style on purpose, plus a duplicate and a missing value.
        {"Filename": "bird_chirp_01.wav", "Species": "  Asian Koel ", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T06:15:00"},
        {"Filename": "bird_chirp_02.wav", "Species": "asian koel", "Site": "Site A", "Lat": 11.42, "Lon": 76.70, "Habitat": "forest", "Date": "2026-03-10T06:40:00"},
        {"Filename": "frog_pulses_01.wav", "Species": "unknown", "Site": "Site B", "Lat": 11.40, "Lon": 76.72, "Habitat": "wetland", "Date": "2026-03-11T21:05:00"},
        {"Filename": "wind_noise_01.wav", "Species": "", "Site": "Site A", "Lat": "NA", "Lon": "", "Habitat": "forest", "Date": "2026-03-10T07:00:00"},
        {"Filename": "frame_01.jpg", "Species": "Indian Peafowl", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T07:30:00"},
        {"Filename": "frame_02.jpg", "Species": "Bulbul", "Site": "Site B", "Lat": 11.40, "Lon": 76.72, "Habitat": "wetland", "Date": "2026-03-11T08:00:00"},
        # Step 2 sample cases: unlabelled calls and frames.
        {"Filename": "frog_pulses_02.wav", "Species": "unknown", "Site": "Site B", "Lat": 11.40, "Lon": 76.72, "Habitat": "wetland", "Date": "2026-03-11T21:20:00"},
        {"Filename": "frog_pulses_03.wav", "Species": "unknown", "Site": "Site B", "Lat": 11.40, "Lon": 76.72, "Habitat": "wetland", "Date": "2026-03-11T21:35:00"},
        {"Filename": "insect_buzz_01.wav", "Species": "unknown", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T10:00:00"},
        {"Filename": "insect_buzz_02.wav", "Species": "unknown", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T10:15:00"},
        {"Filename": "frame_05.jpg", "Species": "unknown", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T07:45:00"},
        {"Filename": "frame_03_dark.jpg", "Species": "", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T03:00:00"},
        {"Filename": "frame_04_blurry.jpg", "Species": "", "Site": "Site B", "Lat": 11.40, "Lon": 76.72, "Habitat": "wetland", "Date": "2026-03-11T08:05:00"},
        # Step 3 sample case: labelled but too quiet. No metadata row for bird_chirp_03.wav on purpose.
        {"Filename": "bird_chirp_04_quiet.wav", "Species": "Asian Koel", "Site": "Site A", "Lat": 11.41, "Lon": 76.69, "Habitat": "forest", "Date": "2026-03-10T06:55:00"},
    ]
    with (SAMPLES / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # A second table with duplicate, inconsistent row to show quality checks.
    with (SAMPLES / "extra_records.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["file", "label", "location"])
        writer.writeheader()
        writer.writerow({"file": "bird_chirp_01.wav", "label": "Asian Koel", "location": "Site A"})
        writer.writerow({"file": "frame_02.jpg", "label": "bulbul", "location": "Site B"})


def main() -> None:
    make_audio()
    make_images()
    make_metadata()
    print(f"sample data ready in {SAMPLES}")


if __name__ == "__main__":
    main()
