"""Download a starter set of wildlife audio and images for training.

Usage:
    python scripts/download_field_data.py [--species "Asian Koel" ...] [--per-species N]

Downloads a small number of recordings and photos into data/field/ so you can
run analysis and calibration on real field data.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELD = ROOT / "data" / "field"

DEFAULT_SPECIES = [
    "Asian Koel",
    "Indian Peafowl",
    "Red-vented Bulbul",
    "Common Myna",
    "House Sparrow",
]

INAT_API = "https://api.inaturalist.org/v1/observations"


def download(url: str, dest: Path) -> bool:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as response:
            dest.write_bytes(response.read())
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  failed: {exc}")
        return False


def fetch_sounds(species: str, count: int) -> int:
    """Fetch sound recordings from iNaturalist for a species."""
    out_dir = FIELD / "audio" / species.replace(" ", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    params = urllib.parse.urlencode({
        "taxon_name": species,
        "sounds": "true",
        "per_page": count,
        "order": "desc",
        "order_by": "created_at",
    })
    url = f"{INAT_API}?{params}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  iNaturalist sound query failed: {exc}")
        return 0
    results = data.get("results", [])[:count]
    saved = 0
    for obs in results:
        sounds = obs.get("sounds", [])
        if not sounds:
            continue
        sound_url = sounds[0].get("file_url")
        if not sound_url:
            continue
        obs_id = obs.get("id", saved)
        suffix = Path(sound_url.split("?")[0]).suffix or ".m4a"
        dest = out_dir / f"inat_{obs_id}{suffix}"
        if download(sound_url, dest):
            saved += 1
            sidecar = out_dir / f"inat_{obs_id}.json"
            sidecar.write_text(json.dumps({
                "file_name": dest.name,
                "species": species,
                "site": obs.get("place_guess"),
                "recorded_at": obs.get("observed_on"),
                "latitude": obs.get("geojson", {}).get("coordinates", [None, None])[1],
                "longitude": obs.get("geojson", {}).get("coordinates", [None, None])[0],
            }), encoding="utf-8")
        time.sleep(0.5)
    return saved


def fetch_inat(species: str, count: int) -> int:
    out_dir = FIELD / "images" / species.replace(" ", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    params = urllib.parse.urlencode({
        "taxon_name": species,
        "photos": "true",
        "per_page": count,
        "order": "desc",
        "order_by": "created_at",
    })
    url = f"{INAT_API}?{params}"
    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception as exc:  # noqa: BLE001
        print(f"  iNaturalist query failed: {exc}")
        return 0
    results = data.get("results", [])[:count]
    saved = 0
    for obs in results:
        photos = obs.get("photos", [])
        if not photos:
            continue
        photo_url = photos[0].get("url", "").replace("square", "large")
        if not photo_url:
            continue
        obs_id = obs.get("id", saved)
        dest = out_dir / f"inat_{obs_id}.jpg"
        if download(photo_url, dest):
            saved += 1
            sidecar = out_dir / f"inat_{obs_id}.json"
            sidecar.write_text(json.dumps({
                "file_name": dest.name,
                "species": species,
                "site": obs.get("place_guess"),
                "recorded_at": obs.get("observed_on"),
                "latitude": obs.get("geojson", {}).get("coordinates", [None, None])[1],
                "longitude": obs.get("geojson", {}).get("coordinates", [None, None])[0],
            }), encoding="utf-8")
        time.sleep(0.5)
    return saved


def main() -> int:
    parser = argparse.ArgumentParser(description="Download starter field data")
    parser.add_argument("--species", nargs="*", default=DEFAULT_SPECIES)
    parser.add_argument("--per-species", type=int, default=3)
    parser.add_argument("--skip-audio", action="store_true")
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()

    FIELD.mkdir(parents=True, exist_ok=True)
    total_audio = 0
    total_images = 0
    for species in args.species:
        print(f"\n== {species} ==")
        if not args.skip_audio:
            n = fetch_sounds(species, args.per_species)
            total_audio += n
            print(f"  audio: {n} files")
        if not args.skip_images:
            n = fetch_inat(species, args.per_species)
            total_images += n
            print(f"  images: {n} files")

    print(f"\nDone. Audio: {total_audio}, Images: {total_images}")
    print(f"Data saved under {FIELD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
