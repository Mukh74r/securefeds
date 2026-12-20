"""Export expert-validated labels from SecureFeds to Adaption AI and start a training run.

Usage:
    python scripts/export_to_adaption.py [--base-url URL] [--out CSV] [--min-rows N]

This script is optional. AutoScientist needs at least 1000 rows, so run it
only after experts have confirmed many clusters in the dashboard.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import urllib.request


def fetch_labels(base_url: str) -> list[dict]:
    url = base_url.rstrip("/") + "/export/labels"
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode("utf-8"))


def build_rows(labels: list[dict]) -> list[dict]:
    rows = []
    for item in labels:
        species = item.get("species") or "unknown"
        source = item.get("source_type") or "unknown"
        prompt = (
            f"Identify species from {source} observation: "
            f"path={item.get('path')}, site={item.get('site')}, "
            f"habitat={item.get('habitat')}, "
            f"predicted={item.get('predicted_label')}, "
            f"suggested={item.get('suggested_label')}"
        )
        completion = f"This is a {species}."
        rows.append({"prompt": prompt, "completion": completion})
    return rows


def write_csv(rows: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["prompt", "completion"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export labels to Adaption AI")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", default="biodiversity_training.csv")
    parser.add_argument("--min-rows", type=int, default=1000)
    parser.add_argument("--dataset-name", default="securefeds-biodiversity-labels")
    parser.add_argument("--model", default=None)
    parser.add_argument("--no-train", action="store_true", help="Only export CSV, do not upload or train")
    args = parser.parse_args()

    labels = fetch_labels(args.base_url)
    print(f"Fetched {len(labels)} expert-validated labels.")
    if len(labels) < args.min_rows:
        print(
            f"Warning: only {len(labels)} labels; AutoScientist wants at least "
            f"{args.min_rows}. You can still export, but training may fail."
        )

    rows = build_rows(labels)
    out_path = Path(args.out)
    write_csv(rows, out_path)
    print(f"Wrote {len(rows)} training rows to {out_path}")

    if args.no_train:
        return 0

    api_key = os.getenv("ADAPTION_API_KEY")
    if not api_key:
        print("ADAPTION_API_KEY is not set; skipping upload and training.")
        return 0

    try:
        from adaption import Adaption
    except ImportError:
        print("The 'adaption' package is not installed; skipping upload and training.")
        return 0

    client = Adaption()
    print("Uploading dataset to Adaption...")
    try:
        uploaded = client.datasets.upload_file(
            out_path,
            name=args.dataset_name,
            processing_mode="raw",
            column_mapping={"prompt": "prompt", "completion": "completion"},
        )
        dataset_id = getattr(uploaded, "id", None) or getattr(uploaded, "dataset_id", None)
        print(f"Dataset uploaded: {dataset_id}")
    except Exception as exc:  # noqa: BLE001
        print(f"Dataset upload failed: {exc}")
        return 1

    # Wait for the dataset to finish processing before training.
    if dataset_id:
        for _ in range(120):
            try:
                status = client.datasets.get_status(dataset_id)
                state = getattr(status, "status", None)
                print(f"Dataset status: {state}")
                if state in ("succeeded", "ready", "completed"):
                    break
                if state in ("failed", "error"):
                    print("Dataset processing failed; stopping.")
                    return 1
            except Exception as exc:  # noqa: BLE001
                print(f"Status check failed: {exc}")
            time.sleep(2)

    if not dataset_id:
        print("Could not read dataset id from upload response; stopping.")
        return 1

    model = args.model or os.getenv("ADAPTION_MODEL") or os.getenv("SECUREFEDS_ADAPTION_MODEL", "google/gemma-4-31B-it")
    print(f"Starting AutoScientist run with model {model}...")
    try:
        run = client.autoscientist.create(
            dataset_id=dataset_id,
            model=model,
            training_method="instruction",
            max_iterations=5,
        )
        run_id = getattr(run, "id", None)
        print(f"Training run started: {run_id}")
    except Exception as exc:  # noqa: BLE001
        print(f"AutoScientist start failed: {exc}")
        return 1

    if run_id:
        try:
            status = client.autoscientist.wait_for_completion(run_id, timeout=3600)
            print(f"Training finished: {getattr(status, 'state', status)}")
            if getattr(status, "state", None) == "succeeded":
                path = client.autoscientist.download(run_id)
                print(f"Model saved to: {path}")
        except Exception as exc:  # noqa: BLE001
            print(f"Waiting for training failed: {exc}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
