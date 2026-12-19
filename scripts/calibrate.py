"""Calibrate confidence and tune open-set thresholds on labelled field data.

Usage:
    .venv/bin/python scripts/calibrate.py --directory data/field

The folder must contain audio/images plus a metadata file (metadata.csv or
metadata.json) with at least a ``species`` column, like the sample data.

The script:
  1. Ingests the folder.
  2. Holds out a fraction of the species as "unknown" (novel) to create a
     ground-truth known/unknown split.
  3. Runs the models to collect embeddings, confidences and noise metrics.
  4. Searches the open-set and fusion thresholds to maximise F1 on that split.
  5. Writes recommended values to data/calibration.json and prints env vars.
"""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import json
import random
from pathlib import Path

import numpy as np

from backend.app import services
from backend.app.analysis.calibration import binary_metrics, best_threshold
from backend.app.analysis.novelty import Reference, _unit, score_novelty
from backend.app.config import settings
from backend.app.ml.features import extract_audio, extract_image
from backend.app.schemas import Observation


def _holdout_species(species_list, fraction, seed=42):
    random.seed(seed)
    unique = sorted(set(s for s in species_list if s))
    random.shuffle(unique)
    n_hold = max(1, int(round(len(unique) * fraction)))
    return set(unique[:n_hold])


def _make_references(observations, features, holdout):
    refs = {"audio": [], "image": []}
    context = []
    from backend.app.analysis.fusion import ContextExample
    for obs in observations:
        sp = obs.meta.species
        if not sp or sp in holdout:
            continue
        context.append(ContextExample(observation_id=obs.id, species=sp,
                                     source_type=obs.source_type, site=obs.meta.site,
                                     habitat=obs.meta.habitat))
        feat = features.get(obs.id)
        if feat is not None:
            refs[feat.source_type].append(
                Reference(observation_id=obs.id, species=sp,
                          embedding=_unit(feat.embedding)))
    return refs, context


def _tune(observations, features, holdout):
    # ground truth: known if species not in holdout
    truth = [obs.meta.species not in holdout and bool(obs.meta.species)
             for obs in observations]

    refs, context = _make_references(observations, features, holdout)

    # Compute novelty scores with current thresholds as a baseline score per obs.
    # We tune novelty_threshold by treating novelty_score as the score (higher => unknown).
    novelty_scores = []
    for obs in observations:
        feat = features.get(obs.id)
        if feat is None:
            novelty_scores.append(0.0)
            continue
        rtype = feat.source_type
        nr = score_novelty(feat, refs[rtype])
        novelty_scores.append(float(nr.novelty_score))
    # known when novelty_score < threshold, so higher score => unknown (positive)
    # We want predicted_known = score < thr. For best_threshold (higher positive),
    # invert: positive = unknown.
    thr, m = best_threshold(novelty_scores, [not t for t in truth])
    novelty_threshold = thr
    # predicted known = score < thr
    print(f"novelty_threshold (unknown if score >=): {novelty_threshold:.3f}  {m}")

    # fusion threshold: use fused_confidence from a fuse pass with current settings
    from backend.app.analysis.fusion import fuse
    fused_conf = []
    for obs in observations:
        feat = features.get(obs.id)
        nr = None
        if feat is not None:
            nr = score_novelty(feat, refs[feat.source_type])
        fr = fuse(observation=obs, feature=feat, novelty=nr,
                  references=refs[obs.source_type], context=context)
        fused_conf.append(float(fr.fused_confidence))
    # known when fused_conf >= threshold
    thr2, m2 = best_threshold(fused_conf, truth, higher_is_positive=True)
    fusion_min_confidence = thr2
    print(f"fusion_min_confidence (known if >=): {fusion_min_confidence:.3f}  {m2}")

    return {
        "novelty_threshold": round(novelty_threshold, 4),
        "fusion_min_confidence": round(fusion_min_confidence, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="data/field")
    parser.add_argument("--holdout", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="data/calibration.json")
    args = parser.parse_args()

    directory = Path(args.directory)
    if not directory.exists():
        raise SystemExit(f"directory not found: {directory}")

    result = services.ingest(directory)
    observations = services.get_store().list_observations()
    print(f"ingested {len(observations)} observations")

    # build features
    store = services.get_store()
    features = {}
    for obs in observations:
        try:
            if obs.source_type == "audio":
                f = extract_audio(obs, services.get_audio_model())
            else:
                f = extract_image(obs, services.get_image_model())
            store.save_feature(f)
            features[obs.id] = f
        except Exception as exc:  # noqa: BLE001
            print(f"  skip {obs.id}: {exc}")
            features[obs.id] = None

    species_list = [o.meta.species for o in observations]
    holdout = _holdout_species(species_list, args.holdout, args.seed)
    print(f"holdout species (treated as unknown): {sorted(holdout)}")

    tuned = _tune(observations, features, holdout)
    print("tuned:", tuned)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(tuned, indent=2))
    print(f"wrote {out}")
    print("\nRecommended env vars:")
    for k, v in tuned.items():
        env = "SECUREFEDS_" + k.upper()
        print(f"  {env}={v}")


if __name__ == "__main__":
    main()
