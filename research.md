# SecureFeds Research Notes

## Project
- Name: securefeds
- Type: biodiversity discovery platform (OOTY HACKS 2026, Mission 02)
- Backend: Python 3.14 + FastAPI
- Storage: SQLite at data/securefeds.db (stdlib sqlite3)
- Frontend: self-contained dashboard at / and /dashboard

## Models
- Audio: MIT/ast-finetuned-audioset-10-10-0.4593 (general audio classifier, 768-d mean-pooled embeddings)
- Image: google/vit-base-patch16-224 (768-d CLS embeddings)
- Adaption reviewer: hosted gemma-4-31b-it via chat.completions (temperature 0.0, max_tokens 600)

## Analysis pipeline
1. Ingest audio/image files plus metadata sidecars (JSON with file_name field).
2. Extract features and embeddings.
3. Noise gate on audio features (rms, spectral flatness, clipping).
4. Novelty score blend: confidence 0.5, entropy 0.25, reference distance 0.25.
5. Rules: low_confidence, high_entropy, far_from_known, high_novelty_score.
6. Fusion: content weight 0.6, metadata weight 0.4. Known if fused confidence >= 0.6 (tuned).
7. Cluster unknowns with scipy average-linkage per source type.
8. Expert review loop: confirm/reject clusters; confirmed labels become new known examples.

## Tuned thresholds (from data/field)
- Novelty threshold: 0.4163 (SECUREFEDS_NOVELTY_THRESHOLD)
- Fusion min confidence: 0.6 (SECUREFEDS_FUSION_MIN_CONFIDENCE)
- Audio noise gate flatness: 0.2 (SECUREFEDS_NOISE_MAX_FLATNESS). Calibrated on real field recordings: the largest gap in sorted spectral flatness separates valid bird calls (<= 0.1678) from noise (>= 0.2361); threshold set at the midpoint 0.2. rms floor stays 0.005.

## Adaption AI
- Mandatory for evaluation.
- Referral link: https://adaptionlabs.ai/app/auth/referral?ref=
- Reviewer compares its verdict to our status; stores results in reviews table.
- Concurrency: 2 workers (avoids 429 rate limits). Timeout 60 s, max retries 1.

## How field data is fetched (iNaturalist API)
Source: scripts/download_field_data.py

Endpoint used:
- https://api.inaturalist.org/v1/observations

Audio fetch (fetch_sounds):
- Query params: taxon_name=<species>, sounds=true, per_page=<N>, order=desc, order_by=created_at
- From each result, take sounds[0].file_url and download the audio file.
- File type: .m4a (audio/mp4).
- Save sidecar JSON with file_name, species, site, recorded_at, latitude, longitude.

Image fetch (fetch_inat):
- Query params: taxon_name=<species>, photos=true, per_page=<N>, order=desc, order_by=created_at
- From each result, take photos[0].url, replace "square" with "large", download as .jpg.
- Save sidecar JSON with the same fields.

Default species: Asian Koel, Indian Peafowl, Red-vented Bulbul, Common Myna, House Sparrow.
Default per species: 3 audio + 3 images.

## Export to Adaption
- GET /export/labels returns confirmed expert labels.
- scripts/export_to_adaption.py uploads CSV to Adaption and starts an AutoScientist run.
- Training needs at least 10000 effective rows; current label count is small.

## Calibration
- backend/app/analysis/calibration.py: fit_temperature, binary_metrics, best_threshold.
- scripts/calibrate.py runs on data/field and prints SECUREFEDS_* values.