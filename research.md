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

## Dashboard media and ecology panel
- `GET /observations/{id}/file` serves the stored audio or image file. Paths are limited to the data folder.
- `GET /observations/{id}/spectrogram` builds a spectrogram PNG with matplotlib (cached in `data/cache/spectrograms/`).
- Detail view shows image previews, audio playback and spectrograms.
- Biodiversity and ecology panel: status by modality, top species labels, top sites, and unusual unknown observations ranked by novelty score.
- Adaption evaluation retries rate-limit and timeout errors with backoff (8 s, then 20 s). Last full run: 52 reviewed, 0 errors, 45 agrees, 7 disagrees.

## Bonus Mission 02: The Ghost Population
Objective: separate real local losses from apparent declines caused by sampling bias.

### Data
- Source: six CSVs in `data/ghost_population/PS2_THE_GHOST_POPULATION_Datasets_Final/`.
- Scope: 120 sites (40 per region), 10 species, 4 waves (W0-W3).
- 60 sites are CAL (they appear in `reference_occupancy.csv`, giving labels for
  development and validation). The other 60 are BLIND. BLIND labels are never used.
- Cleaning (`backend/app/ghost/datasets.py`): normalise case and spaces;
  remove 104 duplicate surveys, 12 duplicate habitat rows and 1037 duplicate
  detector pairs; map `true`/`false` flags; clip out-of-range effort,
  conditions, habitat and scores; fix negative event counts; impute missing
  conditions by modality median and habitat by site/wave mean; exclude rows
  with no effort or a missing flag.

### Method (`backend/app/ghost/model.py`)
- Detection model on CAL labels: two logistic regressions for
  P(y=1 | occupied) and P(y=1 | not occupied). Features: effort, effort x audio,
  effort fraction, modality, noise, obstruction, rain, firmware F2, species
  suitability for modality, time of day, wave and species fixed effects.
- Occupancy dynamics: W0 occupancy logistic on habitat, region and species
  (plus species x canopy); extinction and colonisation logits on current
  habitat, habitat changes, region, species and wave.
- Posterior: sum over all 16 occupancy paths W0..W3 per site-species, weighting
  the path prior by the survey detection likelihoods. Gives per-wave occupancy
  and P(loss = present at W0 and absent at W3).
- Uncertainty: 80 draws from the Laplace coefficient covariance (seed 42).
  Priority score = expected conservation-weighted loss + 0.5 x loss uncertainty.
- Field plan: exact dynamic programming on BLIND sites, budget 30 audit-cost
  units, at least 2 sites per region. Site value sums its priority values.
- Flags (BLIND): genuine_loss = P(loss) >= 0.5; apparent_decline = naive
  presence W0=1 and W3=0; misleading_decline = apparent_decline with
  P(loss) < 0.2 and occupancy W3 >= 0.5; hidden_loss = genuine loss that is
  not an apparent decline.

### Validation (5-fold CV grouped by CAL site)
- Bias-corrected: AUC 0.9687, Brier 0.0691, log loss 0.2253.
- Naive detections: AUC 0.746, Brier 0.255, log loss 5.2844.
- Local loss detection at P >= 0.5: precision 0.75, recall 0.6535
  (naive baseline: precision 0.395, recall 0.4653).

### Results (BLIND sites)
- Sampling bias: W0 to W3 raw detections fell 24.4%, but active effort fell
  31.0% and firmware changed from F1 to F2 on 55.6% of surveys in W2/W3.
  Corrected occupancy fell from 0.5558 to 0.4712 (-0.0845), smaller than the
  raw drop suggests.
- Genuine loss candidates: 113. Hidden losses: 41. Misleading declines: 10.
- Regional priorities (BLIND): CENTRAL is first (occupancy change -0.144,
  score 192.1), then NORTH (-0.0718, 151.7), then SOUTH (-0.0378, 133.9).
- Field plan: 18 BLIND sites, 30/30 units used, CENTRAL 7 / NORTH 5 /
  SOUTH 6 sites.
- Outputs: `data/ghost_population/outputs/` (probabilities CSV, trends CSV,
  regional summary, bias-by-wave, field plan, summary JSON, Markdown report).

### How to run
- Offline script: `.venv/bin/python scripts/ghost_population.py`.
- API: GET `/ghost/overview`, `/ghost/probabilities`, `/ghost/trends`,
  `/ghost/regional`, `/ghost/field-plan`, `/ghost/report`; POST `/ghost/analyze`.
- Dashboard: section "Ghost Population" at `/`.