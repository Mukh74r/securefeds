# SecureFeds — Beyond the Canopy

![Python](https://img.shields.io/badge/Python-3.14-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688)
![Tests](https://img.shields.io/badge/tests-22%20passing-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

Biodiversity discovery platform for **OOTY HACKS 2026, Mission 02**.

SecureFeds turns raw wildlife field data (audio, images, metadata) into a
reviewed, explainable list of known species, unknown observations and noise.
It clusters similar unknowns, fuses evidence across modalities with
missing-modality fallback, and uses Adaption AI as an independent reviewer.
It also completes the bonus mission, **The Ghost Population**: a multi-season
occupancy model that corrects sampling bias and finds hidden losses.

## Why this project is strong

- **Full mission coverage**: the core discovery workflow and the bonus Ghost
  Population mission both work end to end.
- **Real numbers**: bias-corrected occupancy reaches AUC 0.969 against 0.746
  for naive detection counts (see the results table below).
- **Works offline**: the Ghost analysis needs no network and uses a fixed seed
  (42) for reproducible results.
- **No hard-coded answers**: every result comes from files uploaded in the
  dashboard. The database stays empty between tests.
- **Human in the loop**: experts confirm clusters, and those labels become new
  known examples for the next run.
- **Reviewed by an AI agent**: Adaption AI gives an independent verdict on
  every cluster, and the app compares its verdict with the system.
- **Tested and clean**: 22 tests pass, and the code compiles without errors.

## Highlights

- Ingest audio, images and metadata with quality checks and de-duplication.
- Identify known species with Audio Spectrogram Transformer and ViT, or swap
  in wildlife models (BirdNET-style bird classifier supported).
- Flag unknown observations with open-set novelty detection (confidence,
  entropy, distance to known examples).
- Reject noise (silence, clipping, flat spectrum, dark/blurry images).
- Cluster unknowns by embedding similarity, per modality.
- Fuse audio/image/metadata evidence with conflict penalty and fallback when
  a modality is missing.
- Review clusters with Adaption AI (gemma-4-31b-it) and compare verdicts.
- Expert review loop: confirm a cluster with a species label and it becomes a
  known example for the next run.
- Plain-language explanations for every result.
- Self-contained dashboard with upload, filter, review and Adaption evaluation.
- Dashboard detail view shows camera-trap images, audio players and spectrograms.
- Biodiversity and ecology panel: status by modality, top species labels, top
  sites, and a ranked list of unusual unknowns for investigation.
- Adaption evaluation retries temporary rate-limit errors with backoff.
- Export labels to Adaption AI and run AutoScientist training.
- Monitor training runs from the CLI or the API.
- Download starter field data from iNaturalist.

## Results: Ghost Population bonus mission

Numbers come from the offline run on the provided mission data
(`data/ghost_population/`). CAL sites are used to fit the model; BLIND sites
are analysed without hidden truth.

| Metric | Naive detection count | Ghost model |
| --- | --- | --- |
| AUC | 0.746 | **0.969** |
| Brier score | 0.255 | **0.069** |
| Log loss | 5.284 | **0.225** |
| Loss precision (P >= 0.5) | 0.395 | **0.750** |
| Loss recall (P >= 0.5) | 0.465 | **0.654** |

Findings on BLIND sites:

- 113 genuine loss candidates, 41 hidden losses and 10 misleading declines.
- Corrected occupancy moves from 0.556 (W0) to 0.471 (W3).
- Field verification plan fits a 30-unit budget with at least 2 sites per
  region, chosen by exact dynamic programming.

## Architecture

```
Field data (audio / images / metadata)
        |
        v
   Ingest + quality report
        |
        v
   Feature extraction (AST / ViT) + noise gate
        |
        v
   Open-set novelty score  -->  known / unknown / noise
        |
        v
   Evidence fusion (content + metadata, fallback)
        |
        v
   Clustering of unknowns (audio / image)
        |
        v
   Adaption AI review  -->  compare verdicts
        |
        v
   Expert review  -->  new known examples
        |
        v
   Dashboard / export / training
```

## Tech stack

- Backend: Python 3.14, FastAPI, SQLite (stdlib), local file storage.
- Models: Hugging Face transformers (AST audio, ViT image), swappable.
- Reviewer: Adaption AI hosted model (gemma-4-31b-it).
- Training: Adaption AutoScientist.
- Frontend: single HTML page, no build step.

## Quick start

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r backend/requirements.txt
.venv/bin/python scripts/make_samples.py
.venv/bin/uvicorn backend.app.main:app --reload --port 8000
```

Open http://127.0.0.1:8000 for the dashboard.

Set `ADAPTION_API_KEY` in `.env` to enable the Adaption reviewer.

## Bonus mission: The Ghost Population

The dashboard has a **Ghost Population** section. It shows corrected occupancy,
validation scores, regional priorities, top local losses, misleading declines
and the field verification plan.

Run the whole analysis offline (no network needed):

```bash
.venv/bin/python scripts/ghost_population.py
```

Or start the server and open http://127.0.0.1:8000, then click
**Ghost Population** or **Run analysis**. The first run takes about a minute.

Outputs land in `data/ghost_population/outputs/`: probability table, trends,
regional summary, sampling bias by wave, field plan, `summary.json` and
`ghost_report.md`.

API endpoints: `GET /ghost/overview`, `GET /ghost/probabilities`,
`GET /ghost/trends`, `GET /ghost/regional`, `GET /ghost/field-plan`,
`GET /ghost/report`, `POST /ghost/analyze`.

## Download field data

```bash
.venv/bin/python scripts/download_field_data.py --species "Asian Koel" "Indian Peafowl" --per-species 5
```

Data lands in `data/field/audio/<species>/` and `data/field/images/<species>/`.

## Calibration

```bash
.venv/bin/python scripts/calibrate.py --directory data/field
```

Fits open-set and fusion thresholds on held-out species and prints the
`SECUREFEDS_*` values to put in `.env`.

## Adaption AI integration

Adaption AI is a mandatory part of this project's evaluation. You can create
an account and get an API key through the referral link:
https://adaptionlabs.ai/app/auth/referral?ref=

- Reviewer: `POST /evaluate/adaption` sends every fused result to the
  Adaption-hosted model and returns an agreement summary.
- Export: `GET /export/labels` returns expert-validated labels.
- Training: `python scripts/export_to_adaption.py` uploads labels and starts
  an AutoScientist run.
- Monitoring: `python scripts/monitor_adaption_training.py <run_id>` or
  `GET /api/adaption/run/{run_id}/status`.

##  API

See the full table in the code. Main groups:

- Ingest: `/ingest`, `/ingest/upload`, `/observations`, `/quality-report`
- Predict and preview: `/observations/{id}/predict`, `/predict/audio`, `/predict/image`, `/observations/{id}/file`, `/observations/{id}/spectrogram`
- Analyze: `/analyze`, `/analysis`, `/analysis/{id}`, `/analysis/{id}/explanation`
- Clusters: `/clusters`, `/clusters/{id}/review`, `/expert-reviews`, `/expert-labels`
- Adaption: `/evaluate/adaption`, `/evaluations`, `/export/labels`, `/api/adaption/run/{run_id}/status`
- Results: `DELETE /results` clears analysis data and keeps the database empty.

## Tests

```bash
.venv/bin/python -m pytest -q
```

22 tests cover clustering, fusion and calibration.

## License

MIT
