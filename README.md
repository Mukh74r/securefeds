# SecureFeds — Beyond the Canopy

Biodiversity discovery platform for **OOTY HACKS 2026, Mission 02**.

SecureFeds turns raw wildlife field data (audio, images, metadata) into a
reviewed, explainable list of known species, unknown observations and noise.
It clusters similar unknowns, fuses evidence across modalities with
missing-modality fallback, and uses Adaption AI as an independent reviewer.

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
- Export labels to Adaption AI and run AutoScientist training.
- Monitor training runs from the CLI or the API.
- Download starter field data from iNaturalist.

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

## API

See the full table in the code. Main groups:

- Ingest: `/ingest`, `/ingest/upload`, `/observations`, `/quality-report`
- Predict: `/observations/{id}/predict`, `/predict/audio`, `/predict/image`
- Analyze: `/analyze`, `/analysis`, `/analysis/{id}`, `/analysis/{id}/explanation`
- Clusters: `/clusters`, `/clusters/{id}/review`, `/expert-reviews`, `/expert-labels`
- Adaption: `/evaluate/adaption`, `/evaluations`, `/export/labels`, `/api/adaption/run/{run_id}/status`

## Tests

```bash
.venv/bin/python -m pytest -q
```

22 tests cover clustering, fusion and calibration.

## License

MIT
