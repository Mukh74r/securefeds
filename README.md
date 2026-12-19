# SecureFeds — Beyond the Canopy

Biodiversity discovery platform for OOTY HACKS 2026, Mission 02.

## Step 1 (done)

- Project skeleton (FastAPI backend, `backend/app/`)
- Data ingestion for audio, images and metadata (`backend/app/ingest/`)
  - Format checks, content-hash de-duplication, missing-value cleaning
  - Metadata table mapping with alias columns (CSV / JSON / JSONL)
  - Data quality report
- First models (`backend/app/ml/`)
  - Audio: Audio Spectrogram Transformer (AudioSet labels) → top-5 labels + confidence
  - Image: ViT (ImageNet labels) → top-5 labels + confidence
- SQLite store for observations and predictions (`backend/app/store.py`)

## Step 2 (done)

- **Open-set novelty detection** (`backend/app/analysis/novelty.py`)
  - Uses three signals: model confidence, normalised entropy of the label
    distribution, and cosine distance to labelled examples of known species.
  - Blends them into a novelty score from 0 (looks known) to 1 (looks new).
  - Marks an observation `unknown` when any rule fires. It never forces a
    species label on an unknown observation.
- **Noise rejection** (`backend/app/analysis/noise.py`)
  - Audio: silence (RMS), clipping, and flat noise-like spectrum (spectral
    flatness). Wind, rain and static are rejected before the model call.
  - Images: too dark or bright, blank, over-exposed, or blurry (Laplacian
    sharpness).
  - Each rejection returns a plain-language reason.
- **Clustering of unknowns** (`backend/app/analysis/cluster.py`)
  - Groups unknown observations that are close in embedding space, separately
    for audio and images (average-linkage hierarchical clustering on cosine
    distance).
  - Groups smaller than `SECUREFEDS_CLUSTER_MIN_SIZE` stay unclustered.
  - Each cluster reports size, members, model confidence and coherence (mean
    pairwise cosine similarity).
- **Caching and API:** features (labels, embedding, noise checks) are cached in
  SQLite. New endpoints: `POST /analyze`, `GET /analysis`,
  `GET /analysis/{id}`, `GET /clusters`.
- **Demo:** `.venv/bin/python scripts/make_samples.py` then
  `.venv/bin/python scripts/demo_step2.py`.

## Step 3 (done)

- **Evidence fusion** (`backend/app/analysis/fusion.py`)
  - Each observation gets content evidence (audio or image model) and metadata
    evidence (field label, or a weak site/habitat hint from labelled records).
  - Content support for a species is the cosine similarity to its known
    examples. The two sources are weighted (content 0.6, metadata 0.4) into one
    fused confidence per candidate species.
  - An observation is `known` only when the fused confidence reaches
    `SECUREFEDS_FUSION_MIN_CONFIDENCE` (default 0.55). A conflicting metadata
    label lowers the confidence (multiplied by 0.5).
  - Each result lists the evidence items, the reasons, the best weak candidate
    (`suggested_label`), and the fusion mode.
- **Missing-modality fallback**
  - No metadata: the observation is scored from content only (`content_only`).
  - No usable content (noise gate rejection, unreadable file): scored from
    metadata only (`metadata_only`). A noise rejection always stays `noise`.
  - No modality at all: `none`, status stays `unknown`.
  - Fallback confidence is multiplied by `SECUREFEDS_FUSION_FALLBACK_SCALE`
    (default 0.6).
- **Adaption AI review** (`backend/app/integrations/adaption.py`)
  - Uses an Adaption-hosted model (`SECUREFEDS_ADAPTION_MODEL`, default
    `gemma-4-31b-it`) as an independent reviewer.
  - The reviewer gets the evidence and the decision rules, but not our final
    status. Its verdict is compared with ours and saved.
  - New endpoints: `POST /evaluate/adaption`, `GET /evaluations`.
- **Demo:** `.venv/bin/python scripts/demo_step3.py`
  (`--no-adaption` skips the review). Sample data now has a call without
  metadata (`bird_chirp_03.wav`, content-only fallback) and a labelled but
  too-quiet call (`bird_chirp_04_quiet.wav`, metadata-only fallback).

## Step 4 (done)

- **Explainability** (`backend/app/explain.py`)
  - Each analysis result now carries a plain-language `explanation` field that
    states the decision, the signals (confidence, entropy, novelty score,
    similarity), the modalities used and missing, fallback use, cluster and the
    Adaption reviewer verdict.
  - New endpoint `GET /analysis/{id}/explanation` returns the explanation plus
    the raw signals, reasons, fusion reasons, evidence items, cluster and
    Adaption review in one call.
- **Dashboard** (`backend/app/static/index.html`, served at `/`)
  - Single page with summary cards, an observations table, a detail panel,
    cluster list and Adaption evaluation summary.
  - Buttons run ingestion, analysis and Adaption review without leaving the page.
  - No build step; vanilla HTML, CSS and JavaScript.

## Step 5 (done)

- **Expert review loop** (`backend/app/services.py`, `/clusters/{id}/review`)
  - A reviewer confirms or rejects each unknown cluster.
  - On confirm, a species label is saved for every member observation as a
    new known example. The next `POST /analyze` run uses them as references,
    so confirmed clusters become known species.
  - Reviews and labels persist in SQLite (`expert_reviews`, `expert_labels`).
  - The dashboard gains confirm/reject controls on each cluster.

## Run

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r backend/requirements.txt
.venv/bin/python scripts/make_samples.py     # create sample data in data/samples
.venv/bin/python scripts/demo_step1.py       # ingest + predict, print results
.venv/bin/uvicorn backend.app.main:app --reload --port 8000
```

First run downloads the two models from Hugging Face (about 400 MB).

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Service and model names |
| POST | `/ingest?directory=...` | Scan a folder, save observations and quality report |
| POST | `/ingest/upload` | Upload audio/image (and optional metadata) files, then ingest |
| GET | `/observations` | List ingested observations |
| GET | `/quality-report` | Last ingestion quality report |
| POST | `/observations/{id}/predict?top_k=5` | Run the right model for this observation |
| GET | `/observations/{id}/prediction` | Saved prediction |
| POST | `/predict/audio` | Upload an audio file, get predictions |
| POST | `/predict/image` | Upload an image file, get predictions |
| POST | `/analyze` | Run noise gate, novelty check and clustering on all observations |
| GET | `/analysis` | Analysis result for every observation |
| GET | `/analysis/{id}` | Analysis result, reasons and noise metrics for one observation |
| GET | `/analysis/{id}/explanation` | Plain-language explanation and full signal breakdown for one observation |
| GET | `/clusters` | Groups of unknown observations |
| POST | `/clusters/{id}/review` | Expert confirms or rejects an unknown cluster; on confirm, saves the label as a new known example |
| GET | `/expert-reviews` | Saved expert reviews |
| GET | `/expert-labels` | Expert-provided species labels keyed by observation id |
| POST | `/evaluate/adaption` | Send every fused result to the Adaption reviewer, return the agreement summary |
| GET | `/evaluations` | Saved Adaption reviews |
| GET | `/` | Simple results dashboard |

## Settings (environment variables)

- `SECUREFEDS_DATA_DIR` — data folder (default `./data`)
- `SECUREFEDS_AUDIO_MODEL` — Hugging Face audio model name
- `SECUREFEDS_IMAGE_MODEL` — Hugging Face image model name
- `SECUREFEDS_DEVICE` — `auto`, `cpu` or `cuda`
- `SECUREFEDS_TOP_K` — number of labels to return (default 5)
- `ADAPTION_API_KEY` — Adaption AI key (used for the reviewer)
- `SECUREFEDS_ADAPTION_MODEL` — Adaption-hosted reviewer model (default `gemma-4-31b-it`)
- `SECUREFEDS_ADAPTION_TIMEOUT`, `SECUREFEDS_ADAPTION_WORKERS` — reviewer timeout in seconds (default 60) and parallel calls (default 2; raise it only if your Adaption rate limit allows)
- `SECUREFEDS_KNOWN_MIN_CONFIDENCE` — minimum top-1 confidence for `known` (default 0.25)
- `SECUREFEDS_KNOWN_MAX_ENTROPY` — maximum normalised entropy for `known` (default 0.85)
- `SECUREFEDS_KNOWN_MAX_DISTANCE` — maximum cosine distance from a known example (default 0.04)
- `SECUREFEDS_NOVELTY_THRESHOLD` — novelty score that marks an observation `unknown` (default 0.55)
- `SECUREFEDS_CLUSTER_DISTANCE_AUDIO` / `..._IMAGE` — cosine distance limit inside a cluster (default 0.03 / 0.40)
- `SECUREFEDS_CLUSTER_MIN_SIZE` — smallest group reported as a cluster (default 2)
- `SECUREFEDS_NOISE_MAX_FLATNESS` — audio flatness limit (default 0.03)
- `SECUREFEDS_NOISE_MIN_RMS`, `SECUREFEDS_NOISE_MAX_CLIPPING` — audio silence and clipping limits
- `SECUREFEDS_IMAGE_MIN_BRIGHTNESS`, `..._MAX_BRIGHTNESS`, `..._MIN_CONTRAST`, `..._MIN_SHARPNESS`, `..._MAX_CLIPPED` — image noise limits

- `SECUREFEDS_FUSION_WEIGHT_CONTENT` / `..._WEIGHT_METADATA` — fusion weights (default 0.6 / 0.4)
- `SECUREFEDS_FUSION_CONTEXT_SCALE` — weight of a site/habitat hint (default 0.5)
- `SECUREFEDS_FUSION_MIN_CONFIDENCE` — fused confidence needed for `known` (default 0.55)
- `SECUREFEDS_FUSION_FALLBACK_SCALE` — confidence factor when one modality is missing (default 0.6)
- `SECUREFEDS_FUSION_CONFLICT_PENALTY` — factor when the metadata label conflicts with content (default 0.5)
- `SECUREFEDS_AUDIO_TEMPERATURE` / `SECUREFEDS_IMAGE_TEMPERATURE` — softmax temperature for confidence calibration (default 1.0; raise it to soften overconfident scores)

Threshold defaults fit the current AST / ViT embeddings on the sample data.
Re-tune them when you add field recordings or swap the models.

## Calibration

Confidence scores are plain softmax and the thresholds fit the sample data.
To calibrate on real field data:

```bash
.venv/bin/python scripts/calibrate.py --directory data/field
```

The folder must follow the sample layout (audio/images plus `metadata.csv`
with a `species` column). The script holds out a fraction of the species as
"unknown", fits open-set and fusion thresholds to maximise F1, and writes
`data/calibration.json` plus the recommended `SECUREFEDS_*` env vars.
Apply those values in `.env` and re-run ingestion and analysis.

## Notes for the next step

- The audio and image models give broad labels from AudioSet and ImageNet.
  Swap in wildlife-specific models (BirdNET/Perch, MegaDetector/SpeciesNet) behind
  the same `AudioClassifier` / `ImageClassifier` interface.
- Confidence scores are plain softmax. Calibration and open-set thresholds come next.
