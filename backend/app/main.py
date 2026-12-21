"""FastAPI entry point. Run with: uvicorn backend.app.main:app --reload"""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

from . import media, services
from .ghost import service as ghost_service
from .config import settings
from .integrations.adaption_monitor import router as adaption_monitor_router
from .schemas import (
    AdaptionReview,
    AnalysisResult,
    ExpertReview,
    Explanation,
    AnalysisSummary,
    Cluster,
    EvaluationSummary,
    IngestResult,
    Observation,
    Prediction,
    QualityReport,
)

app = FastAPI(title="SecureFeds - Biodiversity Discovery", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(adaption_monitor_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "audio_model": settings.audio_model, "image_model": settings.image_model}


@app.post("/ingest", response_model=IngestResult)
def ingest(directory: str | None = None) -> IngestResult:
    try:
        return services.ingest(Path(directory) if directory else None)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/ingest/upload", response_model=IngestResult)
async def ingest_upload(files: list[UploadFile] = File(...)) -> IngestResult:
    """Upload audio, image and optional metadata files, then ingest them."""
    run_dir = settings.uploads_dir / uuid.uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=True)
    for upload in files:
        name = upload.filename or "file"
        dest = run_dir / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(await upload.read())
    try:
        result = services.ingest(run_dir)
        services.save_last_upload([o.id for o in result.observations])
        return result
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/observations", response_model=list[Observation])
def observations() -> list[Observation]:
    return services.get_store().list_observations()


@app.get("/quality-report", response_model=QualityReport)
def quality_report() -> QualityReport:
    report = services.get_store().get_report()
    if report is None:
        raise HTTPException(status_code=404, detail="no ingestion run yet")
    return report


@app.post("/observations/{obs_id}/predict", response_model=Prediction)
def predict_observation(obs_id: str, top_k: int | None = None) -> Prediction:
    try:
        return services.predict_observation(obs_id, top_k=top_k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown observation: {obs_id}") from exc


@app.get("/observations/{obs_id}/prediction", response_model=Prediction)
def get_prediction(obs_id: str) -> Prediction:
    prediction = services.get_store().get_prediction(obs_id)
    if prediction is None:
        raise HTTPException(status_code=404, detail="no prediction yet")
    return prediction


@app.get("/observations/{obs_id}/file")
def observation_file(obs_id: str) -> FileResponse:
    """Serve the stored audio or image file for the dashboard preview."""
    obs = services.get_store().get_observation(obs_id)
    if obs is None:
        raise HTTPException(status_code=404, detail=f"unknown observation: {obs_id}")
    try:
        return FileResponse(media.resolve_observation_file(obs))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/observations/{obs_id}/spectrogram")
def observation_spectrogram(obs_id: str) -> FileResponse:
    """Return a spectrogram PNG for an audio observation."""
    obs = services.get_store().get_observation(obs_id)
    if obs is None:
        raise HTTPException(status_code=404, detail=f"unknown observation: {obs_id}")
    if obs.source_type != "audio":
        raise HTTPException(status_code=400, detail="spectrogram needs an audio observation")
    try:
        return FileResponse(media.spectrogram_path(obs), media_type="image/png")
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/analyze", response_model=AnalysisSummary)
def analyze() -> AnalysisSummary:
    """Run noise gate, open-set novelty check and unknown clustering on all observations."""
    return services.analyze()


@app.get("/analysis", response_model=list[AnalysisResult])
def analysis() -> list[AnalysisResult]:
    return services.get_store().list_analysis()


@app.get("/analysis/{obs_id}", response_model=AnalysisResult)
def analysis_for_observation(obs_id: str) -> AnalysisResult:
    result = services.get_store().get_analysis(obs_id)
    if result is None:
        raise HTTPException(status_code=404, detail="no analysis yet")
    return result


@app.get("/analysis/{obs_id}/explanation", response_model=Explanation)
def explain_observation(obs_id: str) -> Explanation:
    try:
        return services.explain_observation(obs_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="no analysis yet") from exc


@app.get("/clusters", response_model=list[Cluster])
def clusters() -> list[Cluster]:
    return services.get_store().list_clusters()


@app.post("/clusters/{cluster_id}/review", response_model=ExpertReview)
def review_cluster(cluster_id: str, review: ExpertReview) -> ExpertReview:
    try:
        return services.review_cluster(cluster_id, review.decision, review.label, review.reviewer)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"unknown cluster: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/expert-reviews", response_model=list[ExpertReview])
def expert_reviews() -> list[ExpertReview]:
    return services.list_expert_reviews()


@app.get("/expert-labels")
def expert_labels() -> dict:
    return services.list_expert_labels()


@app.get("/export/labels")
def export_labels() -> list[dict]:
    """Export expert-validated labels joined with observation and analysis data."""
    return services.export_labels()


@app.get("/last-upload")
def last_upload() -> dict:
    ids = services.get_last_upload()
    return {"ids": ids or []}


@app.delete("/last-upload")
def clear_last_upload() -> dict:
    services.clear_last_upload()
    return {"ok": True}


@app.delete("/results")
def clear_results() -> dict:
    """Delete all stored observations and results. Source files on disk are kept."""
    services.clear_results()
    return {"ok": True}


@app.post("/evaluate/adaption", response_model=EvaluationSummary)
def evaluate_adaption() -> EvaluationSummary:
    """Send every fused result to the Adaption-hosted reviewer model for a second opinion."""
    try:
        return services.evaluate_with_adaption()
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/evaluations", response_model=list[AdaptionReview])
def evaluations() -> list[AdaptionReview]:
    return services.list_reviews()


@app.post("/predict/audio", response_model=Prediction)
async def predict_audio_file(file: UploadFile = File(...), top_k: int = 5) -> Prediction:
    suffix = Path(file.filename or "clip.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        return services.get_audio_model().predict(tmp_path, top_k=top_k)
    finally:
        tmp_path.unlink(missing_ok=True)


@app.post("/predict/image", response_model=Prediction)
async def predict_image_file(file: UploadFile = File(...), top_k: int = 5) -> Prediction:
    suffix = Path(file.filename or "frame.jpg").suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = Path(tmp.name)
    try:
        return services.get_image_model().predict(tmp_path, top_k=top_k)
    finally:
        tmp_path.unlink(missing_ok=True)


# --- Bonus Mission 02: Ghost Population --------------------------------

def _ghost_call(func):
    try:
        return func()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/ghost/overview")
def ghost_overview() -> dict:
    return _ghost_call(ghost_service.overview)


@app.post("/ghost/analyze")
def ghost_analyze() -> dict:
    return _ghost_call(ghost_service.analyze)


@app.get("/ghost/probabilities")
def ghost_probabilities(site_id: str | None = None, species_id: str | None = None,
                        wave: str | None = None, split: str | None = None) -> list[dict]:
    return _ghost_call(lambda: ghost_service.probabilities(site_id, species_id, wave, split))


@app.get("/ghost/trends")
def ghost_trends(site_id: str | None = None, region: str | None = None,
                 split: str | None = None) -> list[dict]:
    return _ghost_call(lambda: ghost_service.trends(site_id, region, split))


@app.get("/ghost/regional")
def ghost_regional() -> list[dict]:
    return _ghost_call(ghost_service.regional_summary)


@app.get("/ghost/field-plan")
def ghost_field_plan() -> dict:
    return _ghost_call(ghost_service.field_plan)


@app.get("/ghost/report", response_class=PlainTextResponse)
def ghost_report() -> PlainTextResponse:
    return _ghost_call(lambda: PlainTextResponse(ghost_service.report_text(), media_type="text/markdown"))


_DASHBOARD = Path(__file__).parent / "static" / "index.html"


@app.get("/", response_class=HTMLResponse)
def dashboard() -> HTMLResponse:
    if not _DASHBOARD.exists():
        return HTMLResponse("<h1>SecureFeds</h1><p>Dashboard not found.</p>", status_code=404)
    return HTMLResponse(_DASHBOARD.read_text(encoding="utf-8"))


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard_alias() -> HTMLResponse:
    return dashboard()
