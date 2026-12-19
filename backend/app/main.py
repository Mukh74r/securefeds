"""FastAPI entry point. Run with: uvicorn backend.app.main:app --reload"""
from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import services
from .config import settings
from .schemas import (
    AdaptionReview,
    AnalysisResult,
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


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "audio_model": settings.audio_model, "image_model": settings.image_model}


@app.post("/ingest", response_model=IngestResult)
def ingest(directory: str | None = None) -> IngestResult:
    try:
        return services.ingest(Path(directory) if directory else None)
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


@app.get("/clusters", response_model=list[Cluster])
def clusters() -> list[Cluster]:
    return services.get_store().list_clusters()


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
