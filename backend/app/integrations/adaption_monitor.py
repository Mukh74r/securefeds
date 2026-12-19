"""FastAPI helpers to monitor Adaption AutoScientist runs."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException

router = APIRouter(prefix="/api/adaption", tags=["adaption"])


def _client():
    from . import adaption as adaption_mod

    if not adaption_mod.is_configured():
        raise HTTPException(status_code=503, detail="ADAPTION_API_KEY is not set")
    return adaption_mod.make_client()


@router.get("/run/{run_id}/status")
def get_training_status(run_id: str) -> dict:
    client = _client()
    try:
        run = client.autoscientist.get(run_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "run_id": run_id,
        "status": run.status,
        "iterations": f"{run.iterations_completed}/{run.max_iterations}",
        "win_rate": run.best_win_rate,
        "target_win_rate": run.target_win_rate,
        "download_available": run.download_available,
        "training_method": run.training_method,
        "error": run.error,
    }


@router.post("/run/{run_id}/cancel")
def cancel_training(run_id: str) -> dict:
    client = _client()
    try:
        client.autoscientist.cancel(run_id)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"cancelled": True, "run_id": run_id}
