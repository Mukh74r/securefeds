"""Test the SecureFeds Temporal workflow on a local Temporal server.

The stand-in activities call no real service. One stand-in raises on its
first call and returns on the retry.
Run from the project root:  python temporal/check.py
"""
from __future__ import annotations

try:
    import temporalio  # noqa: F401
except ImportError:
    import os
    import subprocess
    import sys
    from pathlib import Path

    _venv_root = Path(__file__).resolve().parents[1] / ".venv"
    _venv_python = _venv_root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not _venv_python.exists() or Path(sys.prefix).resolve() == _venv_root.resolve():
        raise
    if os.name == "nt":
        sys.exit(subprocess.call([str(_venv_python), *sys.argv]))
    os.execv(str(_venv_python), [str(_venv_python), *sys.argv])

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

from temporalio import activity
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

import workflows
from worker import TASK_QUEUE

calls = {"ingest": 0, "analyze": 0, "evaluate_adaption": 0, "export_labels": 0}


@activity.defn(name="ingest")
def fake_ingest(request: dict) -> dict:
    calls["ingest"] += 1
    return {"observations": [{"id": "obs-1"}, {"id": "obs-2"}]}


@activity.defn(name="analyze")
def fake_analyze() -> dict:
    calls["analyze"] += 1
    return {
        "total": 2,
        "known": 1,
        "unknown": 1,
        "noise": 0,
        "clusters": [{"id": "audio-unknown-1"}],
    }


@activity.defn(name="evaluate_adaption")
def fake_evaluate_adaption() -> dict:
    calls["evaluate_adaption"] += 1
    if calls["evaluate_adaption"] == 1:
        raise RuntimeError("simulated Adaption timeout")
    return {"model": "stand-in", "reviewed": 2, "agrees": 1, "disagrees": 1, "errors": 0}


@activity.defn(name="export_labels")
def fake_export_labels() -> list[dict]:
    calls["export_labels"] += 1
    return [{"observation_id": "obs-1", "species": "Asian Koel"}]


async def main() -> None:
    async with await WorkflowEnvironment.start_local(
        dev_server_download_version="v1.10.1",
        dev_server_startup_timeout=timedelta(minutes=1),
    ) as env:
        with ThreadPoolExecutor() as executor:
            worker = Worker(
                env.client,
                task_queue=TASK_QUEUE,
                workflows=[workflows.SecureFedsWorkflow],
                activities=[fake_ingest, fake_analyze, fake_evaluate_adaption, fake_export_labels],
                activity_executor=executor,
            )
            async with worker:
                result = await env.client.execute_workflow(
                    workflows.SecureFedsWorkflow.run,
                    {"directory": "data/field"},
                    id="securefeds-check",
                    task_queue=TASK_QUEUE,
                )

    print(json.dumps(result, indent=2))
    assert result["observations"] == 2
    assert result["analysis"]["total"] == 2
    assert result["labels"] == 1
    assert calls["ingest"] == 1
    assert calls["analyze"] == 1
    assert calls["export_labels"] == 1
    assert calls["evaluate_adaption"] == 2, (
        f"expected evaluate_adaption to run twice, got {calls['evaluate_adaption']}"
    )
    print("PASS: workflow completed; evaluate_adaption failed once and succeeded on retry (2 runs).")


if __name__ == "__main__":
    asyncio.run(main())
