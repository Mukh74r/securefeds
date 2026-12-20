"""Run a Temporal worker for the SecureFeds workflow.

Run from the project root:  python temporal/worker.py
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
from concurrent.futures import ThreadPoolExecutor

from temporalio.client import Client
from temporalio.envconfig import ClientConfig
from temporalio.worker import Worker

import activities
import workflows

TASK_QUEUE = "securefeds"

ACTIVITIES = [
    activities.ingest,
    activities.analyze,
    activities.evaluate_adaption,
    activities.export_labels,
]


async def main() -> None:
    config = ClientConfig.load_client_connect_config()
    config.setdefault("target_host", "localhost:7233")
    client = await Client.connect(**config)
    with ThreadPoolExecutor() as executor:
        worker = Worker(
            client,
            task_queue=TASK_QUEUE,
            workflows=[workflows.SecureFedsWorkflow],
            activities=ACTIVITIES,
            activity_executor=executor,
        )
        print(f"Worker started on task queue '{TASK_QUEUE}'. Press Ctrl+C to stop.", flush=True)
        await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
