"""Start one SecureFeds workflow and print its result.

Run from the project root:  python temporal/starter.py [--directory data/field]
This runs the real SecureFeds steps, including the Adaption API calls.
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

import argparse
import asyncio
import json
import uuid

from temporalio.client import Client
from temporalio.envconfig import ClientConfig

import workflows
from worker import TASK_QUEUE


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", default="data/field", help="Field data folder to ingest")
    args = parser.parse_args()

    config = ClientConfig.load_client_connect_config()
    config.setdefault("target_host", "localhost:7233")
    client = await Client.connect(**config)
    handle = await client.start_workflow(
        workflows.SecureFedsWorkflow.run,
        {"directory": args.directory},
        id=f"securefeds-{uuid.uuid4().hex[:8]}",
        task_queue=TASK_QUEUE,
    )
    print(f"Started workflow {handle.id}; watch it at http://localhost:8233", flush=True)
    result = await handle.result()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
