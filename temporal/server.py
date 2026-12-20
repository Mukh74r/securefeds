"""Run a local Temporal dev server with its Web UI for SecureFeds.

Run from the project root:  python temporal/server.py
Development only: the server keeps workflow history in memory.
Stop it with Ctrl+C or SIGTERM.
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
import signal
from datetime import timedelta

from temporalio.testing import WorkflowEnvironment


async def main() -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except (NotImplementedError, RuntimeError):
            pass

    env = await WorkflowEnvironment.start_local(
        dev_server_download_version="v1.10.1",
        dev_server_startup_timeout=timedelta(minutes=1),
        port=7233,
        ui=True,
        ui_port=8233,
    )
    print("Temporal dev server is running. Web UI: http://localhost:8233", flush=True)
    try:
        await stop.wait()
    finally:
        await env.shutdown()


if __name__ == "__main__":
    asyncio.run(main())
