"""Monitor an Adaption AutoScientist training run with real-time logging.

Usage:
    python scripts/monitor_adaption_training.py <run_id> [--poll 30] [--max-hours 4]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

try:
    from adaption import Adaption
except ImportError:  # pragma: no cover
    Adaption = None  # type: ignore


def monitor_training(run_id: str, poll_interval: int = 30, max_wait_hours: float = 4.0) -> None:
    if Adaption is None:
        print("The 'adaption' package is not installed.")
        return
    client = Adaption()
    start_time = datetime.now()
    metrics_log: list[dict] = []

    print(f"Monitoring Adaption run: {run_id}")
    print(f"Poll interval: {poll_interval}s | Max wait: {max_wait_hours}h\n")

    try:
        while True:
            run = client.autoscientist.get(run_id)
            timestamp = datetime.now().isoformat()
            elapsed = (datetime.now() - start_time).total_seconds() / 60.0

            metric = {
                "timestamp": timestamp,
                "elapsed_minutes": round(elapsed, 2),
                "status": run.status,
                "iterations_completed": run.iterations_completed,
                "max_iterations": run.max_iterations,
                "best_win_rate": run.best_win_rate,
                "target_win_rate": run.target_win_rate,
                "download_available": run.download_available,
                "training_method": run.training_method,
            }
            metrics_log.append(metric)

            bar = "X" * int(run.iterations_completed) + "." * int(max(0, run.max_iterations - run.iterations_completed))
            print(f"[{timestamp}] Status: {run.status.upper():10} | Iterations: {bar} {run.iterations_completed}/{run.max_iterations}")
            if run.best_win_rate is not None:
                print(f"  Win rate: {run.best_win_rate:.1%} (target: {run.target_win_rate:.1%})")
            if run.status == "running":
                print(f"  Method: {run.training_method} | Elapsed: {elapsed:.1f} min")

            if run.status == "succeeded":
                print(f"\nSUCCESS! Training completed in {elapsed:.1f} minutes")
                print(f"   Iterations: {run.iterations_completed}/{run.max_iterations}")
                print(f"   Best win rate: {run.best_win_rate}")
                print(f"   Download available: {run.download_available}")
                break
            if run.status == "failed":
                print(f"\nFAILED: {run.error}")
                break
            if run.status == "cancelled":
                print("\nCANCELLED by user")
                break
            if elapsed > max_wait_hours * 60:
                print(f"\nTimeout after {max_wait_hours}h. Training may still be running.")
                print(f"   Resume with: monitor_adaption_training('{run_id}')")
                break

            time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\nMonitoring stopped by user")

    log_file = f"adaption_run_{run_id}_metrics.json"
    with open(log_file, "w", encoding="utf-8") as handle:
        json.dump(metrics_log, handle, indent=2)
    print(f"\nMetrics saved to: {log_file}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor an Adaption AutoScientist run")
    parser.add_argument("run_id")
    parser.add_argument("--poll", type=int, default=30)
    parser.add_argument("--max-hours", type=float, default=4.0)
    args = parser.parse_args()
    monitor_training(args.run_id, poll_interval=args.poll, max_wait_hours=args.max_hours)
    return 0


if __name__ == "__main__":
    sys.exit(main())
