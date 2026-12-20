"""Temporal workflow for the SecureFeds field-data pipeline.

The workflow is deterministic: it only calls activities, never the models,
the database or the Adaption API directly.
"""
from __future__ import annotations

from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    import activities


@workflow.defn
class SecureFedsWorkflow:
    @workflow.run
    async def run(self, request: dict[str, Any]) -> dict[str, Any]:
        directory = request.get("directory", "data/field")
        ingest_result = await workflow.execute_activity(
            activities.ingest,
            {"directory": directory},
            start_to_close_timeout=timedelta(minutes=5),
            retry_policy=RetryPolicy(maximum_attempts=5),
        )
        analysis = await workflow.execute_activity(
            activities.analyze,
            start_to_close_timeout=timedelta(minutes=15),
            retry_policy=RetryPolicy(maximum_attempts=5),
        )
        evaluation = await workflow.execute_activity(
            activities.evaluate_adaption,
            start_to_close_timeout=timedelta(minutes=15),
            retry_policy=RetryPolicy(maximum_attempts=5),
        )
        labels = await workflow.execute_activity(
            activities.export_labels,
            start_to_close_timeout=timedelta(minutes=2),
            retry_policy=RetryPolicy(maximum_attempts=5),
        )
        return {
            "observations": len(ingest_result.get("observations", [])),
            "analysis": {
                "total": analysis.get("total"),
                "known": analysis.get("known"),
                "unknown": analysis.get("unknown"),
                "noise": analysis.get("noise"),
                "clusters": len(analysis.get("clusters", [])),
            },
            "evaluation": {
                "model": evaluation.get("model"),
                "reviewed": evaluation.get("reviewed"),
                "agrees": evaluation.get("agrees"),
                "disagrees": evaluation.get("disagrees"),
                "errors": evaluation.get("errors"),
            },
            "labels": len(labels),
        }
