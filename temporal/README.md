# Temporal workflow for SecureFeds

## What Temporal does

When a step fails, Temporal retries it. When the process crashes, the workflow resumes from the last saved step instead of starting over. Temporal calls this durable execution, and it is open source (MIT).

## The process: field-data pipeline

The process is the SecureFeds field-data pipeline in `backend/app/services.py`
(`ingest`, `analyze`, `evaluate_with_adaption`, `export_labels`). It is long,
uses model downloads, a local database and the Adaption API, so it is the most
failure-prone multi-step process in this project. The workflow calls the
existing functions unchanged.

Steps as numbered activities in `temporal/activities.py`:

1. `ingest` — calls `services.ingest(directory)`. Scans the folder and saves
   observations and the quality report. Retries absorb transient file-read and
   model-loading errors.
2. `analyze` — calls `services.analyze()`. Runs the noise gate, Open-set
   novelty, evidence fusion and unknown clustering. Retries absorb model
   download failures and transient compute errors.
3. `evaluate_adaption` — calls `services.evaluate_with_adaption()`. Sends each
   analysis result to the Adaption reviewer model. Retries absorb rate limits
   (HTTP 429), timeouts and 5xx errors from the API.
4. `export_labels` — calls `services.export_labels()`. Joins expert-validated
   labels with observation and analysis data. Retries absorb transient
   database errors.

## Files

- `temporal/activities.py` — one `@activity.defn` function per step. Each
  function imports the SecureFeds service inside its body, so the module loads
  without the app's dependencies.
- `temporal/workflows.py` — `SecureFedsWorkflow`. Runs the four activities in
  order with `workflow.execute_activity`, a start-to-close timeout and
  `RetryPolicy(maximum_attempts=5)`. Workflow code is deterministic: it does
  no network, file, database or model calls; each is an activity.
- `temporal/worker.py` — connects a `Client` and runs a `Worker` on the
  `securefeds` task queue, with a `ThreadPoolExecutor` for the blocking
  service functions.
- `temporal/starter.py` — connects a `Client`, starts one
  `SecureFedsWorkflow` and prints its result.
- `temporal/server.py` — starts a local Temporal dev server (port 7233) with
  its Web UI (port 8233). Development only: workflow history stays in memory.
- `temporal/check.py` — test on a local Temporal server with stand-in
  activities that call no real service. One stand-in raises on its first
  call, then returns. The test asserts that the workflow completed and that
  the activity ran twice.

## How to run it

Run from the project root, with the app's packages installed beside
`temporalio`. Use `python3` on Linux if `python` is not available.

```bash
python temporal/server.py
```

Open http://localhost:8233 for the Web UI. Leave the server running.

In two more terminals:

```bash
python temporal/worker.py
python temporal/starter.py --directory data/field
```

`starter.py` runs the real steps and their API calls. It needs the same `.env`
as the app, including `ADAPTION_API_KEY` for the `evaluate_adaption` step.
The Web UI at http://localhost:8233 shows each step, its result and any
retries.

## Retries and idempotency

A retry can repeat a step.

- `ingest` and `analyze` overwrite stored rows by observation id, so a repeat
  gives the same result.
- `evaluate_adaption` calls the Adaption chat API; that API takes no
  idempotency key. A retry makes the API calls again and overwrites the saved
  reviews. No secret, token or password hash is passed to or saved by the
  workflow; the API key stays in the app's settings.
- `export_labels` only reads data.

## Not wired into the app

The FastAPI app does not use the workflow yet, and no app code was changed.
The app keeps using its own routes until you start the workflow yourself, as
`starter.py` does.

## Test

```bash
python temporal/check.py
```

## Learn more

Temporal's Python tutorials: https://learn.temporal.io/getting_started/python/
