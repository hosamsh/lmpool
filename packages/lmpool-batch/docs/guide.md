# `lmpool-batch` user guide

[Guide index](../../../README.md) · [Setup](../../../.process/SETUP.md) · [Glossary](../../../.process/SETUP.md#terms)

Contents: [1. Install and configure a batch pool](#1-install-and-configure-a-batch-pool) · [2. Preview and wait for a result](#2-preview-and-wait-for-a-result) · [3. Submit now and reattach later](#3-submit-now-and-reattach-later) · [4. Advanced batch behavior](#4-advanced-batch-behavior) · [Troubleshooting and next steps](#troubleshooting-and-next-steps)

`lmpool-batch` owns provider batch planning, submission, polling, cancellation,
result assembly, and snapshots. It uses ordinary `lmpool` requests and
responses; provider work may remain queued for hours.

## 1. Install and configure a batch pool

```bash
uv add lmpool-batch "lmpool-providers[openai]"
export OPENAI_API_KEY=...  # for the OpenAI batch adapter
```

Save `batch-pool.yaml` with a batch-capable model:

<!-- doc-test: pool=batch-pool.yaml -->
```yaml
kind: batch
models:
  - name: batch-mini
    provider: openai
    model: gpt-4o-mini
    limits: {context_window: 128000, max_output_tokens: 16384, max_parallel_requests: 1}
    pricing:
      input_per_1m: 0.15
      output_per_1m: 0.60
      batch_input_per_1m: 0.075
      batch_output_per_1m: 0.30
    batch:
      limits: {max_requests_per_batch: 50000, max_input_bytes: 200000000}
tokenization: {kind: heuristic, chars_per_token: 4}
batch:
  polling_interval_seconds: 30
  completion_timeout_seconds: 86400
  max_transient_poll_failures: 100
  max_structural_failures: 3
```

Check current provider limits and prices. Every model in a batch pool needs
batch configuration and a provider with batch capability. Core
`lmpool.load_pool` handles online pools; import `load_pool` from
`lmpool_batch.pool` for this file.

Batch pools also consume presence-aware request defaults. For example, add
`request_defaults: {max_output_tokens: 256}` alongside `kind` and `models`.
An omitted request cap inherits it; an explicit cap overrides it, and `null`
clears it to the owner's reservation. Configure direct pools in their pool file
or typed `PoolConfig`; direct loaders do not discover `lmpool.yaml`. Durable
jobs consume [workspace defaults](../../lmpool-runs/docs/configuration.md#create-and-use-a-workspace)
through runs. Put batch-only defaults under `pool_defaults.kinds.batch`, and
online-only retry/breaker/capacity-wait/decision controls under `.kinds.online`.

### Anthropic Message Batches

`provider: anthropic` models run on the Message Batches API with the online
credentials (`ANTHR_API_KEY` or `ANTHROPIC_API_KEY`). Batch usage costs 50% of
standard prices; cache reads take `batch_cached_input_per_1m` when set:

```yaml
kind: batch
models:
  - name: batch-haiku
    provider: anthropic
    model: claude-haiku-5-5
    limits: {context_window: 100000, max_output_tokens: 4096, max_parallel_requests: 1}
    pricing:
      input_per_1m: 0.10
      output_per_1m: 0.50
      batch_input_per_1m: 0.05
      batch_output_per_1m: 0.25
    batch:
      limits: {max_requests_per_batch: 100000}
tokenization: {kind: heuristic, chars_per_token: 4}
```

- Each request is the same payload an online call sends. One provider batch
  holds at most 100,000 requests and 256 MB; lower configured limits win.
- Current Claude models think by default, and thinking tokens count toward
  `max_output_tokens`. Leave headroom: a budget spent on thinking fails its
  item with `reached max_tokens before any text`, Anthropic still bills those
  tokens, and run cost includes that spend. Set `provider_options:
  {effort: low}` on the model to reduce thinking; the runnable sample below
  uses a 512-token budget.
- `provider_options: {prompt_cache: 1h}` caches the shared prefix across the
  batch's requests; batches can run longer than five minutes, so the 1-hour
  lifetime usually pays off. Set `cache_write_input_per_1m` and
  `batch_cache_write_input_per_1m` (cache discounts stack with batch prices).
- Results arrive in any order and are matched by custom id. A malformed row
  fails only its own item.
- An ended batch always settles as completed, so successes billed before a
  cancellation or the 24-hour expiry are kept. Errored, canceled and expired
  requests are unbilled item failures that move to the next candidate.
- Anthropic batches carry no caller metadata, so ordinary recovery cannot
  reattach a lost reference. If a process stops after Anthropic accepts a
  batch and before the snapshot records it, recovery submits that shard again;
  the first batch still runs and bills. Durable users can inspect recent active
  unreferenced batches with `lmpool batches orphans`; it cannot prove a listed
  batch belongs to lmpool, so cancellation always requires an exact operator-
  selected ID. OpenAI and Azure batches are found by submission key.

Start from the [Anthropic batch pool template](templates/anthropic_batch_pool.yaml);
persist the snapshot and repeat `resume` until it reports `completed`.

## 2. Preview and wait for a result

Save `complete_batch.py` beside `batch-pool.yaml`. Run
`uv run python complete_batch.py` for a live submission that may wait for hours.

<!-- doc-test: script=complete_batch.py -->
```python
import asyncio
import sys
from lmpool import CompletionRequest, Message, Part
from lmpool_batch.pool import load_pool

request = CompletionRequest(
    messages=(Message.system("Summarize each item."),),
    parts=(Part(id="one", content="First document"),),
    max_output_tokens=100,
)
async def main():
    async with load_pool("batch-pool.yaml") as pool:
        preview = pool.explain(request)  # plan and batch cost, no submission
        response = await pool.complete(request)  # poll until done or timeout
        sys.stdout.write(response.items["one"].content + "\n")
        return response

if __name__ == "__main__":
    response = asyncio.run(main())
```

`pool.additional_input_capacity(...)` and
`lmpool_batch.pool.additional_input_capacity_from_config`
size work against the batch model view. `pool.complete` suits a process that
can wait; it raises a typed batch error on failure or deadline. A completion
deadline does not cancel remote work: persist the error's snapshot and reattach
or cancel explicitly. Prefer the following procedure when the process may exit.

## 3. Submit now and reattach later

For long jobs, persist the **write-ahead snapshot before** the first provider
call. Save `batch_operation.py` beside `complete_batch.py` and `batch-pool.yaml`.
Importing the request does not run the completion script.

<!-- doc-test: file=batch_operation.py -->
```python
import asyncio
import sys
from pathlib import Path
from complete_batch import request
from lmpool_batch.models import BatchJobSnapshot
from lmpool_batch.pool import load_pool

path = Path("batch-snapshot.json")

def save_snapshot(snapshot: BatchJobSnapshot, *, create: bool = False) -> None:
    if create:
        # Exclusive creation refuses to overwrite an existing operation.
        with path.open("x", encoding="utf-8") as output:
            output.write(snapshot.to_json())
    else:
        temporary = path.with_suffix(".tmp")
        temporary.write_text(snapshot.to_json(), encoding="utf-8")
        temporary.replace(path)

async def main(command: str):
    async with load_pool("batch-pool.yaml") as pool:
        if command == "submit":
            operation = await asyncio.to_thread(pool.prepare_submission, request)
            await asyncio.to_thread(save_snapshot, operation.snapshot, create=True)
        elif command == "resume":
            saved_json = await asyncio.to_thread(path.read_text, encoding="utf-8")
            saved = BatchJobSnapshot.from_json(saved_json)
            operation = pool.attach(saved)
        else:
            raise ValueError("Use submit or resume")
        try:
            snapshot = await operation.refresh()
        finally:
            await asyncio.to_thread(save_snapshot, operation.snapshot)
        sys.stdout.write(snapshot.status + "\n")
        if snapshot.status == "completed":
            sys.stdout.write(operation.result().items["one"].content + "\n")
        return snapshot

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: batch_operation.py submit|resume")
    snapshot = asyncio.run(main(sys.argv[1]))
```

Submit once, then repeat only the resume command in later processes:

```bash
uv run python batch_operation.py submit
uv run python batch_operation.py resume
uv run python batch_operation.py resume
```

The command prints `running` while queued and `completed` followed by the summary
when ready. Resume only loads and attaches; it preserves the operation identity.
A second submit raises `FileExistsError` before any provider call. Do not delete
the snapshot to recover pending work. Use a separate directory for a new job.
Run one process per snapshot at a time; this file example does not coordinate
concurrent writers. After a refresh error the latest snapshot is still saved;
inspect the error before deciding whether to retry resume or cancel.

Inspect `snapshot.status` and persist it even while it is `running`; no accepted
text is available then. At `completed`, `operation.result().items["one"].content`
contains the accepted summary. Failed items are failures, not empty summaries.
For example, a running snapshot can become a completed snapshot with an item
`{"one": "A summary of the first document."}`; remote timing and text vary.

For cancellation,
persist `operation.request_cancellation()` first, then call and persist
`await operation.cancel()`. `attach_for_cancellation(snapshot)` supports a
stored batch whose pool planning config has since changed. Closing a local
pool does not cancel remote batches.

## 4. Advanced batch behavior

The engine shards requests under provider limits, submits the provider's
exact encoded request lines, reconciles per-item failures, validates accepted
results, and assembles a normal `CompletionResponse`. Custom providers
implement `lmpool.batch.protocol.BatchBackend`, including `encode_request_line`, and
register their capability through a `ProviderAdapter`. For durable workers,
leases, and a SQLite run history, use [lmpool-runs](../../lmpool-runs/docs/guide.md).

The top-level `batch:` block controls engine polling:

| Field | Default | Meaning |
|---|---|---|
| `polling_interval_seconds` | `30` | Delay between polls in `pool.complete`, and the durable worker's deferred wakeup interval |
| `completion_timeout_seconds` | `86400` | Deadline measured from the write-ahead snapshot's creation time; direct completion raises `BatchNotCompleteError` with the snapshot when pending work exceeds it |
| `max_transient_poll_failures` | `100` | Consecutive transient refresh failure ceiling for direct completion and durable runs; a successful refresh resets the count |
| `max_structural_failures` | `3` | Structural observation failure ceiling before cancellation/settlement |

At the failure ceiling, the durable worker settles remote work through
cancellation and records a failure rather than polling indefinitely. This
ceiling is captured by the batch engine; direct `operation.refresh()` callers
handle its exceptions and persist the attached/latest snapshot themselves.
The direct `pool.complete` loop enforces the transient ceiling and deadline.
The durable worker settles expired provider work through cancellation.
A direct completion deadline does not cancel remote work: persist the error's
snapshot and explicitly reattach or cancel the operation as appropriate.
The direct deadline also bounds an in-flight awaited refresh; cancelling that
local wait preserves write-ahead intent and never calls remote cancellation.
Permanent provider errors fail without consuming a transient polling allowance.
All fields must be positive; failure thresholds are integers.
Polling failure counts are separate from online per-candidate retry attempts.

Snapshot schema 3 records the requested output cap, finish reason and reasoning
token count on each attempt. Older snapshots require their matching build.
Batch accepts `reasoning_effort` and rejects enabled `output_token_expansion`.
Set `max_output_tokens` before submission.

Snapshots capture effective completion lifetime and both failure thresholds at
submission. Reattachment uses those settings even if current pool
defaults change. Polling cadence remains operational. Direct `pool.complete`
accepts `validator_id` with its validator and settles work at the transient ceiling.
A local completion deadline still raises with the snapshot without cancelling
remote work. Online retry/breaker/execution/decision-default blocks and active
streaming/request timeouts are rejected before batch work.

## Pool configuration reference

Batch pools use core's [shared pool and request fields](../../lmpool/docs/configuration.md#pool-and-request-settings).
Each model also requires `models[].batch`. Place batch-only defaults under
`pool_defaults.kinds.batch`; online retry, breaker, capacity-wait and decision
blocks, active streaming and request deadlines are rejected.

| Path | Default or required value | When to set it |
|---|---|---|
| `batch` and `models[].batch.limits` | Batch pools only | Polling, captured lifetime/failure thresholds and provider submission limits; see the [batch option table](guide.md#4-advanced-batch-behavior) |

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| Snapshot is `submitted` or `running` | `snapshot.status` and stored provider refs | Keep the snapshot; repeat the resume command to refresh, without submitting again |
| Second submit raises `FileExistsError` | Existing `batch-snapshot.json` | Resume that operation; use a separate directory for genuinely new work |
| Attach rejects pool/validator identity | Typed mismatch exception and original config/validator | Restore matching configuration and validator; use `attach_for_cancellation` only to cancel incompatible stored work |
| Direct completion deadline | Error's snapshot | Persist and reattach or explicitly cancel; local close/deadline does not cancel remote work |

For durable workers only, see [run recovery](../../lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery).

[Guide index](../../../README.md) · [Next: lmpool-runs](../../lmpool-runs/docs/guide.md)

