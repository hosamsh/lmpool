# `lmpool-resilience` user guide

[Guide index](../../../README.md) · [Setup](../../../.process/SETUP.md) · [Glossary](../../../.process/SETUP.md#terms)

Generic resilience primitives for async calls. This package uses only the
Python standard library and needs no LLM provider or configuration file.

## 1. Install and make a retried call

```bash
uv add lmpool-resilience
```

`retry_with_failover` passes `(candidate, attempt_number)` to an async
callable. Attempts start at 1; `max_attempts` applies **per candidate**. Save
`retry.py` and run `uv run python retry.py`. This deterministic local example
simulates one transient failure; no network or provider credentials are needed.

<!-- doc-test: script=retry.py -->
```python
import asyncio
import sys
from lmpool_resilience import RetryPolicy, retry_with_failover

async def fetch(candidate: str, attempt: int) -> str:
    if candidate == "primary" and attempt == 1:
        raise TimeoutError("Simulated transient failure")
    return f"{candidate}: accepted on attempt {attempt}"

async def main():
    result = await retry_with_failover(
        ("primary", "backup"), fetch,
        policy=RetryPolicy(max_attempts=3, backoff_seconds=0),
        operation_name="fetch record",
    )
    sys.stdout.write(result + "\n")
    return result

if __name__ == "__main__":
    result = asyncio.run(main())
```

Expected output: `primary: accepted on attempt 2`. Replace `fetch` with your
async operation; use `asyncio.to_thread` for a blocking library call. The later
extension fragments require your application's `candidates`, `call` and
`call_primary` functions and run inside an async function.

Exhaustion
raises `RetryExhaustedError`; its `failures` tuple preserves each failed
attempt. Set `allow_failover=False` to use only the first candidate.
The message reports actual total attempts and counts per candidate in dispatch
order, so a structural rejection after one call is reported as one attempt even
when `max_attempts` is larger. Its last-failure summary includes the exception
type by default, without copying a foreign exception body into logs. Hosts can
provide `describe_failure=` for a deliberately safe operational description;
the original normalized failures remain available for explicit inspection.

## 2. Classify failures and tune retry

An exception with `classification = FailureKind.STRUCTURAL` or `REJECTED`
skips further attempts on that candidate. Unclassified exceptions default to
`TRANSIENT`. You can make host exceptions explicit:

```python
from lmpool_resilience import FailureKind, build_classifier

classifier = build_classifier(((ValueError, FailureKind.STRUCTURAL),))
result = await retry_with_failover(
    candidates, call, classify=classifier,
    policy=RetryPolicy(
        max_attempts=3, backoff_seconds=0.2,
        backoff_multiplier=2, max_backoff_seconds=5, jitter_ratio=0.1,
    ),
)
```

For adapter boundaries, `normalize` converts foreign exceptions before
classification, `stop_candidate_types` skips retries after known refusals,
and `exhausted_error` chooses the terminal exception type. Invalid
`classification` attributes raise `FailureClassificationError`.

## 3. Gate candidates with a circuit breaker

```python
from lmpool_resilience import CircuitBreakerPolicy, FailureKind, HealthRegistry

health = HealthRegistry(CircuitBreakerPolicy(transient_threshold=2))
admission = health.try_admit("primary")
if admission.allowed:
    try:
        await call_primary()
    except TimeoutError:
        health.record_failure("primary", FailureKind.TRANSIENT)
        raise
    else:
        health.record_success("primary")
    finally:
        if admission.probe:
            health.release_probe("primary")
```

Check `health.status("primary")` for availability, cooldown, ejection, and
probe state; `health.snapshot()` summarizes every candidate. A tripped
circuit cools, then admits one half-open probe. Configure cooldown growth,
ejection thresholds, recovery streak, and optional `ejection_seconds` on
`CircuitBreakerPolicy`. The registry is local to your application: retain it
across calls that should share health state.
An optional `retry_after` passed to `record_failure` must be a finite,
nonnegative number. Invalid hints raise `ValueError` before health state
changes; valid provider guidance can extend a cooldown beyond the local cap.

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| `RetryExhaustedError` | The exception's `failures` tuple and each failure classification | Correct permanent request/configuration failures; increase retries only for transient failures |
| Candidate unavailable | Candidate health and your `CircuitBreakerPolicy` | Respect cooldown/probe admission; retain the application-owned registry across calls |
| More calls than expected | Attempts per candidate and number of candidates | Budget for per-candidate retry attempts plus failover |

This dependency-free library needs no worker or run database.

[Guide index](../../../README.md) · [Next: lmpool](../../lmpool/docs/guide.md)
