# lmpool
Key feature here is using **model bonding** to execute large jobs reliably. 

This project can be used to map/split the job into work pieces that fit each model's context window, distribute it across a pool of language/decision models according to available capacity, and reduce or combine results where the task requires it. Each model still keeps its own limits but the bond can work together to absorb more.

Control the cost of large jobs with preflight estimates, price-aware scheduling and selective reruns. For repeated prompts, [compare cache savings](packages/lmpool/docs/guide.md#comparing-cache-savings) before opting into cache-aware scheduling.

The project is split into packages under `packages/<name>/src/`.

| Package | Purpose |
|---|---|
| [lmpool](packages/lmpool/README.md) | Model bonding: planning, splitting, concurrent scheduling, quotas and result reduction. |
| [lmpool-providers](packages/lmpool-providers/README.md) | Provider adapters for OpenAI, Azure OpenAI, Anthropic and System One decisions. |
| [lmpool-resilience](packages/lmpool-resilience/README.md) | Retries, failover and circuit breakers. |
| [lmpool-annotation](packages/lmpool-annotation/README.md) | Define labeling tasks and validate structured annotations for records. |
| [lmpool-adjudication](packages/lmpool-adjudication/README.md) | Compare candidate answers with model judges and inspect their decisions. |
| [lmpool-calibration](packages/lmpool-calibration/README.md) | Evaluate judges against human references and fit score corrections. |
| [lmpool-batch](packages/lmpool-batch/README.md) | Submit and collect work through providers' batch APIs. |
| [lmpool-runs](packages/lmpool-runs/README.md) | Saved jobs, workers, recovery and the CLI. |
| [lmpool-llm-simulator](packages/lmpool-llm-simulator/README.md) | Optional scripted provider responses for development and testing. |

To split an oversized input, mark its request or part as `splittable`;
see the [pool guide](packages/lmpool/docs/guide.md#3-grow-to-multipart-and-structured-work).

## CLI example

In a Python 3.11+ project:

```bash
uv add lmpool-runs "lmpool-providers[openai]"
export OPENAI_API_KEY=your-key
```

Save the supplied [pool.yaml](examples/pool.yaml), adjusting its model sources,
limits and prices for your account. Save this as `job.yaml`:

<!-- doc-test: job=job.yaml -->
```yaml
name: feedback-summary
kind: completion
pool: pool.yaml
job:
  messages:
    - role: system
      content: Summarize each feedback item in one sentence.
  parts:
    - {id: first, content: The app is useful but checkout often fails.}
    - {id: second, content: Support was helpful but delivery took too long.}
  request: {max_output_tokens: 100}
```

<!-- doc-test: cli -->
```bash
uv run lmpool plan job.yaml
uv run lmpool run job.yaml --index .lmpool/run-index.db
uv run lmpool worker --state .lmpool/runs.db --index .lmpool/run-index.db --once
uv run lmpool result RUN_ID --state .lmpool/runs.db --index .lmpool/run-index.db
```

Replace `RUN_ID` with the ID printed by `run`. Planning makes no model calls;
the worker executes the job. `result` returns summaries keyed by `first` and `second`.
For larger jobs, leave the worker running without `--once`.

See the [CLI guide](packages/lmpool-runs/docs/cli.md),
the [notebooks](examples/) and [shared setup](.process/SETUP.md).
