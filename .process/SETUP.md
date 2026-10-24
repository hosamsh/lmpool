# Shared setup

## Install

Use Python 3.11+ and uv. In a new application directory:

```bash
mkdir my-lmpool-project
cd my-lmpool-project
uv init
uv add lmpool-runs "lmpool-providers[openai]"
```

Install the packages needed by your application; their direct dependencies are
installed automatically. In this checkout, use `uv sync --locked` instead.
Keep tutorial inputs and commands in the same working directory. Commands
starting with `packages/` or `scripts/` run from the repository root.

See [provider setup](../packages/lmpool-providers/docs/setup.md) for SDK extras,
credentials and deployment names, [logging](../packages/lmpool/docs/logging.md)
for application logs, and [deployment limits](../packages/lmpool-runs/docs/integration.md#deployment-limits)
for durable workers.

## Configuration

| File | Purpose | Consumer |
|---|---|---|
| `pool.yaml` | Models, limits, prices and execution policy | Online or batch pool loader |
| `job.yaml` | Inputs, task and selected pool | Runs CLI or Python service |
| Optional `lmpool.yaml` | Shared defaults, named pools, connections and host settings | CLI or explicit configuration resolution |

Direct pool loaders and pure helpers read explicit inputs; they do not discover
workspace files or apply `LMPOOL__...` overrides. Installing a domain plugin does
not apply its settings to unrelated work. Keep credentials as environment
references rather than embedding values in configuration.

For complete files, follow the [pool guide](../packages/lmpool/docs/guide.md#1-install-and-configure-a-pool)
or [workspace guide](../packages/lmpool-runs/docs/configuration.md#create-and-use-a-workspace).

## Configuration reference

| Settings | Owning reference |
|---|---|
| Pool models, capacity and requests | [Core](../packages/lmpool/docs/configuration.md) |
| Batch polling and snapshots | [Batch](../packages/lmpool-batch/docs/guide.md#4-advanced-batch-behavior) |
| Workspace precedence, jobs and host settings | [Runs](../packages/lmpool-runs/docs/configuration.md) |
| Provider profiles and transport | [Providers](../packages/lmpool-providers/docs/configuration.md) |
| Annotation prompts, batching and sequencing | [Annotation](../packages/lmpool-annotation/docs/runs.md#configuration-defaults) |
| Judges, generation and tournaments | [Adjudication](../packages/lmpool-adjudication/docs/runs.md) |
| Local calibration and helper registration | [Calibration](../packages/lmpool-calibration/docs/configuration.md) |

## Terms

| Term | Meaning |
|---|---|
| Pool | Configured provider capacity, model eligibility, limits, prices and execution policy |
| Job | Immutable definition of work, authored as YAML or a typed specification |
| Run | Durable execution of a captured job; has an ID, state, revisions and recovery history |
| Part | Logical input/output item, such as a document, annotation group, candidate or ballot |
| Work unit | Executable step for a part; splitting may create chunks and a reducer |
| Attempt | One provider execution attempt for a work unit; retries add attempts |
| Accepted output | Result that passed its acceptance validator and was checkpointed |
| Excluded part | Intentionally undispatched part after an accepted-result target; has no invented output and is distinct from failure |
| Panel job | Built-in `kind: panel` workflow of independent raters and optional consolidation |
| Judge panel | Optional adjudication protocol: versioned shared system prompt, rubric and guidance examples; models are chosen separately |
| Annotation batching | Grouping whole records into normal completion requests for efficient prompting |
| Provider batch | Remote asynchronous provider execution, often queued for hours; requires the batch engine |
| Graph dependency (`needs`) | Predecessor ordering plus available upstream results; built-in completion nodes receive those results automatically unless explicit bindings select them |
| Graph input (`inputs`) | Named binding from an upstream result; optional compilers validate their own typed ports |
| Coverage | Observed usable evidence compared with an explicitly declared eligible population; unknown without expectations |

See [graph data flow](../packages/lmpool-runs/docs/guide.md#5-compose-larger-jobs-and-plugins)
and [run recovery](../packages/lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery)
for execution details.

## Planning and execution

Offline fixtures use local data and make no provider calls. Validation/planning
and `--check` make no completion or batch submission calls, but the default
`tiktoken` encoding may download on first use. Quick starts use heuristic
estimates. Live execution uses your provider account and can incur charges.
Dependency installation may also need network access.
