# `lmpool-annotation` user guide

[Guide index](../../../README.md) · [Setup](../../../.process/SETUP.md) · [Glossary](../../../.process/SETUP.md#terms)

`lmpool-annotation` turns records and typed tasks into ordinary `lmpool`
completion requests. It prepares batches, validates acceptance, and decodes
per-record results in memory. It has no run database or worker.

## 1. Install and prepare records

```bash
uv add lmpool-annotation "lmpool-providers[openai]"
```

Preparation needs no provider credentials or pool configuration. Save this
complete offline script as `prepare_records.py` and run
`uv run python prepare_records.py` in your application directory:

<!-- doc-test: script=prepare_records.py -->
```python
import json
import sys
from lmpool_annotation import (
    AnnotationTask, VocabularyItem, prepare_annotations,
)

tasks = (AnnotationTask(
    name="sentiment", output_field="sentiment", output_type="string",
    vocabulary=(VocabularyItem("positive"), VocabularyItem("negative")),
),)
records = (
    {"id": "review-1", "text": "Excellent service"},
    {"id": "review-2", "text": "Arrived late"},
)
prepared = prepare_annotations(tasks=tasks, records=records, name="reviews")
request = prepared.request  # normal lmpool.CompletionRequest

if __name__ == "__main__":
    sys.stdout.write(json.dumps({"records": len(records), "parts": len(request.parts)}) + "\n")
```

The deterministic output is `{"records": 2, "parts": 1}`: two records form one
prompt group. No annotations exist until a response is accepted and decoded.

The default `AnnotationPlanningContext.in_memory()` uses a heuristic token
estimator. `normalize_records` accepts raw mappings or `AnnotationRecord`
values; custom `id_field`, `partition_field`, and `order_fields` can be passed
to `prepare_annotations`. Unknown record and task fields are preserved in
their typed models.

This helper does not load workspace files or environment defaults. Pass typed
options explicitly; [workspace annotation settings](runs.md#configuration-defaults)
are consumed by the durable annotation compiler when installed.

## 2. Match a pool's capacity, execute, and decode

Use an online pool configuration to derive the same input budget used by the
pool, then pass the prepared validator into `complete`. Save `pool.yaml` from
the [online guide](../../lmpool/docs/guide.md#1-install-and-configure-a-pool) beside
`prepare_records.py`. Save the following as `annotate.py` and run
`uv run python annotate.py` for live work after [provider setup](../../lmpool-providers/docs/setup.md):

<!-- doc-test: script=annotate.py -->
```python
import asyncio
import json
import sys
from lmpool.config import load_pool_config
from lmpool.pool import build_pool
from lmpool_annotation import AnnotationPlanningContext, prepare_annotations
from prepare_records import records, tasks

async def main():
    config = load_pool_config("pool.yaml")
    prepared = prepare_annotations(
        tasks=tasks, records=records, name="reviews", max_output_tokens=256,
        planning=AnnotationPlanningContext.from_pool_config(
            config, fixed_messages=(), max_output_tokens=256,
        ),
    )
    async with build_pool(config) as pool:
        response = await pool.complete(
            prepared.request, validate_result=prepared.validator(),
        )
    decoded = prepared.decode(
        {part_id: item.content for part_id, item in response.items.items()}
    )
    sys.stdout.write(json.dumps([dict(record.annotations) for record in decoded]) + "\n")
    return decoded

if __name__ == "__main__":
    decoded = asyncio.run(main())
```

Representative output: `[{"sentiment": "positive"}, {"sentiment": "negative"}]`.
Labels vary with responses; IDs remain associated with each decoded record.
Later blocks are cumulative preparation fragments using `tasks` and `records`
from `prepare_records.py`.

Set provider credentials as in the [lmpool guide](../../lmpool/docs/guide.md). `validate`
and `decode` on an individual `PreparedAnnotation` work with one batch;
`PreparedAnnotations.group(part_id)` finds it. `decode(...,
allow_partial=True)` explicitly skips missing groups. Invalid or incomplete
model output raises `AnnotationValidationError` or is rejected by the pool
validator.

## 3. Configure tasks, prompts, and batching

| Need | Public API |
|---|---|
| Typed labels | `AnnotationTask` output types: `string`, `integer`, `float`, `boolean`, `array_of_strings`, `object`; optional vocabulary, rules, nullability |
| Task files | `load_tasks(path, limits=TaskLoadLimits(...))` for YAML/JSON task files or folders; `annotation_response_schema(tasks)` for the output schema |
| Captured task documents | `parse_tasks(value)` validates already-loaded task mappings, lists or `tasks` documents without filesystem access; unknown task fields survive parsing |
| Prompt guidance | `AnnotationPromptProfile(system=..., data_context=..., rules=...)` passed as `prompt=` |
| Batch sizing | `AnnotationBatchingOptions(batch_input_tokens=..., max_records=..., hard_record_tokens=..., oversized_record="error")` in `AnnotationPlanningContext.in_memory(options=...)` |
| Pool-aligned sizing | `AnnotationPlanningContext.from_pool_config(config, fixed_messages=..., max_output_tokens=..., content_fields=...)` |
| Engine-selected public budget | `AnnotationPlanningContext.from_capacity(capacity, estimator=..., capacity_fraction=0.9, ...)`; the caller obtains `capacity` from the online or batch owner's public budget API |

`oversized_record="truncate"` is an explicit alternative to failing on an
oversized record. Records stay whole during batching. The generated request
contains a structured output contract and stable batch/record IDs.

Direct in-memory batching starts with a 9,000-token input budget and no record
count or per-record cap. `from_pool_config` derives capacity using the public
pool budget; the durable compiler additionally exposes
`job.batching.capacity_fraction` (default `0.9`). The helper's
`AnnotationBatchingOptions` takes concrete token limits rather than that
workspace policy. Pool-aligned planning supports online pool configurations;
the durable compiler handles provider batch capacity through the batch owner.

`prepare_annotations(..., allow_extra_annotations=True)` permits additional
annotation fields while still requiring every declared task, its value type,
and the expected record IDs. The generated schema and decoder use this same
policy. Provider strict-schema mode is disabled for this opt-in contract;
local schema and annotation acceptance validation remain enabled. Use
`annotation_response_schema(tasks, allow_extra_annotations=True)` to obtain
the matching standalone schema. The default is `False`.

Direct task loading has positive, typed byte, discovery, task-count and document
expansion limits; see the [defaults and file/folder contract](../README.md).
An exceeded limit raises `AnnotationTaskConfigError`. Unknown fields survive
strict parsing. These are application-selected paths; folder traversal skips
directory symlinks and uses relative include patterns. The durable adapter
owns its separate confined source policy.

## 4. Prepare ordered context workflows

<!-- doc-test: run -->
```python
from lmpool_annotation import AnnotationSequencing

sequenced = prepare_annotations(
    tasks=tasks, records=records,
    sequencing=AnnotationSequencing(
        output_field="sentiment", max_previous_records=5, max_tokens=500,
    ),
)
edges = sequenced.dependencies
materialize = sequenced.materializer()
```

Sequencing returns dependency edges and a context materializer; it does not
execute the graph itself. Configure previous-context `heading` and
`instruction` on `AnnotationSequencing`; `AnnotationPromptProfile` owns
system, data-context and rule guidance. For durable ordered execution and record
projections, install [lmpool-annotation with runs](runs.md).

## Troubleshooting and next steps

| Symptom | Inspect | Next action |
|---|---|---|
| `AnnotationValidationError` | Raw response and the rejected record/task fields | Correct the response contract or input; keep validation enabled |
| Missing annotation group | Accepted response items and structured failures | Retry failed provider work or explicitly opt into `allow_partial=True`; missing groups have no invented labels |
| Present group has invalid labels | Task schema and raw group payload | Fix the schema/prompt or reject the response; partial decoding does not make invalid labels valid |

When using the durable plugin, see [run recovery](../../lmpool-runs/docs/cli.md#6-troubleshooting-and-recovery).
Library-only preparation and decoding need no worker.

[Guide index](../../../README.md) · [Next: durable annotation](runs.md)
