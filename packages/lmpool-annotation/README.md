# lmpool-annotation

[User guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-annotation/docs/guide.md)

Annotation library for [lmpool](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool): normalize records, define typed
tasks, prepare ordinary completion requests, validate acceptance, and decode
typed results — entirely in memory.

- `prepare_annotations(tasks=..., records=...)` returns `PreparedAnnotations`:
  ordinary `CompletionRequest` values, per-group validators that drop into
  `pool.complete(request, validate_result=...)`, and typed decoders.
- Capacity math comes from public budget APIs only
  (`AnnotationPlanningContext.from_pool_config`); a purely in-memory context
  (`AnnotationPlanningContext.in_memory()`) needs no pool at all.
- `prepare_annotation_messages(tasks=..., prompt=...)` supplies the fixed
  messages for that planning context; preparation uses the same instructions.
- Independent request groups are the default; sequenced-context workflows are
  explicit (`AnnotationSequencing`) and return dependency edges plus a
  materializer for the durable-runs adapter.
- Imports only core `lmpool` — no runs, no batch engine. The durable-jobs
  compiler lives in [lmpool-annotation with runs](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool-annotation).

```
uv add lmpool-annotation
```

`load_tasks(path, limits=TaskLoadLimits(...))` loads an explicitly selected
YAML/JSON file, task list, `tasks` document, or folder. The default folder
patterns are `*.yaml` and `*.yml`; use `include="**/*.yaml"` for recursion.
Patterns are relative POSIX paths without parent traversal. Results are sorted
by relative path, and overlapping patterns count each selected path once.
Directory symlinks below the selected root are skipped. Explicit files, roots
and matched file symlinks are application-selected paths; this helper does
not provide the durable resolver's source confinement.

| `TaskLoadLimits` field | Default |
|---|---|
| `document_limits` | `lmpool.documents.DocumentLimits`: 16 MiB input, depth 64, 100,000 nodes, 100 YAML aliases, 64 MiB expanded UTF-8 strings per file |
| `max_include_patterns` | 128 |
| `max_folder_files` / `max_folder_entries` | 10,000 selected paths / 20,000 visited entries, including unmatched entries |
| `max_folder_depth` | 64; also bounds include-pattern components |
| `max_total_bytes` | 64 MiB actual file bytes across the call |
| `max_total_nodes` / `max_total_expanded_string_bytes` | 1,000,000 nodes / 128 MiB expanded UTF-8 strings across the call |
| `max_tasks` | 10,000 tasks across the call, checked before task construction |

Limits are positive integers and reset per call. Rejection raises
`AnnotationTaskConfigError` with the source and exceeded limit. JSON files
are strict JSON; YAML uses JSON-compatible values. Duplicate keys, cycles,
non-finite numbers and unsupported YAML types fail before task freezing.
Unknown fields survive. `parse_tasks(value)` validates an already-loaded
document; its caller owns transport and resource limits.
