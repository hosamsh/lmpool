# lmpool-batch

[User guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-batch/docs/guide.md)

Provider batch execution for [lmpool](https://github.com/hosamsh/lmpool/tree/master/packages/lmpool): `BatchPool`, the batch
engine (planning/sharding, operation lifecycle, reconciliation, result
assembly), and engine-owned snapshot models.

- Submit, persist, reattach, poll, cancel, and decode provider batches
  through the operation/snapshot API — no durable run service required.
- Native wire encoding is adapter-owned: a `BatchBackend.encode_request_line`
  produces the exact bytes, and the engine shards on those byte lengths and
  submits lines verbatim. Your provider does not have to look like OpenAI.
- Batch pools are budgeted by `additional_input_capacity_from_config` (this package) on
  the batch model view.

```
uv add lmpool-batch
```
