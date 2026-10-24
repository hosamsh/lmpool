# lmpool CLI dispatcher

Core installs the `lmpool` command and routes it to handlers registered by
installed packages under `lmpool.cli`. Base help works with core alone and
does not load the handlers or construct provider clients.

```bash
uv add lmpool
uv run lmpool --help
```

| Install | Commands and reference |
|---|---|
| `lmpool-runs` | [Job validation, planning, submission, workers, inspection and recovery](../../lmpool-runs/docs/cli.md) |
| `lmpool-calibration` | [Local benchmark and evidence commands](../../lmpool-calibration/docs/cli.md) under `lmpool calibration` |

A missing handler reports the package to install and exits with code 2.
Run `lmpool COMMAND --help` for that handler's options. Workspace `--config`
belongs to runs commands; local calibration commands reject it.
See [package and CLI layout](../../../.process/RELEASES.md#package-and-cli-layout)
for package ownership and optional integrations.
