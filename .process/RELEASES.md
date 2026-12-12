# Versioning and releases

The nine distributions (eight libraries and the optional LLM simulator) share
one family version and release together. The workspace shell has the same
version but is not published. The first release is `0.1.0`, tagged `v0.1.0`.

## Versioning

Before 1.0, bump the patch for compatible fixes and additive changes
(`0.1.0` to `0.1.1`). Bump the minor for breaking changes to the public API,
configuration, provider/compiler contracts or durable state (`0.1.x` to
`0.2.0`). From 1.0, use major/minor/patch. Use prereleases such as `0.2.0rc1`
with a matching tag. Published versions are immutable.

See Python's [versioning guidance](https://packaging.python.org/en/latest/discussions/versioning/)
and [version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/).

## Updating the family

1. Set `version` in the root manifest and every distribution manifest.
2. Set sibling dependency floors to the new version, with the ceiling at the
   next minor (next major from 1.0), for example `lmpool>=0.1.1,<0.2.0`.
3. Add notes to `CHANGELOG.txt` under a plain line with the exact version.
4. Run `uv lock`.

The metadata check rejects version drift, mismatched sibling ranges, missing
notes and a tag that differs from the manifests.

Run schema and compiler identities are versioned separately: a package bump
does not migrate a database or make an old compiler payload restorable. When
a contract changes, change its version and document the new state path or
restoration failure. Current contracts: run schema 8 (older databases are
rejected without rewriting), workload envelope 3, configuration capture 3,
batch snapshot 3, request options 3, provider contract 2.
Use a new database path for new runs. Keep earlier snapshots and databases
with the build that created them. Compiler identities and upgrade
constraints are in
[Unified configuration](../packages/lmpool-runs/docs/configuration.md#capture-and-existing-data).

## Verification

Check the final candidate on Python 3.11 and 3.13, each in its own uv
environment, from a clean checkout:

```bash
uv sync --locked
uv run --no-sync ruff check .
uv run --no-sync ty check
uv run --no-sync python scripts/release/verify.py --tag v0.1.0
```

`verify.py` builds all packages once, validates metadata, READMEs, licenses and
typing markers, runs `twine check --strict`, then installs the built wheels
into fresh environments outside the checkout to check imports and dependency
boundaries. The editable workspace cannot catch undeclared dependencies,
files missing from a wheel, or forbidden sibling imports.

Maintainers also run the full regression suite and installed-consumer matrix
in the private verification checkout, which must be bound to this candidate's
sources and built wheels:

```bash
uv run --no-sync pytest -q --ignore-glob='**/__*'
bash scripts/release/consumer_matrix.sh
```

The private suite, fixtures and matrix script are not distributed here. The
snapshot is not release-ready until all checks pass on both interpreters.
Record each command, result and candidate commit in the private verification
record. Live provider samples are a separate check with retained evidence.

## Publishing

Commit the candidate, tag it, and build into a new, empty directory:

```bash
uv run --no-sync python scripts/release/verify.py --tag v0.1.0 \
  --artifacts /tmp/lmpool-0.1.0-release
```

Publish only that reviewed set of nine wheels and nine source distributions,
in this order, before announcing the tag (interrupted uploads resume with the
remaining artifacts):

1. `lmpool-resilience`
2. `lmpool`
3. `lmpool-providers`
4. `lmpool-batch`
5. `lmpool-runs`
6. `lmpool-annotation`
7. `lmpool-adjudication`
8. `lmpool-calibration`
9. `lmpool-llm-simulator`

## Package and CLI layout

Install providers separately from the pool engine, and add `[runs]` for
durable domain jobs:

```bash
pip install "lmpool-providers[openai,anthropic]"
pip install "lmpool-annotation[runs]" "lmpool-adjudication[runs]"
pip install "lmpool-calibration[runs,plots]"
```

Provider extras are `[openai]` (OpenAI and Azure OpenAI), `[anthropic]` and
`[system-one]` (System One, serving TypeSafe/Jev and Microsoft Decision over
configurable HTTP connections; see the
[System One guide](../packages/lmpool-providers/docs/system_one.md)). Without
extras, providers support descriptor discovery and injected clients. SDKs load
when used.

Each distribution ships one top-level import package:

| Distribution | Imports |
|---|---|
| `lmpool-annotation` | `lmpool_annotation`, `lmpool_annotation.runs` |
| `lmpool-adjudication` | `lmpool_adjudication`, `lmpool_adjudication.analysis`, `lmpool_adjudication.runs` |
| `lmpool-calibration` | `lmpool_calibration`, `lmpool_calibration.runs` |

Base imports do not load the runs engine; `.runs` integrations require it, and
plotting requires `[plots]`. Compilers are discoverable whenever both their
domain package and runs are installed. Provider transports live in
`lmpool_providers.openai`, `.anthropic` and `.system_one`; connection profiles
in `lmpool_providers.connections`.

The command is `lmpool`. Core owns the dispatcher and runs owns the lifecycle
handlers. Local calibration uses an explicit group:

```bash
lmpool --help
lmpool --config lmpool.yaml status RUN_ID
lmpool calibration validate-benchmark benchmark.json
lmpool calibration evaluate benchmark.json ballots.json --summary
```

Calibration commands do not load runs, open databases, construct provider
clients or read workspace configuration, and they reject `--config`. Root help
works with core alone and says how to install missing command families.
