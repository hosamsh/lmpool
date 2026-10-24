# Repository development

Run checks from the repository root:

```bash
uv sync --locked
uv run ruff check .
uv run ty check
```

The runtime requires Python 3.11+. Verify changes locally on Python 3.11 and
3.13. GitHub Actions is not used. See [releases](RELEASES.md) for complete
candidate verification and publication.

## Verification

Run the test suite and release checks locally; see [releases](RELEASES.md#verification).
Live provider checks use your own account, current model limits and pricing, and
send paid requests. Configure credentials as described in
[provider setup](../packages/lmpool-providers/docs/setup.md). The
notebooks in [examples/](../examples/) are the runnable end-to-end walkthroughs.

Record the command, package revision, provider/model, outcome and usage when you
perform a live check. Keep credentials, run databases and raw operational exports
outside tracked public files.
