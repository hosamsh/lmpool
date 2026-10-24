# Release tooling

Maintainers run these commands before publishing. This directory owns packaging
and installation checks.

```bash
uv run --no-sync python scripts/release/verify.py --tag v0.1.0
```

The command builds every distribution once, validates versions, metadata,
descriptions, licenses, typing markers and archive contents, runs Twine, then
installs each built wheel into its own fresh environment outside the repository.
Installations resolve sibling dependencies from these same wheels. Checks import
the installed modules, confirm their origins and typing markers, and verify that
unrelated family packages are absent. Temporary artifacts and environments are
removed when the command finishes. Nothing is uploaded or published.

To retain the verified artifacts for publication, specify a new or empty folder:

```bash
uv run --no-sync python scripts/release/verify.py --tag v0.1.0 \
  --artifacts /tmp/lmpool-0.1.0-release
```

The supporting commands also accept an existing artifact directory:

```bash
uv run --no-sync python scripts/release/validate_artifacts.py /tmp/lmpool-0.1.0-release --tag v0.1.0
uv run --no-sync python scripts/release/check_installation.py /tmp/lmpool-0.1.0-release
```

See [versioning and releases](../../.process/RELEASES.md) for the complete procedure.

Installation checks cover the nine base distributions, each domain `[runs]`
extra, individual and combined vendor extras, calibration `[runs,plots]`,
canonical imports, absence of former import aliases and console-script ownership. External dependencies
and verification tools use the candidate lockfile's interpreter-specific versions;
sibling dependencies always resolve from the supplied wheels.

Maintainers with the local regression fixtures can add `--matrix` to
`check_installation.py` to exercise installed provider transports, preparation,
the calibration CLI and plotting.
