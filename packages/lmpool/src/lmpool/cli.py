
from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import entry_points
from typing import Protocol, cast

CLI_ENTRY_POINT_GROUP = "lmpool.cli"


class _Handler(Protocol):
    def __call__(self, argv: Sequence[str], *, prog: str) -> int | None: ...


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lmpool",
        description="Pool jobs and local calibration through installed command handlers.",
        epilog=(
            "Install lmpool-runs for validate, plan, run, worker, status, config, batches "
            "and other run lifecycle commands. Install lmpool-calibration for the "
            "calibration command family. Use COMMAND --help for command options."
        ),
    )
    parser.add_argument("--config", metavar="PATH", help="workspace configuration for run commands")
    parser.add_argument("command", nargs="?", help="run lifecycle command or calibration")
    return parser


def _command_index(argv: Sequence[str]) -> int | None:
    index = 0
    while index < len(argv):
        value = argv[index]
        if value == "--config":
            index += 2
        elif value.startswith("--config="):
            index += 1
        else:
            return index
    return None


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    handlers = {}
    for entry in entry_points(group=CLI_ENTRY_POINT_GROUP):
        if entry.name in handlers:
            sys.stderr.write(f"lmpool: duplicate CLI handler registration for {entry.name!r}\n")
            return 2
        handlers[entry.name] = entry

    if not arguments or arguments in (["--help"], ["-h"]):
        _parser().print_help()
        return 0

    index = _command_index(arguments)
    calibration = index is not None and arguments[index] == "calibration"
    if calibration and index != 0:
        sys.stderr.write("lmpool calibration: --config is not supported for local file commands\n")
        return 2
    family = "calibration" if calibration else "runs"
    entry = handlers.get(family)
    if entry is None:
        package = "lmpool-calibration" if calibration else "lmpool-runs"
        sys.stderr.write(
            f"lmpool: install {package} to use {family} commands (pip install {package})\n"
        )
        return 2
    handler = cast(_Handler, entry.load())
    return (
        handler(
            arguments[1:] if calibration else arguments,
            prog="lmpool calibration" if calibration else "lmpool",
        )
        or 0
    )


if __name__ == "__main__":
    raise SystemExit(main())
