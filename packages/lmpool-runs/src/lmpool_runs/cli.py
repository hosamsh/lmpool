
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import ParamSpec, Protocol, TypeVar, cast

from lmpool.config import load_dotenv, load_pool_config
from lmpool.errors import ConfigurationError
from lmpool.schema import pool_json_schema
from lmpool.serialization import json_value
from lmpool.validation import require_finite_number
from lmpool_batch.pool import BatchPool

from lmpool_runs import (
    BallotView,
    FailureView,
    IndexedRunWorker,
    PartView,
    ProgressView,
    RerunSelection,
    RunIndexConfig,
    RunLocationRepository,
    RunResult,
    RunService,
    RunView,
)
from lmpool_runs._composition import build_runtime_pool
from lmpool_runs.compilers import CompiledJob, default_compiler_registry
from lmpool_runs.configuration import (
    ApplicationConfig,
    configuration_catalogue,
    configuration_schema,
    inspect_configuration,
    load_configured_job,
)
from lmpool_runs.configuration.io import load_configuration_context
from lmpool_runs.declarative import DeclarativeJobSpec, StateSpec, parse_job_spec
from lmpool_runs.export import export_run_documents
from lmpool_runs.job_schema import job_json_schema
from lmpool_runs.orphans import cancel_orphan_batches, inspect_orphan_batches
from lmpool_runs.repository.batch_inventory import SQLiteBatchReferenceStore
from lmpool_runs.resolution import JobSourceResolver
from lmpool_runs.runtime import RuntimeConfig
from lmpool_runs.worker import install_stop_signals


def _poll_interval(value: str) -> float:
    try:
        seconds = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid poll interval: {value!r}") from None
    require_finite_number(
        seconds, "poll interval", error_cls=argparse.ArgumentTypeError, exclusive_minimum=0
    )
    return seconds


_SCAN_DURATION = re.compile(r"([1-9][0-9]*)([hd])")


def _scan_duration(value: str) -> timedelta:
    matched = _SCAN_DURATION.fullmatch(value)
    if matched is None:
        raise argparse.ArgumentTypeError("scan window must be a positive whole number of h or d")
    amount = int(matched.group(1))
    try:
        window = timedelta(hours=amount) if matched.group(2) == "h" else timedelta(days=amount)
        datetime.now(UTC) - window
    except OverflowError:
        raise argparse.ArgumentTypeError("batch scan window is too large") from None
    return window


def _scan_limit(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid batch scan limit: {value!r}") from None
    if parsed < 1 or parsed > 10_000:
        raise argparse.ArgumentTypeError("batch scan limit must be between 1 and 10000")
    return parsed


def _parser(*, prog: str = "lmpool") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    parser.add_argument(
        "--config",
        action="append",
        help="workspace file for job defaults and host runtime settings",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="inspect workspace configuration without execution")
    config.add_argument("--config", dest="config_parent", action="append", metavar="PATH")
    inspections = config.add_subparsers(dest="config_command", required=True)
    inspections.add_parser("schema")
    inspections.add_parser("list")
    for name in ("resolve", "validate"):
        inspection = inspections.add_parser(name)
        inspection.add_argument("--config", dest="config_leaf", action="append", metavar="PATH")
        inspection.add_argument("--job", required=name == "resolve")
        inspection.add_argument("--strict", action="store_true")
    for name in ("validate", "plan", "run"):
        command = commands.add_parser(name)
        command.add_argument("job")
        command.add_argument("--config", dest="config_leaf", action="append", metavar="PATH")
        if name == "run":
            command.add_argument("--index")
            command.add_argument("--state")
    for name in (
        "status",
        "progress",
        "parts",
        "failures",
        "attempts",
        "work-units",
        "revisions",
        "annotations",
        "judges",
        "ballots",
        "exclusions",
        "graph",
        "result",
        "cancel",
        "resume",
        "watch",
    ):
        command = commands.add_parser(name)
        command.add_argument("run_id")
        command.add_argument("--config", dest="config_leaf", action="append", metavar="PATH")
        command.add_argument("--state")
        command.add_argument("--index")
        if name == "result":
            command.add_argument("--part")
            command.add_argument("--format", choices=("json", "jsonl"), default="json")
        if name == "watch":
            command.add_argument("--poll-interval", type=_poll_interval)
        if name == "annotations":
            command.add_argument("--by-record", action="store_true")
        if name in {
            "status",
            "progress",
            "parts",
            "failures",
            "attempts",
            "work-units",
            "revisions",
            "judges",
            "ballots",
            "exclusions",
            "graph",
        }:
            command.add_argument("--json", action="store_true")
    rerun = commands.add_parser("rerun")
    rerun.add_argument("run_id")
    rerun.add_argument("--config", dest="config_leaf", action="append", metavar="PATH")
    rerun.add_argument("--state")
    rerun.add_argument("--index")
    rerun.add_argument("--pool")
    selection = rerun.add_mutually_exclusive_group(required=True)
    selection.add_argument("--failed", action="store_true")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--parts")
    worker = commands.add_parser("worker")
    worker.add_argument("--state")
    worker.add_argument("--config", dest="config_leaf", action="append", metavar="PATH")
    worker.add_argument("--index")
    worker.add_argument("--once", action="store_true")
    worker.add_argument("--poll-interval", type=_poll_interval)
    schema = commands.add_parser("schema")
    schema.add_argument("kind", choices=("job", "pool"))
    export = commands.add_parser("export", help="export run(s) as one JSON document")
    export.add_argument("run_ids", nargs="*", metavar="RUN_ID")
    export.add_argument("--config", dest="config_leaf", action="append", metavar="PATH")
    export.add_argument("--state")
    export.add_argument("--index")
    export.add_argument("--out")
    export.add_argument("--events-limit", type=int)
    batches = commands.add_parser(
        "batches", help="inspect unreferenced provider batches and explicitly cancel selected IDs"
    )
    batch_commands = batches.add_subparsers(dest="batch_command", required=True)
    orphans = batch_commands.add_parser(
        "orphans", help="list active provider batches absent from selected local state"
    )
    orphans.add_argument("--pool", required=True, help="batch pool YAML used for provider access")
    orphans.add_argument(
        "--state", action="append", help="existing state database to check; may be repeated"
    )
    orphans.add_argument("--index", help="existing run index; check every database it references")
    orphans.add_argument("--provider", default="anthropic")
    orphans.add_argument(
        "--model", required=True, help="configured pool-model name for this account"
    )
    orphans.add_argument("--since", type=_scan_duration, default=timedelta(hours=24))
    orphans.add_argument("--max-batches", type=_scan_limit, default=1000)
    orphans.add_argument(
        "--cancel",
        action="append",
        metavar="BATCH_ID",
        help="explicit active unreferenced batch ID to cancel; may be repeated",
    )
    return parser


async def _run(args: argparse.Namespace) -> int:
    async with AsyncExitStack() as resources:
        return await _run_command(args, resources)


def _selected_config(args: argparse.Namespace) -> str | None:
    paths = [
        path
        for name in ("config", "config_parent", "config_leaf")
        for path in (getattr(args, name, None) or ())
    ]
    if len(set(paths)) > 1:
        raise ConfigurationError("conflicting --config selectors; select one workspace file")
    return paths[0] if paths else None


async def _run_command(args: argparse.Namespace, resources: AsyncExitStack) -> int:
    config_path = _selected_config(args)
    if args.command not in {"config", "schema", "batches"}:
        application, host = await _blocking(
            load_configuration_context,
            config_path=config_path,
            env=dict(os.environ),
            cwd=Path.cwd(),
        )
        args.application_config = application
        args.runtime_config = host.config
    if args.command == "config":
        registry = await _blocking(default_compiler_registry)
        value = (
            await _blocking(configuration_catalogue, registry=registry)
            if args.config_command == "list"
            else (
                await _blocking(configuration_schema, registry=registry)
                if args.config_command == "schema"
                else (
                    await _blocking(
                        inspect_configuration,
                        config_path=config_path,
                        job_path=args.job,
                        env=dict(os.environ),
                        cwd=Path.cwd(),
                        registry=registry,
                        strict=args.strict,
                    )
                )
            )
        )
        _write(json.dumps(value, indent=2, sort_keys=True) + "\n")
    elif args.command == "schema":
        schema = job_json_schema if args.kind == "job" else pool_json_schema
        _write(await _blocking(lambda: json.dumps(schema(), indent=2, sort_keys=True) + "\n"))
    elif args.command in {"validate", "plan", "run"}:
        await _job_command(args, resources)
    elif args.command == "export":
        await _export_command(args)
    elif args.command == "worker":
        await _worker_command(args, resources)
    elif args.command == "batches":
        await _orphan_batches_command(args, resources)
    else:
        await _service_command(args, resources)
    return 0


class _Closeable(Protocol):
    async def aclose(self) -> None: ...


_Resource = TypeVar("_Resource", bound=_Closeable)
_Result = TypeVar("_Result")
_Params = ParamSpec("_Params")


async def _blocking(
    function: Callable[_Params, _Result], /, *args: _Params.args, **kwargs: _Params.kwargs
) -> _Result:
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await _drain(asyncio.gather(task, return_exceptions=True))
        raise


async def _own(factory: Callable[[], _Resource], resources: AsyncExitStack) -> _Resource:
    task = asyncio.create_task(asyncio.to_thread(factory))
    try:
        resource = await asyncio.shield(task)
    except asyncio.CancelledError:
        resource = await _drain(task)
        await _drain(asyncio.create_task(resource.aclose()))
        raise
    resources.push_async_callback(resource.aclose)
    return resource


async def _drain(future: asyncio.Future[_Result]) -> _Result:
    while True:
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if future.done():
                return future.result()


def _locations(index: str | None, runtime_config: RuntimeConfig) -> RunLocationRepository:
    path = (
        runtime_config.state.index_path or RunIndexConfig.from_environment().path
        if index is None
        else Path(index).expanduser().resolve()
    )
    return RunLocationRepository(path, sqlite_config=runtime_config.sqlite)


def _compile_job(
    path: str, application_config: ApplicationConfig, runtime_config: RuntimeConfig
) -> tuple[DeclarativeJobSpec, CompiledJob]:
    registry = default_compiler_registry()
    spec = load_configured_job(
        path,
        application_config=application_config,
        runtime_config=runtime_config,
        env=dict(os.environ),
        registry=registry,
        cwd=Path.cwd(),
    )
    document = registry.resolve_document(
        spec,
        JobSourceResolver(
            spec.document_path.parent if spec.document_path is not None else Path.cwd(),
            limits=runtime_config.inputs.sources,
            document_limits=runtime_config.inputs.documents,
        ),
    )
    inline = replace(
        parse_job_spec(
            document,
            base_path=spec.document_path.parent if spec.document_path else Path.cwd(),
            document_path=spec.document_path,
            allow_missing_pool=True,
        ),
        compile_pool_config=spec.compile_pool_config,
        document_limits=runtime_config.inputs.documents,
    )
    return inline, registry.compile(inline)


async def _job_command(args: argparse.Namespace, resources: AsyncExitStack) -> None:
    spec, compiled = await _blocking(
        _compile_job, args.job, args.application_config, args.runtime_config
    )
    if args.command == "validate":
        _write(f"Valid: {spec.name} ({spec.kind})\n")
    elif args.command == "plan":
        await _plan_command(spec, compiled, resources)
    else:
        if args.state is not None:
            state = StateSpec(path=await _blocking(lambda: Path(args.state).expanduser().resolve()))
            spec = replace(spec, state=state, raw={**spec.raw, "state": {"path": str(state.path)}})
        locations = await _blocking(_locations, args.index, args.runtime_config)
        service = await _own(
            partial(
                RunService.sqlite,
                spec.state.path,
                locations=locations,
                runtime_config=args.runtime_config,
            ),
            resources,
        )
        accepted = await service.submit(spec)
        _write(f"Run created: {accepted.run_id}\n")


async def _plan_command(
    spec: DeclarativeJobSpec, compiled: CompiledJob, resources: AsyncExitStack
) -> None:
    if spec.compile_pool_config is None:
        _write(f"Job: {spec.name} ({spec.kind})\nNodes: {len(compiled.request.parts)}\n")
        return
    config = spec.compile_pool_config
    pool = await _own(partial(build_runtime_pool, config, source_path=spec.pool_path), resources)
    preview = await _blocking(pool.explain, compiled.request)
    pool_name = spec.pool_path.stem if spec.pool_path is not None else "inline"
    _write(f"Job: {spec.name} ({spec.kind}) on pool {pool_name} ({pool.kind.value})\n{preview!s}\n")


async def _export_command(args: argparse.Namespace) -> None:
    if args.state is not None:
        state_paths = (await _blocking(lambda: Path(args.state).expanduser().resolve()),)
    elif args.runtime_config.state.path is not None:
        state_paths = (args.runtime_config.state.path,)
    else:
        locations = await _blocking(_locations, args.index, args.runtime_config)
        state_paths = await _blocking(locations.state_paths)
    document = await export_run_documents(
        state_paths,
        run_ids=frozenset(args.run_ids),
        events_limit=args.events_limit,
        runtime_config=args.runtime_config,
    )
    text = await _blocking(lambda: json.dumps(document, indent=2, sort_keys=True) + "\n")
    if args.out is not None:
        await _blocking(Path(args.out).write_text, text, encoding="utf-8")
        _write(f"Exported {len(document['runs'])} run(s) to {args.out}\n")
    else:
        _write(text)


async def _orphan_batches_command(args: argparse.Namespace, resources: AsyncExitStack) -> None:
    if _selected_config(args) is not None:
        raise ConfigurationError("batch inspection uses --pool directly; --config is not supported")
    references = SQLiteBatchReferenceStore(
        state_paths=tuple(Path(path) for path in args.state or ()),
        index_path=None if args.index is None else Path(args.index),
    )
    await _blocking(references.provider_batch_ids, args.provider)
    config = await _blocking(load_pool_config, args.pool)
    if config.kind.value != "batch":
        raise ConfigurationError("orphan batch inspection requires a kind: batch pool")
    pool = await _own(partial(build_runtime_pool, config, source_path=args.pool), resources)
    if not isinstance(pool, BatchPool):
        raise ConfigurationError("orphan batch inspection requires a kind: batch pool")
    arguments = {
        "provider": args.provider,
        "pool_model_name": args.model,
        "created_since": datetime.now(UTC) - args.since,
        "max_batches": args.max_batches,
    }
    if args.cancel:
        result = await cancel_orphan_batches(
            pool, references, external_batch_ids=args.cancel, **arguments
        )
    else:
        result = await inspect_orphan_batches(pool, references, **arguments)
    document = result.to_dict()
    document["state_paths"] = [
        str(path) for path in await _blocking(references.selected_state_paths)
    ]
    _write(json.dumps(document, indent=2, sort_keys=True) + "\n")


async def _worker_command(args: argparse.Namespace, resources: AsyncExitStack) -> None:
    locations = await _blocking(_locations, args.index, args.runtime_config)
    worker = await _own(
        partial(
            IndexedRunWorker,
            locations,
            state_path=args.state if args.state is not None else args.runtime_config.state.path,
            runtime_config=args.runtime_config,
        ),
        resources,
    )
    if args.once:
        _render_value(args, await worker.work_once())
        return
    stop, restore = install_stop_signals()
    try:
        await worker.work_forever(poll_interval_seconds=args.poll_interval, stop=stop)
    except KeyboardInterrupt:
        pass
    finally:
        restore()


async def _service_command(args: argparse.Namespace, resources: AsyncExitStack) -> None:
    locations = await _blocking(_locations, args.index, args.runtime_config)
    state_path = (
        await _blocking(lambda: Path(args.state).expanduser().resolve())
        if args.state is not None
        else args.runtime_config.state.path or await _blocking(locations.resolve, args.run_id)
    )
    service = await _own(
        partial(RunService.sqlite, state_path, runtime_config=args.runtime_config), resources
    )
    if args.command == "watch":
        async for update in service.watch(args.run_id, poll_interval_seconds=args.poll_interval):
            _write(json.dumps(json_value(update), sort_keys=True) + "\n")
    elif args.command == "result":
        result = await service.result(args.run_id, part=args.part)
        if args.format == "jsonl":
            _write_jsonl(result)
        else:
            _render_value(args, result)
    elif args.command == "annotations":
        _render_value(args, await service.annotations(args.run_id, by_record=args.by_record))
    else:
        _render_value(args, await _query_or_change(args, service))


async def _query_or_change(args: argparse.Namespace, service: RunService) -> object:
    queries = {
        "status": service.status,
        "progress": service.progress,
        "parts": service.parts,
        "judges": service.judges,
        "ballots": service.ballots,
        "exclusions": service.exclusions,
        "graph": service.graph,
        "failures": service.failures,
        "attempts": service.attempts,
        "work-units": service.work_units,
        "revisions": service.revisions,
    }
    if args.command in queries:
        return await queries[args.command](args.run_id)
    if args.command == "cancel":
        await service.request_cancel(args.run_id)
    elif args.command == "resume":
        await service.resume(args.run_id)
    elif args.command == "rerun":
        selected = tuple(filter(None, (args.parts or "").split(",")))
        choice = RerunSelection.ALL if args.all else RerunSelection.FAILED
        await service.rerun(args.run_id, selection=choice, parts=selected, pool_path=args.pool)
    else:
        raise ConfigurationError(f"Unknown command: {args.command}")
    return await service.status(args.run_id)


def _write_jsonl(result: object) -> None:
    if isinstance(result, (tuple, list)) and all(isinstance(item, Mapping) for item in result):
        for item in result:
            _write(json.dumps(json_value(item), sort_keys=True) + "\n")
        return
    if not isinstance(result, RunResult):
        raise ConfigurationError("This job kind does not expose generic JSONL results")
    for part_id, content in result.items.items():
        _write(json.dumps({"part_id": part_id, "result": content}) + "\n")


def _render_value(args: argparse.Namespace, value: object) -> None:
    rendered = None if getattr(args, "json", False) else _render_human(args.command, value)
    _write(
        rendered
        if rendered is not None
        else json.dumps(json_value(value), indent=2, sort_keys=True) + "\n"
    )


def _write(value: str) -> None:
    sys.stdout.write(value)


def _render_human(command: str, value: object) -> str | None:
    if command == "status" and isinstance(value, RunView):
        view = value
        expected = (
            "expected unavailable (confidence: none)"
            if view.estimated_remaining_expected is None
            else f"~${view.estimated_remaining_expected} expected remaining "
            f"({view.forecast_confidence.value}, n={view.forecast_sample_count})"
        )
        return (
            f"{view.name} · {view.kind} · {view.pool_kind} · {view.status.value.upper()}\n"
            f"created {view.created_at} · updated {view.updated_at}\n"
            f"generation {view.generation} · cost ${view.cost} incurred · "
            f"${view.estimated_cost_cold} cold maximum · "
            f"${view.estimated_cost_warm} warm maximum\n"
            f"remaining ${view.estimated_remaining_cold} cold · "
            f"${view.estimated_remaining_warm} warm · {expected}\n"
        )
    if command == "progress" and isinstance(value, ProgressView):
        view = value
        sections = (
            ("parts", view.part_counts),
            ("work units", view.work_unit_counts),
            ("attempts", view.attempt_counts),
        )
        return (
            "\n".join(
                f"{label}: "
                + " · ".join(
                    f"{getattr(status, 'value', status)}={count}"
                    for status, count in counts.items()
                    if count
                )
                for label, counts in sections
            )
            + "\n"
        )
    if (
        command in {"parts", "judges", "graph"}
        and isinstance(value, tuple)
        and all(isinstance(item, PartView) for item in value)
    ):
        lines = []
        for item in value:
            identifier = getattr(
                item,
                "part_id",
                getattr(item, "judge_id", getattr(item, "node_id", "-")),
            )
            status = getattr(item, "status", "-")
            cost = getattr(item, "cost", Decimal(0))
            model = getattr(item, "model_name", None)
            lines.append(
                f"{identifier}\t{getattr(status, 'value', status)}\t{model or '-'}\t${cost}"
            )
        return "\n".join(lines) + ("\n" if lines else "")
    if command == "ballots" and isinstance(value, tuple):
        ballots = cast(tuple[BallotView, ...], value)
        lines = []
        for item in ballots:
            if item.presentation_order == "single":
                presented = item.candidate_a or "-"
            else:
                presented = f"{item.candidate_a} vs {item.candidate_b} ({item.presentation_order})"
            judgment = (
                f"recused: {item.recusal_reason}"
                if item.status == "recused"
                else (item.label or "")
            )
            if item.score is not None:
                judgment = f"{judgment} score={item.score}" if judgment else f"score={item.score}"
            lines.append(
                f"{item.ballot_id}\t{item.judge_id}\t{presented}\t"
                f"{item.origin_model or '-'}\t{judgment}"
            )
        return "\n".join(lines) + ("\n" if lines else "")
    if (
        command == "failures"
        and isinstance(value, tuple)
        and all(isinstance(item, FailureView) for item in value)
    ):
        failures = cast(tuple[FailureView, ...], value)

        def _detail(item: FailureView) -> str:
            detail = ""
            if item.status_code is not None:
                detail += f" [http {item.status_code}"
                if item.provider_code is not None:
                    detail += f" {item.provider_code}"
                detail += "]"
            if item.retry_after_seconds is not None:
                detail += f" retry-after={item.retry_after_seconds:g}s"
            return detail

        return "\n".join(
            f"{item.part_id or '-'}\t{item.stage}\t{item.code}{_detail(item)}\t"
            f"retryable={str(item.retryable).lower()}\t{item.message}"
            for item in failures
        ) + ("\n" if failures else "")
    return None


def main(argv: Sequence[str] | None = None, *, prog: str = "lmpool") -> None:
    load_dotenv()
    try:
        raise SystemExit(asyncio.run(_run(_parser(prog=prog).parse_args(argv))))
    except Exception as exc:
        sys.stderr.write(f"{type(exc).__name__}: {exc}\n")
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
