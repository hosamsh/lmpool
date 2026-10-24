
from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from typing import Any

from lmpool.config import dump_pool_config
from lmpool.errors import ConfigurationError
from lmpool.response import CompletionResponse
from lmpool.serialization import canonical_hash, json_value

from lmpool_runs._semantics import _compiled_semantics
from lmpool_runs._shared import _now, _offload
from lmpool_runs.compilers import CompiledJob, CompilerRegistry
from lmpool_runs.declarative import DeclarativeJobSpec
from lmpool_runs.envelope import WorkloadEnvelope
from lmpool_runs.graph_jobs import GraphNodeBinding
from lmpool_runs.service.adapters import AdvanceCompleted, AdvanceDeferred, ExecutionContext
from lmpool_runs.service.store import ResolvedSubmission, RunStore
from lmpool_runs.stopping import AcceptedResultEvidence
from lmpool_runs.views import PartView, RunStatus, WorkStatus


class GraphJobExecutor:
    def __init__(
        self,
        *,
        store: RunStore,
        compilers: CompilerRegistry,
        advance: Callable[[str], Awaitable[None]],
        rerun_failed: Callable[[str], Awaitable[None]],
        result: Callable[[str], Awaitable[Any]],
        request_cancel: Callable[[str], Awaitable[None]],
    ) -> None:
        self.store, self.compilers = store, compilers
        self.advance, self.rerun_failed, self.result = advance, rerun_failed, result
        self.request_cancel = request_cancel

    def prepare(
        self,
        context: ExecutionContext,
        node_id: str,
        spec: DeclarativeJobSpec,
        template: CompiledJob,
        inputs: Mapping[str, Any],
        upstream: tuple[PartView, ...],
    ) -> ResolvedSubmission:
        config = spec.compile_pool_config
        if config is None:
            raise ConfigurationError("durable plugin graph nodes require a pool configuration")
        job = (
            dict(spec.job)
            if template.graph_input_materializer is None
            else template.graph_input_materializer(inputs)
        )
        document = {**spec.raw, "job": dict(job)}
        child_spec = replace(spec, job=job, raw=document, document_path=None)
        compiled = self.compilers.compile(child_spec)
        evidence = tuple(
            AcceptedResultEvidence(part.part_id, part.output_revision, canonical_hash(part.output))
            for part in upstream
        )
        binding = GraphNodeBinding(
            context.run_id,
            node_id,
            context.generation,
            context.worker_id,
            canonical_hash(
                {
                    "document": document,
                    "compiled": _compiled_semantics(compiled),
                    "pool": dump_pool_config(config),
                    "upstream": json_value(evidence),
                }
            ),
            evidence,
        )
        return ResolvedSubmission(
            spec=child_spec,
            compiled=compiled,
            pool_kind=config.kind.value,
            envelope=WorkloadEnvelope(
                kind=child_spec.kind,
                compiler=self.compilers.restoration_identity(child_spec.kind),
                resolved_document=document,
                semantic_identity=_compiled_semantics(compiled),
                validator_id=compiled.validator_id,
                dependency_materializer_id=compiled.dependency_materializer_id,
                ballot_extractor_id=compiled.ballot_extractor_id,
                captured_at=_now(),
            ),
            pool_payload=dump_pool_config(config),
            graph_binding=binding,
        )

    async def execute(
        self,
        context: ExecutionContext,
        node_id: str,
        spec: DeclarativeJobSpec,
        template: CompiledJob,
        inputs: Mapping[str, Any],
        upstream: tuple[PartView, ...],
    ) -> AdvanceCompleted | AdvanceDeferred:
        submission = await _offload(
            self.prepare, context, node_id, spec, template, inputs, upstream
        )
        binding = submission.graph_binding
        if binding is None:
            raise ConfigurationError("graph child submission lacks its binding")
        child_id = await self.store.accept_submission(submission)
        await self.store.transition_part(
            context.run_id, node_id, WorkStatus.RUNNING, expected_generation=context.generation
        )
        status = await self.store.status(child_id)
        if status.status in {RunStatus.FAILED, RunStatus.PARTIALLY_FAILED, RunStatus.CANCELLED}:
            await self.rerun_failed(child_id)
        watcher = asyncio.create_task(self._watch_parent_cancel(context, child_id))
        advancing = asyncio.ensure_future(self.advance(child_id))
        try:
            done, _ = await asyncio.wait((advancing, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                await watcher
            await advancing
        finally:
            watcher.cancel()
            if not advancing.done():
                advancing.cancel()
            await asyncio.gather(watcher, advancing, return_exceptions=True)
            await asyncio.shield(self.store.sync_graph_child_cost(binding, child_id))
            watch_error = None if watcher.cancelled() else watcher.exception()
            if watch_error is not None:
                raise watch_error
        status = await self.store.status(child_id)
        if status.status is RunStatus.CANCELLED and await context.cancellation.requested():
            await self.store.transition_part(
                context.run_id,
                node_id,
                WorkStatus.CANCELLED,
                expected_generation=context.generation,
            )
            return AdvanceCompleted(CompletionResponse(content=None))
        if status.status is RunStatus.SUCCEEDED:
            output = json.dumps(json_value(await self.result(child_id)), sort_keys=True)
            await self.store.transition_part(
                context.run_id,
                node_id,
                WorkStatus.SUCCEEDED,
                output=output,
                expected_generation=context.generation,
            )
            return AdvanceCompleted(CompletionResponse(content=output))
        if status.status in {RunStatus.FAILED, RunStatus.PARTIALLY_FAILED, RunStatus.CANCELLED}:
            raise ConfigurationError(
                f"graph child {child_id} is {status.status.value}; accepted work is retained"
            )
        await self.store.transition_part(
            context.run_id, node_id, WorkStatus.PENDING, expected_generation=context.generation
        )
        return AdvanceDeferred(wakeup_in_seconds=1.0)

    async def _watch_parent_cancel(self, context: ExecutionContext, child_id: str) -> None:
        while True:
            if await context.cancellation.requested():
                status = await self.store.status(child_id)
                if status.status not in {
                    RunStatus.SUCCEEDED,
                    RunStatus.FAILED,
                    RunStatus.PARTIALLY_FAILED,
                    RunStatus.CANCELLED,
                    RunStatus.CANCEL_REQUESTED,
                }:
                    await self.request_cancel(child_id)
                return
            await asyncio.sleep(0.1)

    async def cancel(self, context: ExecutionContext) -> bool:
        latest = {row.node_id: row for row in await self.store.graph_node_runs(context.run_id)}
        terminal = {
            RunStatus.SUCCEEDED,
            RunStatus.FAILED,
            RunStatus.PARTIALLY_FAILED,
            RunStatus.CANCELLED,
        }
        settled = True
        for row in latest.values():
            status = await self.store.status(row.child_run_id)
            if status.status not in {
                RunStatus.SUCCEEDED,
                RunStatus.FAILED,
                RunStatus.PARTIALLY_FAILED,
                RunStatus.CANCELLED,
            }:
                if status.status is not RunStatus.CANCEL_REQUESTED:
                    await self.request_cancel(row.child_run_id)
                await self.advance(row.child_run_id)
            if row.generation == context.generation:
                await self.store.sync_graph_child_cost(
                    GraphNodeBinding(
                        context.run_id,
                        row.node_id,
                        context.generation,
                        context.worker_id,
                        row.input_fingerprint,
                        row.upstream,
                    ),
                    row.child_run_id,
                )
            settled = (await self.store.status(row.child_run_id)).status in terminal and settled
        return settled
