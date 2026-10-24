
from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

from lmpool.errors import (
    BatchCancellationError,
    BatchNotCompleteError,
    BatchPollRetriesExhaustedError,
    BatchPoolMismatchError,
    BatchRefreshError,
    BatchResultError,
    BatchSubmissionError,
    ConfigurationError,
)
from lmpool.request import CompletionRequest
from lmpool_batch.models import BatchJobSnapshot
from lmpool_batch.pool import BatchPool

from lmpool_runs._shared import _offload, logger
from lmpool_runs.compilers import CompiledJob
from lmpool_runs.service.adapters import (
    AdvanceCompleted,
    AdvanceDeferred,
    BatchExecutionStore,
    PoolResolver,
    RestoredRunSource,
)
from lmpool_runs.views import _TERMINAL_BATCH_STATUSES

if TYPE_CHECKING:
    from lmpool_batch.engine import ProviderBatchOperation


class BatchExecutionAdapter:
    def __init__(
        self,
        *,
        store: BatchExecutionStore,
        pool_for: PoolResolver,
        restored_run: RestoredRunSource,
    ) -> None:
        self._store = store
        self._pool_for = pool_for
        self._restored_run = restored_run

    async def advance_batch_part(
        self,
        run_id: str,
        part_id: str,
        generation: int,
        pool: BatchPool,
        request: CompletionRequest,
        compiled: CompiledJob,
        worker_id: str,
    ) -> AdvanceCompleted | AdvanceDeferred:
        stored = await self._store.batch_snapshot(run_id, part_id, expected_generation=generation)
        new_submission = stored is None
        if stored is None:
            job = await self._prepare(pool, request, compiled)
            await self._store.save_batch_snapshot(
                run_id,
                part_id,
                job.snapshot.to_json(),
                expected_generation=generation,
                lease_owner=worker_id,
            )
        else:
            snapshot = BatchJobSnapshot.from_json(stored)
            try:
                job = pool.attach(
                    snapshot,
                    validate_result=compiled.validator,
                    validator_id=compiled.validator_id,
                )
            except BatchPoolMismatchError:
                return await self.retire_mismatched_batch(
                    run_id,
                    part_id,
                    generation,
                    worker_id,
                    pool,
                    snapshot,
                )
            age = (datetime.now(UTC) - datetime.fromisoformat(snapshot.created_at)).total_seconds()
            if age >= snapshot.execution.completion_timeout_seconds:
                already_requested = snapshot.cancellation_requested
                if not already_requested:
                    snapshot = job.request_cancellation()
                    await self._store.save_batch_snapshot(
                        run_id,
                        part_id,
                        snapshot.to_json(),
                        expected_generation=generation,
                        lease_owner=worker_id,
                    )
                try:
                    snapshot = await job.refresh() if already_requested else await job.cancel()
                    if already_requested and snapshot.status not in {
                        "completed",
                        "failed",
                        "cancelled",
                    }:
                        snapshot = await job.cancel()
                except BatchPoolMismatchError as exc:
                    latest = (
                        exc.snapshot if isinstance(exc.snapshot, BatchJobSnapshot) else snapshot
                    )
                    return await self.retire_mismatched_batch(
                        run_id,
                        part_id,
                        generation,
                        worker_id,
                        pool,
                        latest,
                    )
                except (
                    BatchCancellationError,
                    BatchRefreshError,
                    BatchResultError,
                ) as exc:
                    if not isinstance(exc.snapshot, BatchJobSnapshot):
                        raise
                    snapshot = exc.snapshot
                await self._store.save_batch_snapshot(
                    run_id,
                    part_id,
                    snapshot.to_json(),
                    expected_generation=generation,
                    lease_owner=worker_id,
                )
                await self._store.reconcile_batch_attempts(
                    run_id,
                    part_id,
                    snapshot,
                    expected_generation=generation,
                )
                if snapshot.status not in _TERMINAL_BATCH_STATUSES:
                    await self._defer(pool, run_id, generation)
                    return AdvanceDeferred(
                        wakeup_in_seconds=pool.execution.polling_interval_seconds
                    )
                deadline = snapshot.execution.completion_timeout_seconds
                raise BatchNotCompleteError(
                    f"Provider batch exceeded {deadline}s deadline",
                    snapshot=snapshot,
                )
            since_refresh = (
                datetime.now(UTC) - datetime.fromisoformat(snapshot.updated_at)
            ).total_seconds()
            if since_refresh < pool.execution.polling_interval_seconds:
                wait = pool.execution.polling_interval_seconds - since_refresh
                await self._store.defer(run_id, wait, expected_generation=generation)
                return AdvanceDeferred(wakeup_in_seconds=wait)
        try:
            snapshot = await job.refresh()
            if new_submission and snapshot.status not in _TERMINAL_BATCH_STATUSES:
                snapshot = await job.refresh()
        except BatchPoolMismatchError as exc:
            latest = exc.snapshot if isinstance(exc.snapshot, BatchJobSnapshot) else job.snapshot
            return await self.retire_mismatched_batch(
                run_id,
                part_id,
                generation,
                worker_id,
                pool,
                latest,
            )
        except (BatchRefreshError, BatchSubmissionError, BatchResultError) as exc:
            return await self._defer_or_settle_poll_failure(
                run_id,
                part_id,
                generation,
                worker_id,
                pool,
                compiled,
                exc,
            )
        await self._store.reset_transient_poll_failures(
            run_id, part_id, expected_generation=generation
        )
        await self._store.save_batch_snapshot(
            run_id,
            part_id,
            snapshot.to_json(),
            expected_generation=generation,
            lease_owner=worker_id,
        )
        await self._store.reconcile_batch_attempts(
            run_id,
            part_id,
            snapshot,
            expected_generation=generation,
        )
        if snapshot.status == "completed":
            return AdvanceCompleted(response=job.result())
        if snapshot.status in {"failed", "cancelled"}:
            raise RuntimeError(f"Provider batch settled as {snapshot.status}")
        await self._defer(pool, run_id, generation)
        return AdvanceDeferred(wakeup_in_seconds=pool.execution.polling_interval_seconds)

    async def _defer_or_settle_poll_failure(
        self,
        run_id: str,
        part_id: str,
        generation: int,
        worker_id: str,
        pool: BatchPool,
        compiled: CompiledJob,
        exc: BatchRefreshError | BatchSubmissionError | BatchResultError,
    ) -> AdvanceDeferred:
        if not isinstance(exc.snapshot, BatchJobSnapshot):
            raise
        transient_failures = await self._store.record_transient_poll_failure(
            run_id, part_id, expected_generation=generation
        )
        snapshot = exc.snapshot
        ceiling = snapshot.execution.max_transient_poll_failures
        await self._store.save_batch_snapshot(
            run_id,
            part_id,
            snapshot.to_json(),
            expected_generation=generation,
            lease_owner=worker_id,
        )
        await self._store.reconcile_batch_attempts(
            run_id,
            part_id,
            snapshot,
            expected_generation=generation,
        )
        if transient_failures < ceiling:
            await self._defer(pool, run_id, generation)
            logger.warning(
                "lmpool.batch.poll_retry",
                extra={
                    "run_id": run_id,
                    "part_id": part_id,
                    "generation": generation,
                    "transient_poll_failures": transient_failures,
                    "max_transient_poll_failures": ceiling,
                    "error": str(exc),
                },
            )
            return AdvanceDeferred(wakeup_in_seconds=pool.execution.polling_interval_seconds)
        logger.warning(
            "lmpool.batch.poll_ceiling_reached",
            extra={
                "run_id": run_id,
                "part_id": part_id,
                "generation": generation,
                "transient_poll_failures": transient_failures,
                "max_transient_poll_failures": ceiling,
            },
        )
        await self.settle_provider_batch(
            run_id,
            part_id,
            generation=generation,
            worker_id=worker_id,
            pool=pool,
            compiled=compiled,
            stored_snapshot=snapshot,
        )
        raise BatchPollRetriesExhaustedError(
            f"Provider batch poll failed {transient_failures} times consecutively "
            f"(ceiling {ceiling}); the ref was settled before failing this part",
            snapshot=snapshot,
        )

    async def retire_mismatched_batch(
        self,
        run_id: str,
        part_id: str,
        generation: int,
        worker_id: str,
        pool: BatchPool,
        snapshot: BatchJobSnapshot,
    ) -> AdvanceCompleted | AdvanceDeferred:
        job = pool.attach_for_cancellation(snapshot)
        if not snapshot.cancellation_requested:
            snapshot = job.request_cancellation()
            await self._store.save_batch_snapshot(
                run_id,
                part_id,
                snapshot.to_json(),
                expected_generation=generation,
                lease_owner=worker_id,
            )
        try:
            snapshot = await job.cancel()
        except BatchCancellationError as exc:
            if not isinstance(exc.snapshot, BatchJobSnapshot):
                raise
            snapshot = exc.snapshot
        await self._store.save_batch_snapshot(
            run_id,
            part_id,
            snapshot.to_json(),
            expected_generation=generation,
            lease_owner=worker_id,
        )
        await self._store.reconcile_batch_attempts(
            run_id,
            part_id,
            snapshot,
            expected_generation=generation,
        )
        if snapshot.status not in _TERMINAL_BATCH_STATUSES:
            await self._defer(pool, run_id, generation)
            return AdvanceDeferred(wakeup_in_seconds=pool.execution.polling_interval_seconds)
        raise ConfigurationError(
            "Batch pool configuration changed after provider submission; "
            "provider work was settled before this run was failed. Rerun with the new pool."
        )

    async def live_provider_batches(self, run_id: str, generation: int) -> tuple[str, ...]:
        live: list[str] = []
        for part in await self._store.parts(run_id):
            stored = await self._store.batch_snapshot(
                run_id, part.part_id, expected_generation=generation
            )
            if stored is None:
                continue
            snapshot = BatchJobSnapshot.from_json(stored)
            await self._store.reconcile_batch_attempts(
                run_id,
                part.part_id,
                snapshot,
                expected_generation=generation,
            )
            if snapshot.status not in _TERMINAL_BATCH_STATUSES:
                live.append(part.part_id)
        return tuple(sorted(live))

    async def cancel_provider_batches(self, run_id: str, generation: int, worker_id: str) -> bool:
        spec, compiled = await self._restored_run(run_id)
        if spec.pool_path is None and spec.compile_pool_config is None:
            raise ConfigurationError("batch run has no pool")
        active_pool_path = await self._store.active_pool_path(run_id)
        pool = await self._pool_for(run_id, active_pool_path or spec.pool_path)
        if not isinstance(pool, BatchPool):
            raise ConfigurationError("Stored provider batches require a batch pool")
        settled = True
        for part in await self._store.parts(run_id):
            stored = await self._store.batch_snapshot(
                run_id, part.part_id, expected_generation=generation
            )
            if stored is None:
                continue
            stored_snapshot = BatchJobSnapshot.from_json(stored)
            if stored_snapshot.status in _TERMINAL_BATCH_STATUSES:
                continue
            part_settled = await self.settle_provider_batch(
                run_id,
                part.part_id,
                generation=generation,
                worker_id=worker_id,
                pool=pool,
                compiled=compiled,
                stored_snapshot=stored_snapshot,
            )
            settled = settled and part_settled
        return settled

    async def settle_provider_batch(
        self,
        run_id: str,
        part_id: str,
        *,
        generation: int,
        worker_id: str,
        pool: BatchPool,
        compiled: CompiledJob,
        stored_snapshot: BatchJobSnapshot,
    ) -> bool:
        pool_mismatch = False
        try:
            job = pool.attach(
                stored_snapshot,
                validate_result=compiled.validator,
                validator_id=compiled.validator_id,
            )
        except BatchPoolMismatchError:
            job = pool.attach_for_cancellation(stored_snapshot)
            pool_mismatch = True
        already_requested = stored_snapshot.cancellation_requested
        if not already_requested:
            intent = job.request_cancellation()
            await self._store.save_batch_snapshot(
                run_id,
                part_id,
                intent.to_json(),
                expected_generation=generation,
                lease_owner=worker_id,
            )
        try:
            snapshot = (
                await job.refresh()
                if already_requested and not pool_mismatch
                else await job.cancel()
            )
            if already_requested and snapshot.status not in _TERMINAL_BATCH_STATUSES:
                snapshot = await job.cancel()
        except (
            BatchCancellationError,
            BatchRefreshError,
            BatchResultError,
            BatchPoolMismatchError,
        ) as exc:
            if not isinstance(exc.snapshot, BatchJobSnapshot):
                raise
            snapshot = exc.snapshot
        await self._store.save_batch_snapshot(
            run_id,
            part_id,
            snapshot.to_json(),
            expected_generation=generation,
            lease_owner=worker_id,
        )
        await self._store.reconcile_batch_attempts(
            run_id,
            part_id,
            snapshot,
            expected_generation=generation,
        )
        return snapshot.status in _TERMINAL_BATCH_STATUSES

    async def part_has_live_provider_batch(
        self, run_id: str, part_id: str, generation: int
    ) -> bool:
        stored = await self._store.batch_snapshot(run_id, part_id, expected_generation=generation)
        if stored is None:
            return False
        snapshot = BatchJobSnapshot.from_json(stored)
        return snapshot.status not in _TERMINAL_BATCH_STATUSES

    async def _prepare(
        self,
        pool: BatchPool,
        request: CompletionRequest,
        compiled: CompiledJob,
    ) -> ProviderBatchOperation:
        return await _offload(
            pool.prepare_submission,
            request,
            validate_result=compiled.validator,
            validator_id=compiled.validator_id,
        )

    async def _defer(self, pool: BatchPool, run_id: str, generation: int) -> None:
        await self._store.defer(
            run_id,
            pool.execution.polling_interval_seconds,
            expected_generation=generation,
        )
