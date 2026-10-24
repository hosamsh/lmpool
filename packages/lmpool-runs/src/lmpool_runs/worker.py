
from __future__ import annotations

import asyncio
import os
import signal
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from lmpool.errors import ConfigurationError
from lmpool.runtime import PoolRuntime
from lmpool.validation import require_finite_number

from lmpool_runs._shared import _offload, _sleep_or_stop, logger
from lmpool_runs.declarative import DEFAULT_STATE_PATH
from lmpool_runs.index import RunLocationRepository
from lmpool_runs.repository import RunRepository
from lmpool_runs.runtime import RuntimeConfig
from lmpool_runs.service import RunService


class IndexedRunWorker:
    def __init__(
        self,
        locations: RunLocationRepository,
        *,
        state_path: str | Path | None = None,
        backends: Mapping[str, Any] | None = None,
        runtime: PoolRuntime | None = None,
        runtime_config: RuntimeConfig | None = None,
    ) -> None:
        self.runtime_config = RuntimeConfig() if runtime_config is None else runtime_config
        self.runtime_config.require_supported()
        if locations.sqlite_config != self.runtime_config.sqlite:
            raise ConfigurationError("Worker and index SQLite runtime policies differ")
        self.locations = locations
        selected_state = self.runtime_config.state.path if state_path is None else state_path
        self.state_path = None if selected_state is None else Path(selected_state).resolve()
        self.backends = dict(backends or {})
        self._owns_runtime = runtime is None
        self.runtime = runtime or PoolRuntime(initial_fill=self.runtime_config.quota.initial_fill)
        self._services: dict[Path, RunService] = {}
        self._closed = False

    async def work_once(self) -> tuple[str, ...]:
        paths = (
            (self.state_path,)
            if self.state_path is not None
            else await _offload(self.locations.state_paths)
        )
        if not paths:
            paths = (
                self.runtime_config.state.path or await _offload(Path(DEFAULT_STATE_PATH).resolve),
            )
        results = await asyncio.gather(*(self._work_path(path) for path in paths))
        advanced: list[str] = []
        for result in results:
            advanced.extend(result)
        return tuple(advanced)

    async def _work_path(self, path: Path) -> tuple[str, ...]:
        try:
            service = await _offload(self._service, path)
            return await service.work_once()
        except ConfigurationError:
            raise
        except Exception as exc:
            logger.error(
                "lmpool.worker.database_failed",
                extra={
                    "state_path": str(path),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            return ()

    async def work_forever(
        self,
        *,
        poll_interval_seconds: float | None = None,
        stop: asyncio.Event | None = None,
    ) -> None:
        poll_interval_seconds = (
            self.runtime_config.worker.poll_interval_seconds
            if poll_interval_seconds is None
            else poll_interval_seconds
        )
        require_finite_number(
            poll_interval_seconds,
            "poll_interval_seconds",
            error_cls=ValueError,
            exclusive_minimum=0,
        )
        while stop is None or not stop.is_set():
            await self.work_once()
            await _sleep_or_stop(stop, poll_interval_seconds)

    def _service(self, path: Path) -> RunService:
        resolved = path.resolve()
        service = self._services.get(resolved)
        if service is None:
            repository = RunRepository(resolved, runtime_config=self.runtime_config)
            try:
                service = RunService(
                    repository,
                    backends=self.backends,
                    owns_repository=True,
                    runtime=self.runtime,
                    runtime_config=self.runtime_config,
                )
            except BaseException:
                repository.close()
                raise
            self._services[resolved] = service
        return service

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        failures: list[Exception] = []
        cancelled = False
        for service in list(self._services.values()):
            try:
                await service.aclose()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        self._services.clear()
        if self._owns_runtime:
            try:
                await self.runtime.aclose()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:
                failures.append(exc)
        if cancelled:
            raise asyncio.CancelledError
        if failures:
            raise ExceptionGroup("IndexedRunWorker close failed for some owned resources", failures)

    async def __aenter__(self) -> IndexedRunWorker:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


def install_stop_signals() -> tuple[asyncio.Event, Callable[[], None]]:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    installed: list[signal.Signals] = []

    def _on_signal(sig: signal.Signals) -> None:
        if not stop.is_set():
            stop.set()
            logger.warning("lmpool.worker.draining", extra={"signal": sig.name})
            sys.stderr.write("draining; repeat the signal to abandon now\n")
            return
        for installed_sig in installed:
            loop.remove_signal_handler(installed_sig)
        installed.clear()
        os.kill(os.getpid(), sig)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _on_signal, sig)
        except NotImplementedError:
            break
        installed.append(sig)

    def restore() -> None:
        for installed_sig in installed:
            loop.remove_signal_handler(installed_sig)
        installed.clear()

    return stop, restore
