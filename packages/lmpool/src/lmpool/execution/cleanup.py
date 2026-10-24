
from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import TypeVar

T = TypeVar("T")


async def finish_cleanup(operation: Awaitable[T]) -> T:
    pending = asyncio.ensure_future(operation)
    cancellation: asyncio.CancelledError | None = None
    while not pending.done():
        try:
            await asyncio.shield(pending)
        except asyncio.CancelledError as exc:
            cancellation = exc
    result = pending.result()
    if cancellation is not None:
        raise cancellation
    return result
