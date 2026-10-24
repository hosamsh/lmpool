
from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from lmpool.batch.models import ProviderBatchListing
from lmpool.batch.protocol import BatchListingBackend
from lmpool.errors import BatchBackendConfigurationError, ConfigurationError
from lmpool_batch.pool import BatchPool


class ProviderBatchReferenceStore(Protocol):
    def provider_batch_ids(self, provider: str) -> frozenset[str]: ...


@dataclass(frozen=True, slots=True)
class OrphanBatchReport:
    provider: str
    pool_model_name: str
    scanned_count: int
    referenced_count: int
    candidates: tuple[ProviderBatchListing, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "pool_model_name": self.pool_model_name,
            "scanned_count": self.scanned_count,
            "referenced_count": self.referenced_count,
            "candidates": [item.to_dict() for item in self.candidates],
            "warning": (
                "Candidates are active provider batches not referenced by the selected local "
                "state. A provider listing does not prove lmpool ownership. Include all state "
                "databases using this account and review exact IDs before cancellation. "
                "Stop submitters and workers first. State outside the selection and standalone "
                "snapshot files are not checked."
            ),
        }


@dataclass(frozen=True, slots=True)
class OrphanBatchCancellation:
    report: OrphanBatchReport
    cancelled: tuple[ProviderBatchListing, ...]

    def to_dict(self) -> dict[str, object]:
        value = self.report.to_dict()
        value["cancelled"] = [item.to_dict() for item in self.cancelled]
        return value


def _listing_backend(
    pool: BatchPool, *, provider: str, pool_model_name: str
) -> BatchListingBackend:
    model = next((item for item in pool.models if item.name == pool_model_name), None)
    if model is None:
        raise ConfigurationError(f"pool model {pool_model_name!r} is not configured")
    if model.provider != provider:
        raise ConfigurationError(
            f"pool model {pool_model_name!r} uses provider {model.provider!r}, not {provider!r}"
        )
    backend = pool.backends.get(model.name, pool.backends.get(model.provider))
    if not isinstance(backend, BatchListingBackend):
        raise BatchBackendConfigurationError(
            f"provider {provider!r} does not support bounded batch listing and cleanup"
        )
    return backend


async def inspect_orphan_batches(
    pool: BatchPool,
    repository: ProviderBatchReferenceStore,
    *,
    provider: str,
    pool_model_name: str,
    created_since: datetime,
    max_batches: int,
) -> OrphanBatchReport:
    if not isinstance(created_since, datetime) or created_since.utcoffset() is None:
        raise ConfigurationError("created_since must be a timezone-aware datetime")
    if type(max_batches) is not int or max_batches < 1:
        raise ConfigurationError("max_batches must be a positive integer")
    backend = _listing_backend(pool, provider=provider, pool_model_name=pool_model_name)
    references = await asyncio.to_thread(repository.provider_batch_ids, provider)
    listings = await backend.list_recent_batches(
        created_since=created_since, max_batches=max_batches
    )
    if len(listings) > max_batches or len({b.external_batch_id for b in listings}) != len(listings):
        raise ConfigurationError("provider batch listing exceeded its bound or repeated an ID")
    if any(b.provider != provider for b in listings):
        raise ConfigurationError("provider batch listing returned a different provider")
    references |= await asyncio.to_thread(repository.provider_batch_ids, provider)
    candidates = tuple(
        listing
        for listing in listings
        if not listing.terminal and listing.external_batch_id not in references
    )
    return OrphanBatchReport(
        provider=provider,
        pool_model_name=pool_model_name,
        scanned_count=len(listings),
        referenced_count=len(references),
        candidates=candidates,
    )


async def cancel_orphan_batches(
    pool: BatchPool,
    repository: ProviderBatchReferenceStore,
    *,
    provider: str,
    pool_model_name: str,
    created_since: datetime,
    max_batches: int,
    external_batch_ids: Iterable[str],
) -> OrphanBatchCancellation:
    if isinstance(external_batch_ids, (str, bytes)):
        raise ConfigurationError("external_batch_ids must be a collection of exact batch IDs")
    requested = frozenset(external_batch_ids)
    if not requested or any(
        not isinstance(item, str) or not item.strip() or item != item.strip() for item in requested
    ):
        raise ConfigurationError("at least one non-empty provider batch ID must be selected")
    report = await inspect_orphan_batches(
        pool,
        repository,
        provider=provider,
        pool_model_name=pool_model_name,
        created_since=created_since,
        max_batches=max_batches,
    )
    candidates = {item.external_batch_id: item for item in report.candidates}
    unavailable = sorted(requested - candidates.keys())
    if unavailable:
        raise ConfigurationError(
            "requested batch IDs are not active unreferenced candidates in this scan: "
            + ", ".join(unavailable)
        )
    backend = _listing_backend(pool, provider=provider, pool_model_name=pool_model_name)
    cancelled: list[ProviderBatchListing] = []
    for external_batch_id in sorted(requested):
        references = await asyncio.to_thread(repository.provider_batch_ids, provider)
        if external_batch_id in references:
            raise ConfigurationError(
                f"refusing to cancel batch now referenced by durable state: {external_batch_id}"
            )
        cancelled.append(await backend.cancel_listed_batch(candidates[external_batch_id]))
    return OrphanBatchCancellation(report=report, cancelled=tuple(cancelled))
