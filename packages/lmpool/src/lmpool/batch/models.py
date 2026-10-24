
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, cast

from lmpool.errors import BatchSnapshotError

__all__ = [
    "ProviderBatchListing",
    "ProviderBatchRef",
    "ProviderBatchStatus",
    "freeze",
    "normalize_provider_status",
]

ProviderBatchStatus = Literal[
    "validating",
    "queued",
    "running",
    "finalizing",
    "completed",
    "failed",
    "expired",
    "cancelling",
    "cancelled",
]

_PROVIDER_STATUSES = frozenset(
    {
        "validating",
        "queued",
        "running",
        "finalizing",
        "completed",
        "failed",
        "expired",
        "cancelling",
        "cancelled",
    }
)


def freeze(value: Mapping[str, Any] | None = None) -> Mapping[str, Any]:
    return MappingProxyType(dict(value or {}))


def normalize_provider_status(value: str) -> ProviderBatchStatus:
    normalized = value.strip().lower().replace("in_progress", "running")
    if normalized not in _PROVIDER_STATUSES:
        raise BatchSnapshotError(f"unknown provider batch status: {value!r}")
    return cast(ProviderBatchStatus, normalized)


def _optional_str(value: object) -> str | None:
    return None if value is None else str(value)


def _mapping(value: object, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise BatchSnapshotError(f"{label} must be a mapping")
    return cast(Mapping[str, Any], value)


@dataclass(frozen=True, slots=True)
class ProviderBatchRef:
    provider: str
    pool_model_name: str
    provider_model: str
    submission_key: str
    external_batch_id: str
    input_file_id: str | None
    status: ProviderBatchStatus
    raw_status: str
    custom_ids: tuple[str, ...] = ()
    output_file_id: str | None = None
    error_file_id: str | None = None
    request_count: int = 0
    created_at: str | None = None
    completed_at: str | None = None
    last_refreshed_at: str | None = None
    extra: Mapping[str, Any] = field(default_factory=freeze)

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", normalize_provider_status(self.status))
        object.__setattr__(self, "custom_ids", tuple(self.custom_ids))
        object.__setattr__(self, "extra", freeze(self.extra))

    @property
    def terminal(self) -> bool:
        return self.status in {"completed", "failed", "expired", "cancelled"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "pool_model_name": self.pool_model_name,
            "provider_model": self.provider_model,
            "submission_key": self.submission_key,
            "external_batch_id": self.external_batch_id,
            "input_file_id": self.input_file_id,
            "status": self.status,
            "raw_status": self.raw_status,
            "custom_ids": list(self.custom_ids),
            "output_file_id": self.output_file_id,
            "error_file_id": self.error_file_id,
            "request_count": self.request_count,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "last_refreshed_at": self.last_refreshed_at,
            "extra": dict(self.extra),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ProviderBatchRef:
        try:
            return cls(
                provider=str(value["provider"]),
                pool_model_name=str(value["pool_model_name"]),
                provider_model=str(value["provider_model"]),
                submission_key=str(value["submission_key"]),
                external_batch_id=str(value["external_batch_id"]),
                input_file_id=_optional_str(value.get("input_file_id")),
                status=normalize_provider_status(str(value["status"])),
                raw_status=str(value["raw_status"]),
                custom_ids=tuple(str(item) for item in value.get("custom_ids", ())),
                output_file_id=_optional_str(value.get("output_file_id")),
                error_file_id=_optional_str(value.get("error_file_id")),
                request_count=int(value.get("request_count", 0)),
                created_at=_optional_str(value.get("created_at")),
                completed_at=_optional_str(value.get("completed_at")),
                last_refreshed_at=_optional_str(value.get("last_refreshed_at")),
                extra=_mapping(value.get("extra", {}), "provider ref extra"),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise BatchSnapshotError(f"invalid provider batch reference: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ProviderBatchListing:
    provider: str
    external_batch_id: str
    status: ProviderBatchStatus
    raw_status: str
    request_count: int
    created_at: str
    completed_at: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", normalize_provider_status(self.status))
        if not self.provider:
            raise BatchSnapshotError("provider batch listing provider must not be empty")
        if not self.external_batch_id:
            raise BatchSnapshotError("provider batch listing external_batch_id must not be empty")
        if not self.created_at:
            raise BatchSnapshotError("provider batch listing created_at must not be empty")
        if type(self.request_count) is not int or self.request_count < 0:
            raise BatchSnapshotError("provider batch listing request_count must be non-negative")

    @property
    def terminal(self) -> bool:
        return self.status in {"completed", "failed", "expired", "cancelled"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "external_batch_id": self.external_batch_id,
            "status": self.status,
            "raw_status": self.raw_status,
            "request_count": self.request_count,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
        }
