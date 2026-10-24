
from collections.abc import Mapping
from typing import TYPE_CHECKING

from lmpool_resilience.types import FailureKind

if TYPE_CHECKING:
    from lmpool.response import Usage

__all__ = ["FailureKind"]


STRUCTURAL_STATUS_CODES = frozenset({400, 401, 403, 404, 410, 413, 422})


class LMPoolError(Exception):
    pass


class BatchError(LMPoolError):
    def __init__(self, message: str, *, snapshot: object | None = None) -> None:
        super().__init__(message)
        self.snapshot = snapshot


class NonBatchablePoolError(BatchError):
    pass


class NoBatchCapableModelsError(BatchError):
    pass


class BatchBackendConfigurationError(BatchError):
    pass


class BatchPlanningError(BatchError):
    pass


class BatchSubmissionError(BatchError):
    pass


class BatchRefreshError(BatchError):
    pass


class BatchResultError(BatchError):
    pass


class BatchCancellationError(BatchError):
    pass


class BatchSnapshotError(BatchError):
    pass


class BatchSnapshotVersionError(BatchSnapshotError):
    pass


class BatchPoolMismatchError(BatchError):
    pass


class BatchValidatorMismatchError(BatchError):
    pass


class BatchNotCompleteError(BatchError):
    pass


class BatchPollRetriesExhaustedError(BatchError):
    pass


class BatchFailedError(BatchError):
    pass


class BatchCancelledError(BatchError):
    pass


class ConfigurationError(LMPoolError):
    pass


class InvalidModelConfigError(ConfigurationError):
    pass


class InvalidPolicyError(ConfigurationError):
    pass


class NoModelsConfiguredError(ConfigurationError):
    pass


class PoolClosedError(ConfigurationError):
    pass


class ConflictingQuotaError(ConfigurationError):
    pass


class UnsupportedBackendError(ConfigurationError):
    pass


class UnknownProviderError(ConfigurationError):
    pass


class ProviderCapabilityError(ConfigurationError):
    pass


class RequestError(LMPoolError):
    pass


class InvalidRequestError(RequestError):
    pass


class UnsupportedSchemaFeatureError(InvalidRequestError):
    pass


class ModelFitError(RequestError):
    pass


class RequestTooLargeError(ModelFitError):
    pass


class CostPolicyError(RequestError):
    pass


class SchedulingError(RequestError):
    pass


class CapacityTimeoutError(RequestError):
    pass


class InvalidSourceError(RequestError):
    pass


class BackendError(LMPoolError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after: float | None = None,
        classification: FailureKind,
        usage: "Usage | None" = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.provider_code = provider_code
        self.retry_after = retry_after
        self.classification = classification
        self.usage = usage


class ModelUnavailableError(BackendError):
    def __init__(self, message: str) -> None:
        super().__init__(message, classification=FailureKind.TRANSIENT)


class RateLimitedError(BackendError):
    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        provider_code: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            provider_code=provider_code,
            retry_after=retry_after,
            classification=FailureKind.TRANSIENT,
        )


class StructuredOutputError(BackendError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message, status_code=status_code, classification=FailureKind.STRUCTURAL)


class RejectedResultError(BackendError):
    def __init__(self, reason: str, *, usage: "Usage | None" = None) -> None:
        super().__init__(
            f"result rejected: {reason}", classification=FailureKind.REJECTED, usage=usage
        )
        self.reason = reason


class ContentFilterError(RejectedResultError):
    def __init__(
        self,
        finish_reason: str = "content_filter",
        annotation: Mapping[str, object] | None = None,
        *,
        usage: "Usage | None" = None,
    ) -> None:
        super().__init__(
            f"provider filtered the response (finish_reason={finish_reason})", usage=usage
        )
        self.finish_reason = finish_reason
        self.filter_annotation = annotation


class StreamInterruptedError(BackendError):
    def __init__(
        self,
        message: str,
        *,
        partial_content: str,
        usage: "Usage | None" = None,
        status_code: int | None = None,
        provider_code: str | None = None,
        classification: FailureKind = FailureKind.STRUCTURAL,
    ) -> None:
        super().__init__(
            message,
            status_code=status_code,
            provider_code=provider_code,
            classification=classification,
            usage=usage,
        )
        self.partial_content = partial_content


class BackendExhaustedError(BackendError):
    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message, status_code=status_code, classification=FailureKind.STRUCTURAL)
