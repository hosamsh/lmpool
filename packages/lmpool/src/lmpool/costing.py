from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmpool.model import ModelPricing

_ONE_MILLION = Decimal("1000000")


def estimate_cost(
    pricing: ModelPricing | None,
    *,
    input_tokens: int,
    output_tokens: int,
    cached_input_tokens: int = 0,
    cache_write_input_tokens: int = 0,
    assume_cached: bool = True,
) -> Decimal:
    if pricing is None:
        return Decimal("0")

    total = max(0, input_tokens)
    if assume_cached:
        read = min(total, max(0, cached_input_tokens))
        written = min(total - read, max(0, cache_write_input_tokens))
    else:
        read = 0
        written = min(total, max(0, cached_input_tokens) + max(0, cache_write_input_tokens))
    regular = total - read - written
    return (
        Decimal(regular) * pricing.input_per_1m
        + Decimal(output_tokens) * pricing.output_per_1m
        + Decimal(read) * pricing.cached_rate()
        + Decimal(written) * pricing.cache_write_rate()
    ) / _ONE_MILLION
