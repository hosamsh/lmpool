
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from lmpool.backends.base import create_usage
from lmpool.execution.reducer import ReductionInput, SimpleReducer
from lmpool.execution.units import (
    Completed,
    ExecutionError,
    WastedCall,
    completed_unit_id,
    cost_for,
    result_chunk_index,
    result_part_id,
)
from lmpool.planning.plan import ExecutionPlan
from lmpool.request import CompletionRequest
from lmpool.response import CompletionItem, CompletionResponse, Usage
from lmpool.structured import structured_metadata_for_content


@dataclass(frozen=True, slots=True)
class ResponseAssembler:
    reducer: SimpleReducer = field(default_factory=SimpleReducer)

    def build(
        self,
        request: CompletionRequest,
        plan: ExecutionPlan,
        completed: Sequence[Completed],
        wasted: Sequence[WastedCall] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> CompletionResponse:
        usage = create_usage()
        cost = Decimal("0")
        model_names: list[str] = []
        for item in completed:
            usage = usage + item.result.usage
            cost += item.cost
            if item.result.model_name not in model_names:
                model_names.append(item.result.model_name)
        for waste in wasted:
            usage = usage + waste.usage
            cost += cost_for(waste.model_spec, waste.usage)

        parts = tuple(request.parts)
        if not parts:
            return self._simple_response(request, completed, usage, cost, model_names, metadata)
        return self._multipart_response(
            request, plan, completed, wasted, usage, cost, model_names, metadata
        )

    def _simple_response(
        self,
        request: CompletionRequest,
        completed: Sequence[Completed],
        usage: Usage,
        cost: Decimal,
        model_names: Sequence[str],
        metadata: Mapping[str, Any] | None,
    ) -> CompletionResponse:
        if len(completed) != 1:
            raise ExecutionError("Simple chat execution returned multiple items.")
        response_metadata = dict(metadata or {})
        structured_metadata = _structured_metadata_for(request, completed[0].result.content)
        if structured_metadata is not None:
            response_metadata["structured"] = structured_metadata
        return CompletionResponse(
            content=completed[0].result.content,
            items={},
            usage=usage,
            cost=cost,
            model_names=tuple(model_names),
            metadata=response_metadata,
        )

    def _multipart_response(
        self,
        request: CompletionRequest,
        plan: ExecutionPlan,
        completed: Sequence[Completed],
        wasted: Sequence[WastedCall],
        usage: Usage,
        cost: Decimal,
        model_names: Sequence[str],
        metadata: Mapping[str, Any] | None,
    ) -> CompletionResponse:
        expected_part_ids = tuple(part.id for part in request.parts)
        consumed_unit_ids = {
            unit_id for unit in plan.reduce_units for unit_id in unit.chunk_unit_ids
        }
        reduction_inputs = [
            ReductionInput(
                part_id=result_part_id(item),
                content=item.result.content,
                chunk_index=result_chunk_index(item),
                metadata=item.result.raw_metadata,
            )
            for item in completed
            if completed_unit_id(item) not in consumed_unit_ids
        ]
        reduced = self.reducer.reduce(reduction_inputs, expected_part_ids=expected_part_ids)

        usage_by_part: dict[str, Usage] = defaultdict(create_usage)
        cost_by_part: dict[str, Decimal] = defaultdict(lambda: Decimal("0"))
        models_by_part: dict[str, list[str]] = defaultdict(list)
        raw_by_part: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for item in completed:
            part_id = result_part_id(item)
            usage_by_part[part_id] = usage_by_part[part_id] + item.result.usage
            cost_by_part[part_id] += item.cost
            if item.result.model_name not in models_by_part[part_id]:
                models_by_part[part_id].append(item.result.model_name)
            raw_by_part[part_id].append(item.result.raw_metadata)
        for waste in wasted:
            if waste.part_id is not None:
                usage_by_part[waste.part_id] = usage_by_part[waste.part_id] + waste.usage
                cost_by_part[waste.part_id] += cost_for(waste.model_spec, waste.usage)

        items: dict[str, CompletionItem] = {}
        for part_id, content in reduced.items():
            item_metadata: dict[str, Any] = {"chunks": raw_by_part[part_id]}
            structured_metadata = _structured_metadata_for(request, content)
            if structured_metadata is not None:
                item_metadata["structured"] = structured_metadata
            items[part_id] = CompletionItem(
                content=content,
                usage=usage_by_part[part_id],
                cost=cost_by_part[part_id],
                model_names=tuple(models_by_part[part_id]),
                metadata=item_metadata,
            )
        return CompletionResponse(
            content=None,
            items=items,
            usage=usage,
            cost=cost,
            model_names=tuple(model_names),
            metadata=metadata or {},
        )


def _structured_metadata_for(
    request: CompletionRequest,
    content: str,
) -> Mapping[str, Any] | None:
    response_format = request.response_format
    if response_format is None:
        return None
    return structured_metadata_for_content(content, response_format)


__all__ = ["ResponseAssembler"]
