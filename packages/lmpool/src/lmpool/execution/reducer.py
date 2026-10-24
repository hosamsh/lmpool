from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from lmpool.planning.plan import ReduceRequest, ReduceUnit
from lmpool.reduction import reduce_header


class ReductionError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ReductionInput:
    part_id: str
    content: str
    chunk_index: int | None = None
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class SimpleReducer:
    separator: str = "\n"

    def reduce(
        self,
        results: Iterable[ReductionInput],
        *,
        expected_part_ids: Iterable[str] | None = None,
    ) -> dict[str, str]:
        expected = set(expected_part_ids) if expected_part_ids is not None else None
        by_part: dict[str, list[ReductionInput]] = defaultdict(list)

        for result in results:
            if not result.part_id:
                raise ReductionError("Cannot reduce a result without a part id.")
            if expected is not None and result.part_id not in expected:
                raise ReductionError(f"Reduced result for unexpected part id {result.part_id!r}.")
            by_part[result.part_id].append(result)

        if expected is not None:
            missing = expected.difference(by_part)
            if missing:
                missing_names = ", ".join(sorted(missing))
                raise ReductionError(f"Missing backend result(s) for part id(s): {missing_names}.")

        reduced: dict[str, str] = {}
        for part_id, part_results in by_part.items():
            seen_indices: set[int] = set()
            for item in part_results:
                if item.chunk_index is None:
                    continue
                if item.chunk_index in seen_indices:
                    raise ReductionError(
                        f"Duplicate chunk {item.chunk_index} for part {part_id!r}."
                    )
                seen_indices.add(item.chunk_index)
            reduced[part_id] = self.separator.join(
                item.content
                for item in sorted(
                    part_results,
                    key=lambda item: (
                        item.chunk_index is None,
                        -1 if item.chunk_index is None else item.chunk_index,
                    ),
                )
            )
        return reduced


def build_reduce_request(
    reduce_unit: ReduceUnit,
    chunk_outputs: Sequence[tuple[int | None, str]],
) -> ReduceRequest:
    sections = [reduce_header(reduce_unit.part_id, reduce_unit.instructions)]
    for chunk_index, content in sorted(chunk_outputs, key=lambda item: item[0] or 0):
        label = "unknown" if chunk_index is None else str(chunk_index)
        sections.append(f"Chunk {label}:\n{content}")
    return ReduceRequest(
        id=reduce_unit.id,
        part_id=reduce_unit.part_id,
        messages=reduce_unit.messages,
        content="\n\n".join(sections),
        input_tokens=reduce_unit.input_tokens,
        requested_output_tokens=reduce_unit.requested_output_tokens,
        candidate_assignments=reduce_unit.candidate_assignments,
    )
