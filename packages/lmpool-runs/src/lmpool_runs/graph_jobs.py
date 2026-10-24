
from __future__ import annotations

from dataclasses import dataclass

from lmpool.errors import ConfigurationError

from lmpool_runs.stopping import AcceptedResultEvidence


@dataclass(frozen=True, slots=True)
class GraphNodeBinding:
    parent_run_id: str
    node_id: str
    generation: int
    lease_owner: str
    input_fingerprint: str
    upstream: tuple[AcceptedResultEvidence, ...] = ()

    def __post_init__(self) -> None:
        if any(
            not isinstance(value, str) or not value
            for value in (
                self.parent_run_id,
                self.node_id,
                self.lease_owner,
            )
        ):
            raise ConfigurationError("graph node binding requires parent, node and lease ids")
        if (
            isinstance(self.generation, bool)
            or not isinstance(self.generation, int)
            or self.generation < 0
        ):
            raise ConfigurationError("graph node generation must be a non-negative integer")
        AcceptedResultEvidence(self.node_id, 1, self.input_fingerprint)
        evidence = tuple(self.upstream)
        if any(not isinstance(value, AcceptedResultEvidence) for value in evidence):
            raise ConfigurationError("graph input evidence must be typed")
        if len({value.part_id for value in evidence}) != len(evidence):
            raise ConfigurationError("graph input evidence must have unique node ids")
        object.__setattr__(self, "upstream", evidence)


@dataclass(frozen=True, slots=True)
class GraphNodeRunView:
    parent_run_id: str
    node_id: str
    generation: int
    child_run_id: str
    input_fingerprint: str
    upstream: tuple[AcceptedResultEvidence, ...]
