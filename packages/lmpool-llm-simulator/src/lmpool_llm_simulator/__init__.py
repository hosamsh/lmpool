
from lmpool.providers import PROVIDER_CONTRACT_VERSION, ProviderAdapter, ProviderCapabilities

from .backend import ScriptedBackend
from .config import example_pool_config, scripted_config
from .decisions import ScriptedDecisionBackend, decision_document
from .fixtures import (
    ScenarioSelection,
    ScriptedCase,
    ScriptedFixture,
    request_document,
    scenario_model,
)
from .state import StateStore

__all__ = [
    "ScenarioSelection",
    "ScriptedBackend",
    "ScriptedCase",
    "ScriptedDecisionBackend",
    "ScriptedFixture",
    "StateStore",
    "adapter",
    "decision_adapter",
    "decision_document",
    "example_pool_config",
    "request_document",
    "scenario_model",
    "scripted_config",
]


def adapter() -> ProviderAdapter:
    return ProviderAdapter(
        name="scripted",
        contract_version=PROVIDER_CONTRACT_VERSION,
        capabilities=ProviderCapabilities(
            online_completion=True,
            structured_output=True,
            streaming=True,
            provider_batch=True,
        ),
        backend_factory=ScriptedBackend,
        label="Scripted offline completion and batch fixtures",
    )


def decision_adapter() -> ProviderAdapter:
    return ProviderAdapter(
        name="scripted_decision",
        contract_version=PROVIDER_CONTRACT_VERSION,
        capabilities=ProviderCapabilities(online_completion=False, decisions=True),
        backend_factory=ScriptedDecisionBackend,
        label="Scripted offline decision fixtures",
    )
