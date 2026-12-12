from lmpool.providers import PROVIDER_CONTRACT_VERSION, ProviderAdapter, ProviderCapabilities

from .anthropic import AnthropicBackend, validate_anthropic_model
from .connections import anthropic_connection, azure_openai_connection, openai_connection
from .openai import AzureOpenAIBackend, OpenAIBackend, validate_openai_model

_CAPABILITIES = ProviderCapabilities(
    online_completion=True, streaming=True, structured_output=True, provider_batch=True
)
OPENAI = ProviderAdapter(
    name="openai",
    contract_version=PROVIDER_CONTRACT_VERSION,
    capabilities=_CAPABILITIES,
    model_validator=validate_openai_model,
    backend_factory=OpenAIBackend,
    label="OpenAI",
    connection=openai_connection(),
)
AZURE_OPENAI = ProviderAdapter(
    name="azure_openai",
    contract_version=PROVIDER_CONTRACT_VERSION,
    capabilities=_CAPABILITIES,
    model_validator=validate_openai_model,
    backend_factory=AzureOpenAIBackend,
    label="Azure OpenAI",
    connection=azure_openai_connection(),
)
ANTHROPIC = ProviderAdapter(
    name="anthropic",
    contract_version=PROVIDER_CONTRACT_VERSION,
    capabilities=_CAPABILITIES,
    backend_factory=AnthropicBackend,
    label="Anthropic",
    connection=anthropic_connection(),
    model_validator=validate_anthropic_model,
)
