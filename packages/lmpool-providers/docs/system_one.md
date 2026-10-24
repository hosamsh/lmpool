# System One decision provider

Install `lmpool-providers[system-one]` and use `provider: system_one` for TypeSafe/Jev,
Microsoft Decision or another service implementing the supported System One API.
The backend sends `model`, the unchanged state string and named questions over HTTP.
It supports `noul` (boolean probability), `choice` and `score` questions.

| Setting | TypeSafe/Jev | Microsoft Decision |
|---|---|---|
| Full endpoint | `https://api.typesafe.ai/v1/systemone` | `https://RESOURCE.services.ai.azure.com/providers/microsoft/v1/systemone` |
| `options.auth` | `bearer` | `api_key`, or `bearer` for an Entra token |
| Model | Jev model ID or alias | Foundry deployment name |

Set the endpoint to the full HTTP(S) URL of a compatible decision API, such as
`https://decision.example/api/decide`. Any route is accepted; the backend does
not require or append `/v1/systemone`. Use `SYSTEM_ONE_ENDPOINT`, a connection
profile's `endpoint`, or `SystemOneBackend(endpoint=...)` to set the URL.
URLs cannot contain embedded credentials, a query string or a fragment.
The service URLs above follow the [TypeSafe API](https://docs.typesafe.ai/api/system-one)
and [Microsoft API](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision#call-the-decision-api).
Only the three question types above are exposed by this adapter.

## Connections

Set `SYSTEM_ONE_API_KEY` for a TypeSafe-only pool. The default endpoint is
`https://api.typesafe.ai/v1/systemone` and default authentication is `bearer`.
`SYSTEM_ONE_ENDPOINT` and `SYSTEM_ONE_AUTH` override those defaults.

For multiple services, define named workspace profiles and select each model's
`connection_profile`. Credentials reference environment variables containing keys
or tokens; the profile never contains the secret value:

```yaml
providers:
  jev:
    provider: system_one
    endpoint: https://api.typesafe.ai/v1/systemone
    credential: {env: TYPESAFE_API_KEY}
    options: {auth: bearer}
  foundry:
    provider: system_one
    endpoint: https://RESOURCE.services.ai.azure.com/providers/microsoft/v1/systemone
    credential: {env: AZURE_OPENAI_API_KEY_DECISION}
    options: {auth: api_key}
```

Use `provider: system_one`, `connection_profile: jev` and a Jev model ID on one
pool model; select `foundry` and an Azure deployment name on another. See the
[workspace walkthrough](../../lmpool-runs/docs/configuration.md#create-and-use-a-workspace)
for loading profiles. Endpoint, authentication mode, credential reference and
timeout are captured before execution; secret values are resolved when clients
are constructed. Different endpoints/accounts retain separate quota identities.

For Entra authentication, choose `bearer` and reference an environment variable
containing the access token. Refresh it before expiry. Applications that manage
refresh themselves can inject an authenticated `httpx.AsyncClient` into
`SystemOneBackend(client=..., endpoint=...)`. The caller closes injected clients.

## Results and failures

`result.answers` preserves boolean probabilities, selected choices and their full
probability distributions. Scores select the most probable declared rubric level;
ties select the first declared level. Expected scores, confidence and the full
provider response remain in `result.raw_metadata`. `result.model_name` identifies
the actual responding model; the pool computes cost from token usage and configured
prices. Missing or malformed answers, options, rubrics or usage are structural errors.

The pool owns retries and failover. Each backend attempt makes one HTTP request.
HTTP 400/401/403/404/422 failures are structural; 429 raises `RateLimitedError`
with available retry hints; 5xx, timeouts and connection failures are transient.
Diagnostics include status and request identifiers without response bodies or keys.
Owned clients use a 60-second default transport timeout and close with the pool.

Base imports and discovery work without `httpx`. Trying to execute without the
extra reports `pip install 'lmpool-providers[system-one]'`. No vendor SDK is needed.
Annotation decision tasks and durable decision jobs remain outside the supported
online decision operation.

## Migration

Replace `provider: typesafe` and `provider: microsoft_decision` with
`provider: system_one`, and replace their extras with `[system-one]`.
Use `from lmpool_providers.system_one import SystemOneBackend` in Python.
The former `JevBackend`/`MicrosoftDecisionBackend` modules and legacy root namespaces
are retired. No aliases or automatic configuration rewriting are supplied.

TypeSafe now sends the original state string directly, retains choice distributions
and classifies HTTP errors consistently with Microsoft Decision. Set explicit
profiles to retain vendor-specific credential variable names; implicit defaults
use `SYSTEM_ONE_*`. Existing Microsoft connection captures name the retired
provider/settings owner and are rejected explicitly. This does not rewrite stored
state or change unrelated compiler, run-schema or batch contracts.
