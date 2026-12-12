# Provider connection configuration

For credentials and model naming, see [provider setup](setup.md). The [workspace walkthrough](../../lmpool-runs/docs/configuration.md#create-and-use-a-workspace) shows a complete profile and consuming pool.

## Provider connections

Define `providers.<name>` and select it with `models[].connection_profile`, as
in the [workspace example](../../lmpool-runs/docs/configuration.md#create-and-use-a-workspace). Supported profile owners are OpenAI, Azure OpenAI,
Anthropic and the shared System One decision adapter. Profiles carry
`provider`, `endpoint`, nonsecret `account`, `credential: {env: VARIABLE}`, and
positive `timeout_seconds`; Azure also supports `api_version`, and OpenAI
supports `options.organization` / `options.project`. System One supports
`options.auth` (`bearer` or `api_key`) and accepts the full HTTP(S) URL of a
compatible decision API at any path. It does not append a route to the endpoint.
Public OpenAI/Anthropic profiles require an account label; Azure resource endpoints can supply account
identity; System One derives its default account from the endpoint origin.
Built-in transport timeouts default to 600 seconds, System One to 60 seconds. Keep secret values in the referenced environment variable.

Unprofiled models resolve their adapter's endpoint/version defaults when the
run is accepted. Inspection needs no credential values. Endpoint/account/options
are captured; only credential values are resolved again at execution. Rotating
the value behind the same credential reference is supported. See the
[connection examples](../../lmpool-runs/docs/guide.md#7-preview-workspace-configuration)
for quota sharing and Python bindings. [System One profiles](system_one.md#connections)
can route TypeSafe/Jev and Microsoft Decision models through the same provider.
Scripted-provider profiles are deferred.

## Reasoning effort

Set `request_defaults.reasoning_effort` in a pool or override it in
`job.request.reasoning_effort`. Use `null` to clear an inherited request level.
The string `none` requests the lowest available effort. Model and deployment
names never determine capabilities.

| Provider | Native pin under `provider_options` | Allowed subset key | Native levels in order |
|---|---|---|---|
| OpenAI and Azure OpenAI | `reasoning_effort` | `supported_reasoning_efforts` | `none`, `minimal`, `low`, `medium`, `high`, `xhigh` |
| Anthropic | `effort` | `supported_efforts` | `low`, `medium`, `high`, `xhigh`, `max` |

For each model entry, `supports_reasoning: false` suppresses the request
field and rules out any native pin or subset. Otherwise a native pin wins
over the request. A subset must contain unique native levels and include
any pin. With neither a pin nor a request level, the provider chooses.

OpenAI and Azure map `max` to `xhigh`. Anthropic maps `none` and `minimal`
to `low`. Other levels keep their names. If a subset excludes the target,
the adapter picks the nearest level on the native scale. Ties favor the
lower level for `none`, `minimal` and `low`, and the higher level otherwise.
For example, add these fields to an Azure deployment that accepts only
three levels. A request for `none` will send `low`.

```yaml
supports_reasoning: true
provider_options:
  supported_reasoning_efforts: [low, medium, high]
```
