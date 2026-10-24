# Provider setup

Start with [shared application setup](../../../.process/SETUP.md), then install the adapter extra for your provider. Configure [application logging](../../lmpool/docs/logging.md) before constructing SDK clients. For reusable profiles, see [connection configuration](configuration.md).

## Credentials, names and capabilities

| Provider | Environment | Meaning of pool `model` | Supported execution | Installation |
|---|---|---|---|---|
| `openai` | `OPENAI_API_KEY` | Provider model ID, e.g. `gpt-4o-mini` | Online completion, streamed transport, structured output; provider batch where the model supports it | `lmpool-providers[openai]`; batch engine requires `lmpool-batch` |
| `azure_openai` | `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`; optional `AZURE_OPENAI_API_VERSION` | Your account's **deployment name**, which may differ from the underlying model ID | Online completion/streaming/structured output; batch requires a batch-capable deployment | `lmpool-providers[openai]`; batch engine requires `lmpool-batch` |
| `anthropic` | `ANTHR_API_KEY` or `ANTHROPIC_API_KEY` | Claude model ID | Online completion, streamed transport, structured output; provider batch through the Message Batches API | `lmpool-providers[anthropic]`; batch engine requires `lmpool-batch` |
| `system_one` | `SYSTEM_ONE_API_KEY`; optional `SYSTEM_ONE_ENDPOINT`, `SYSTEM_ONE_AUTH`, or explicit profiles | Jev model ID/alias or Foundry deployment name, depending on endpoint | Typed decisions only; no completion, batch, or durable decision jobs | `uv add 'lmpool-providers[system-one]'`; see [service settings](system_one.md) |

Pool `name` is a local alias used by requests and judging specifications.
Azure deployment names are account-specific: replace sample names before a live
command. Judge/generator provider and model identities must match the configured
pool model exactly. Model availability, capabilities, limits and prices must be
checked for your account before paid execution; tutorial prices are illustrative.
Current Claude models think by default, and thinking tokens count toward
`max_output_tokens` on online and batch calls. Leave headroom even for short
answers (the Anthropic examples use 512); a budget spent on thinking fails with
`reached max_tokens before any text`. Anthropic pool models also accept
`provider_options: {effort: low}` (`low`, `medium`, `high`, `xhigh` or `max`),
sent as `output_config.effort` on online and batch calls; lower effort means
less thinking and cost. Providers without option support reject
`provider_options` when the pool is built or the run is submitted.

Anthropic caches prompts only when asked. Set `provider_options:
{prompt_cache: 5m}` (or `1h`) to mark the end of the shared prefix — the
request messages every part reuses, or the system prompt — so later calls read
it at the cached rate. Writes cost more than input (1.25x for `5m`, 2x for
`1h`), so a caching model must set `pricing.cache_write_input_per_1m` (and
`batch_cache_write_input_per_1m` for batch models) or the pool refuses to
build. Prefixes shorter than the model's minimum (512 tokens on current
models) are not cached and cost nothing extra. Usage reports writes as
`cache_write_input_tokens` and reads as `cached_input_tokens`.

Run lifecycle commands load `.env` from the **current working directory**, then reads
the environment. Existing shell exports take precedence. Pool YAML interpolates
`${VAR}` and `${VAR:-default}`; missing required variables fail during loading.
Library functions such as `load_pool` do not load `.env` automatically. For the
Python scripts in these guides, export credentials in the shell:

```bash
export OPENAI_API_KEY=your-key
```

Repository provider examples explicitly call `load_dotenv()` where documented;
the live sample runner launches them from the repository root, so they read
that directory's `.env`. These entry points retain shell
precedence. Local analysis/calibration fixtures need no credentials. Validation
can still require environment values explicitly referenced by a pool file.
