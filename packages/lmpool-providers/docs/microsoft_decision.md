# System One with Microsoft Decision

Use the shared `system_one` provider for a Foundry
[Microsoft-Decision-1](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision)
deployment. See [System One settings](system_one.md) for the common transport,
profiles, responses, failures and migration. No Azure or TypeSafe SDK is required.

## Install

```bash
uv add 'lmpool-providers[system-one]'
export SYSTEM_ONE_ENDPOINT=https://your-resource.services.ai.azure.com/providers/microsoft/v1/systemone
export SYSTEM_ONE_AUTH=api_key
export SYSTEM_ONE_API_KEY=your-foundry-key
```

Copy the resource endpoint, deployment name and API key from the Foundry deployment
page, and include the full `/providers/microsoft/v1/systemone` path above. For
Entra tokens, set `SYSTEM_ONE_AUTH=bearer` and put the token in the referenced
credential variable. Use explicit profiles when mixing services.

## Use

Save `microsoft-decision-pool.yaml`. The model is your **deployment name**.
Limits and prices below are illustrative; configure your deployment's actual
quota and account pricing before a paid call.

<!-- doc-test: pool=microsoft-decision-pool.yaml -->
```yaml
kind: online
models:
  - name: decisions
    provider: system_one
    model: Decision-1
    limits:
      context_window: 32768
      max_output_tokens: 256
      max_parallel_requests: 4
      requests_per_minute: 250
    pricing: {input_per_1m: 0.042, output_per_1m: 0.042}
tokenization: {kind: heuristic, chars_per_token: 4}
retry: {max_attempts: 2, backoff_seconds: 0.2}
```

Save `decide.py` beside the pool file and run `uv run python decide.py`:

<!-- doc-test: script=decide.py -->
```python
import asyncio
import sys
from lmpool import BooleanQuestion, ChoiceQuestion, DecisionCall, ScoreQuestion, load_pool

async def main():
    async with load_pool("microsoft-decision-pool.yaml") as pool:
        result = await pool.decide(
            DecisionCall(
                state="Checkout is down again for all EU customers. This is my third request.",
                questions=(
                    BooleanQuestion("repeat", "Has the customer contacted support before?"),
                    ChoiceQuestion("team", "Which team should handle this request?",
                                   options=("billing", "engineering", "support")),
                    ScoreQuestion("severity", "How severe is this issue?",
                                  levels=("cosmetic", "minor", "major", "critical")),
                ),
            ),
            timeout_seconds=30,
        )
    sys.stdout.write(str(result.answers) + "\n")
    return result

if __name__ == "__main__":
    result = asyncio.run(main())
```

Inspect boolean probabilities, selected options and distributions, and the most
probable declared score level in `result.answers`. The full response is retained
in `result.raw_metadata`. The reported `result.model_name` may differ from your
deployment name. `pool.decide` owns quotas, retry/failover and configured-price
cost accounting; the backend makes one HTTP request per attempt.

A 401 indicates credentials/authentication, 404 the full endpoint, and 422 the
model/deployment or question definition. HTTP 429 retains retry hints. See the
[shared failure policy](system_one.md#results-and-failures).
