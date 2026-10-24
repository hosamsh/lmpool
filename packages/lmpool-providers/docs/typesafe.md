# System One with TypeSafe/Jev

Use the shared `system_one` provider for [TypeSafe/Jev](https://docs.typesafe.ai).
See [System One settings](system_one.md) for authentication, connection profiles,
results, error handling and migration from the former TypeSafe adapter.

## Install

```bash
uv add 'lmpool-providers[system-one]'
export SYSTEM_ONE_API_KEY=your-typesafe-key
```

The default endpoint is `https://api.typesafe.ai/v1/systemone`; authentication is
Bearer. For mixed-service pools, use the explicit profiles in the shared guide.

## Use

Save this as `typesafe-pool.yaml`. The limits and prices are illustrative; set
them for your account and selected model before a paid call.

<!-- doc-test: pool=typesafe-pool.yaml -->
```yaml
kind: online
models:
  - name: decisions
    provider: system_one
    model: jev-1.13
    limits:
      context_window: 8192
      max_output_tokens: 1024
      max_parallel_requests: 1
    pricing: {input_per_1m: 1, output_per_1m: 1}
tokenization: {kind: heuristic}
```

Save `decide.py` beside the pool file and run `uv run python decide.py`:

<!-- doc-test: script=decide.py -->
```python
import asyncio
import sys
from lmpool import BooleanQuestion, ChoiceQuestion, DecisionCall, ScoreQuestion, load_pool

async def main():
    async with load_pool("typesafe-pool.yaml") as pool:
        result = await pool.decide(
            DecisionCall(
                state="I was charged twice. Please fix this ASAP.",
                questions=(
                    BooleanQuestion("billing", "Is this about billing?"),
                    ChoiceQuestion("tone", "What is the customer's tone?",
                                   options=("calm", "frustrated", "angry")),
                    ScoreQuestion("urgency", "How urgent is it?",
                                  levels=("can wait", "this week", "today")),
                ),
            )
        )
    sys.stdout.write(str(result.answers) + "\n")
    return result

if __name__ == "__main__":
    result = asyncio.run(main())
```

Read `result.answers["billing"].probability_true`, `result.answers["tone"].choice`
and `.distribution`, and `result.answers["urgency"].level`. The unchanged state
string and all questions go in one request. The full response, including score
probabilities and confidence, remains in `result.raw_metadata`.

A decision-only model cannot execute `pool.complete`. Models in the same pool
may use separate connection profiles to route or fail over between services.
