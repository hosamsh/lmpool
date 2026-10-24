# lmpool-llm-simulator

Simulate LLM provider responses, streaming, retries, rate limits, typed decisions
and persistent batch jobs when testing applications that use lmpool. Scenarios
contain predefined responses and synthetic usage. The simulator makes no model
calls and does not generate answers from prompts.

Install `lmpool-llm-simulator` alongside your application. In this repository,
`uv sync` installs it for the examples and development checks. The eight
product libraries do not depend on the simulator.

## Provider configuration

The `lmpool.providers` entry point registers `provider: scripted`. Each model
names a packaged example fixture and pins its exact bytes:

```yaml
provider: scripted
model: SCENARIO_NAME@sha256:FIXTURE_SHA256
```

Use `scenario_model(name)` to obtain a pin when authoring a new example; save
that value in its pool configuration. Existing runs retain the pin in their
captured pool revision. A missing fixture, changed digest, or unmatched request
fails explicitly. No scenario path, environment setting, call index, or live
provider fallback selects an answer.

Bundled fixtures live in `src/lmpool_llm_simulator/fixtures/` and ship in the wheel. They
contain versioned request/answer cases, synthetic usage, and actual fixture
model identities. Matching includes the messages, content, part/chunk identity,
output budget, temperature, and structured response contract. Pool model aliases
and tracing unit IDs are attribution hints and do not select answers. Calls can
arrive in any order. Unknown fixture fields are retained in typed values.

The `scripted` adapter supports completion, structured responses, explicit stream
chunks with terminal usage, and provider-facing batch operations. The separate
`scripted_decision` adapter supports typed boolean/choice/rubric answers. A
discovered decision backend answers from the scenario pin the pool dispatches
as `DecisionCall.model` (each pool model's configured `model`); direct calls set
`DecisionCall.model` or use an instance-bound `ScriptedDecisionBackend(pin)`,
which rejects a different dispatched pin.

Stateful scenarios append an explicit store and namespace to their model pin:

```text
SCENARIO@sha256:DIGEST?state=%2Ftmp%2Fprovider.db&scope=example-run
```

`scenario_model(name, state=path, scope=namespace)` constructs this value.
The store path must be absolute. Batch operations and fault scripts require
their own SQLite store, separate from any runs database. SQLite transactions
protect concurrent instances/processes. Submission keys bind immutable inputs;
repeated submission returns the same reference, and pending/completed/cancelled
state and actual results survive restarts. Completed results can be collected
repeatedly. Closing a backend preserves this remote-provider simulation state.

Fault lists are scoped by namespace, pinned scenario, request fingerprint and
operation, so concurrent scheduling cannot consume another request's script.
Each fault declares a core `transient`, `structural`, or `rejected`
classification, with optional HTTP status and retry delay. Rate limits use
`transient` plus status 429. Progress commits even when a completion/decision
call or batch submission fails. Batch submission intents remain bound after
failure; accepted batches are never recreated. Per-item batch errors preserve
valid neighbors. Stream fixtures can also interrupt after a declared chunk.

Invalid annotation/probability fixtures return their raw answers unchanged so
the real acceptance validators reject them. Synthetic usage exercises
configured-price arithmetic; it incurs no provider charge and makes no claim
about model quality. Provider SDK HTTP serialization remains covered by native
adapter transport tests.

## Application scenarios

Applications can ship their own versioned fixtures under an importable package's
`fixtures/` directory. For example, put `greeting-v1.json` in
`my_app/fixtures/` and include it in your application's wheel. Each JSON fixture
uses schema version 1, a matching `name`, and a non-empty `cases` array. A case
declares its name, exact request, content, usage and model identity. Use
`request_document()` or `decision_document()` to construct matching requests.

This authoring example creates a completion fixture in your application's source:

<!-- doc-test: script=create_fixture.py -->
```python
import json
from pathlib import Path

from lmpool import Message
from lmpool.contracts import ProviderCall
from lmpool_llm_simulator import request_document

call = ProviderCall(
    model="", messages=(Message.user("Hello"),), max_output_tokens=16,
)
fixture = {
    "schema_version": 1,
    "name": "greeting-v1",
    "cases": [{
        "name": "greeting",
        "request": request_document(call),
        "content": "Hello from the simulator.",
        "usage": {"input_tokens": 1, "output_tokens": 5},
        "model_name": "simulated-greeting",
    }],
}
directory = Path("my_app/fixtures")
directory.mkdir(parents=True, exist_ok=True)
(directory / "greeting-v1.json").write_text(json.dumps(fixture))
```

Select that fixture through the public API:

```python
from lmpool_llm_simulator import scenario_model

model = scenario_model("greeting-v1", fixture_package="my_app")
```

Use this model value with `provider: scripted`. It includes both the fixture's
digest and `fixture_package=my_app`. Fresh CLI workers resolve the same fixture
from the installed application package and verify its bytes before answering.
Keep the generated pin in your pool configuration. Changing a fixture requires
an explicit new pin. `scripted_config()` and `example_pool_config()` also accept
`fixture_package` for applications building pools in Python.

Automated offline verification blocks outbound sockets in every child
process while using ordinary provider discovery and the installed CLI.
