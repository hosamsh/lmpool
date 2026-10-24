# lmpool-resilience

[User guide](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-resilience/docs/guide.md)

Dependency-free failure classification, retry/failover, and circuit-breaker
machinery. No LLM code, no workspace imports, no third-party dependencies —
retry any async operation across candidates.

- `retry_with_failover(candidates, call, ...)` owns attempt counts, backoff,
  jitter, and candidate failover; classification, normalization, and
  exhaustion are injected (sensible defaults included).
- `HealthRegistry`/`ModelHealthState` implement the circuit breaker with
  cooldown and probe semantics.

```
uv add lmpool-resilience
```
