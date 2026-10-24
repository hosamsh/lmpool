# lmpool-providers

Maintained adapters for OpenAI, Azure OpenAI, Anthropic and System One decision APIs,
including TypeSafe/Jev and Microsoft Decision. Install the transports you use:

```bash
pip install "lmpool-providers[openai,anthropic]"
pip install "lmpool-providers[system-one]"
```

The `system_one` provider uses one HTTP backend for both decision services. Configure
the endpoint, authentication and model/deployment through connection profiles.
It requires no TypeSafe or Azure SDK.

Adapters register through `lmpool.providers`. Discovery does not construct clients,
resolve credentials or import optional transports. Injected clients are borrowed;
owned clients close with their backend. Core keeps SDK-free mock payload formatting.

See [provider setup](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-providers/docs/setup.md),
[connection configuration](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-providers/docs/configuration.md),
[System One settings](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-providers/docs/system_one.md),
[TypeSafe/Jev example](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-providers/docs/typesafe.md)
and [Microsoft Decision example](https://github.com/hosamsh/lmpool/blob/master/packages/lmpool-providers/docs/microsoft_decision.md).
