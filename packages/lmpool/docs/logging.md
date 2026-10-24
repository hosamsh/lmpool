# Application logging

Configure application handlers explicitly when using core pools or provider SDKs.

## Integration logging

The application also owns SDK/HTTP log destinations. Attach
`lmpool.logging.SDKHTTPLogFilter` to every console/file/telemetry handler that
needs protection, including handlers on named loggers. With queued logging,
filter the producer's `QueueHandler` before formatting/enqueuing. See
[Protect application logs](logging.md#protect-application-logs) for new-application
and already-configured-framework examples, covered logger namespaces and scope.
Importing lmpool installs no such filter; trace content settings do not protect
application logs. Keep operational error summaries free of raw SDK response
bodies and arbitrary foreign exception text.

## Protect application logs

Configure logging before constructing SDK clients or sending requests. HTTP
request URLs can contain query credentials, and SDK debug/error records can
contain request bodies or provider responses. `lmpool` leaves application logging
configuration to the application: **importing the library does not install log
protection**, and `trace_config.capture_content` affects file traces only.

For a new application that configures its own handlers:

```python
import logging
from lmpool.logging import SDKHTTPLogFilter

handler = logging.StreamHandler()
handler.addFilter(SDKHTTPLogFilter())
logging.basicConfig(level=logging.INFO, handlers=[handler])
```

If your framework already configures logging, attach the filter to its existing
handlers instead; `logging.basicConfig` normally does nothing when root handlers
already exist:

```python
import logging
from lmpool.logging import SDKHTTPLogFilter

for handler in logging.getLogger().handlers:
    handler.addFilter(SDKHTTPLogFilter())
```

Apply this to every destination that needs protection: console, files, telemetry
and handlers attached directly to named loggers. The loop above covers root
handlers only. For queued logging, attach it to the producer's `QueueHandler`
before records are formatted or enqueued. Filters on a root **logger** do not
filter records propagated by child loggers; filters belong on the handlers.

`SDKHTTPLogFilter` suppresses all records from `openai`, `anthropic`, `httpx`,
`httpx2`, `httpcore`, `httpcore2` and their child loggers at every severity,
including SDK warnings/errors. It preserves application and `lmpool` records.
This is namespace-based suppression, not credential redaction: other provider
namespaces, unfiltered handlers, arbitrary application messages and explicitly
inspected native exception context remain your responsibility. Prefer
header/environment authentication over credentials embedded in URLs.
