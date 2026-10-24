# Calibration configuration

Calibration helpers consume typed options explicitly. Optional workspace resolution is provided by runs; standalone helper calls do not discover workspace settings.

## Pure helpers

Helpers never load workspace/environment themselves. Core's neutral
`ConfigurationDescriptor` carries a typed parser, schema and owner identity.
`CompilerRegistry.register_configuration` accepts explicit descriptors; the
calibration evaluation compiler contributes them when installed. Registration
never injects helper options into unrelated jobs.

```python
from pathlib import Path
from lmpool_calibration.configuration import configuration_descriptors
from lmpool_runs.compilers import CompilerRegistry
from lmpool_runs.configuration import ApplicationConfig, resolve_helper_configuration

registry = CompilerRegistry()
for descriptor in configuration_descriptors():
    registry.register_configuration(descriptor)
config = ApplicationConfig({"helpers": {"calibration": {
    "temperature": {"logit_clip": 0.001, "bounds": [0.1, 20]}
}}}, base_path=Path.cwd())
resolved = resolve_helper_configuration(
    config, "calibration.temperature", env={}, registry=registry,
)
# Pass resolved.options as temperature= to fit_correction(...).
```

Registered `helpers.calibration` sections are `evaluation`, `probability`,
`fit_context`, `selection`, `temperature`, `reference_evaluation` and `regression`.
Their typed APIs consume the options explicitly. Scalar env paths include
`LMPOOL__HELPERS__CALIBRATION__TEMPERATURE__LOGIT_CLIP`.
Temperature clipping/bounds appear in artifacts; ordinal weighting (`linear`
or `quadratic`) appears in reference reports and their policy hashes.
Durable calibration keeps `job.split`, `job.slices`, `job.manifest`,
`job.resampling`, owned by `EvaluationSpec`; there is no `job.evaluation` alias.

Standalone `lmpool calibration evaluate --resampling POLICY` loads a bounded
JSON/YAML bootstrap policy. CSV import exposes `--max-csv-bytes` and
`--max-csv-records`, with strict contextual quoting/field errors. Runs exposes
tabular host defaults under `runtime.inputs.tabular`; pure helper calls receive
`TabularInputLimits` explicitly.
