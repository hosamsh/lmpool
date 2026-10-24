
from __future__ import annotations

from importlib.metadata import EntryPoint, entry_points
from typing import cast

from lmpool.errors import ConfigurationError

from lmpool_runs._composition import compilation_capacity
from lmpool_runs.compilers.api import (
    AcceptanceValidator,
    CompiledJob,
    CompilerRegistry,
    IdentityJobProjections,
    InlineDocumentResolution,
    JobCompiler,
    JobKindDescriptor,
    MaterializedPart,
    RegisterableCompiler,
)
from lmpool_runs.compilers.builtin import (
    CompletionCompiler,
    GraphCompiler,
    PanelCompiler,
)


def default_compiler_registry(*, discover_plugins: bool = True) -> CompilerRegistry:
    registry = CompilerRegistry((CompletionCompiler(), PanelCompiler(), GraphCompiler()))
    if discover_plugins:
        for point in entry_points(group="lmpool.job_compilers"):
            registry.register(_load_compiler_entry_point(point))
    return registry


def _load_compiler_entry_point(point: EntryPoint) -> JobCompiler:
    try:
        loaded = point.load()
        compiler = loaded() if isinstance(loaded, type) else loaded
    except Exception as exc:
        raise ConfigurationError(
            f"Could not load job compiler plugin {point.name!r}: {exc}"
        ) from exc
    kind = getattr(compiler, "kind", None)
    methods = (
        getattr(compiler, "compile", None),
        getattr(compiler, "project_progress", None),
        getattr(compiler, "project_result", None),
    )
    if not isinstance(kind, str) or not all(callable(method) for method in methods):
        raise ConfigurationError(
            f"Job compiler plugin {point.name!r} must define string kind, compile(spec), "
            "project_progress(view), and project_result(result)"
        )
    return cast(JobCompiler, compiler)


__all__ = [
    "AcceptanceValidator",
    "CompiledJob",
    "CompilerRegistry",
    "CompletionCompiler",
    "GraphCompiler",
    "IdentityJobProjections",
    "InlineDocumentResolution",
    "JobCompiler",
    "JobKindDescriptor",
    "MaterializedPart",
    "PanelCompiler",
    "RegisterableCompiler",
    "compilation_capacity",
    "default_compiler_registry",
]
