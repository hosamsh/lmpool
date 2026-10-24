
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from packaging.markers import Marker
from validate_artifacts import Distribution, check_artifacts, distributions

IMPORT_CHECK = """\
import importlib
import importlib.metadata as metadata
import importlib.util
import json
import sys
import sysconfig
from pathlib import Path

required, forbidden, runs, providers, compilers, sdk = json.loads(sys.argv[1])
site = Path(sysconfig.get_paths()["purelib"]).resolve()
canonical = list(required)
if "lmpool_adjudication" in required:
    canonical.append("lmpool_adjudication.analysis")
if runs:
    canonical.extend(
        name + ".runs"
        for name in ("lmpool_annotation", "lmpool_adjudication", "lmpool_calibration")
        if name in required
    )
for name in canonical:
    module = importlib.import_module(name)
    origin = Path(module.__file__).resolve()
    assert origin.is_relative_to(site), (name, origin)
    assert (origin.parent / "py.typed").is_file(), name
for name in (*forbidden, "lmpool_annotation_runs", "lmpool_adjudication_runs",
             "lmpool_adjudication_analysis", "lmpool_adjudication_calibration",
             "lmpool_adjudication_calibration_runs", "lmpool_typesafe", "lmpool_microsoft_decision",
             "lmpool_providers.typesafe", "lmpool_providers.microsoft_decision"):
    if name.startswith("lmpool_providers.") and "lmpool_providers" not in required:
        continue
    assert importlib.util.find_spec(name) is None, name
for name in ("openai", "anthropic", "typesafe_sdk", "httpx", "matplotlib"):
    if name != "httpx" or "httpx" in sdk or not set(sdk) & {"openai", "anthropic", "typesafe_sdk"}:
        assert (importlib.util.find_spec(name) is not None) == (name in sdk), name
    assert name not in sys.modules, f"base imports eagerly loaded {name}"
if not runs:
    assert "lmpool_runs" not in sys.modules
from lmpool.providers import discovered_providers
registry = discovered_providers()
assert set(registry.names()) == set(providers), registry.names()
if providers and not sdk and "openai" in providers:
    from lmpool.errors import BackendError
    for name, extra in (("openai", "openai"), ("azure_openai", "openai"),
                        ("anthropic", "anthropic"), ("system_one", "system-one")):
        backend = registry.require(name).backend_factory()
        try:
            backend._build_client()
        except BackendError as error:
            assert "lmpool-providers[" + extra + "]" in str(error), str(error)
        else:
            raise AssertionError("missing SDK did not fail: " + name)
    import asyncio
    from lmpool.contracts import ProviderCall
    from lmpool.request import Message

    async def check_anthropic_runtime():
        call = ProviderCall(model="probe", messages=(Message.user("probe"),))
        for operation in ("complete", "stream", "submit"):
            backend = registry.require("anthropic").backend_factory()
            try:
                if operation == "complete":
                    await backend.complete(call)
                elif operation == "stream":
                    await anext(backend.stream(call))
                else:
                    await backend.submit((), None, submission_key="probe")
            except BackendError as error:
                assert "lmpool-providers[anthropic]" in str(error)
            else:
                raise AssertionError("missing Anthropic SDK did not fail: " + operation)
    asyncio.run(check_anthropic_runtime())
for name in ("openai", "anthropic", "typesafe_sdk", "httpx"):
    assert name not in sys.modules, f"provider discovery eagerly loaded {name}"
if runs:
    from lmpool_runs import default_compiler_registry
    registry = default_compiler_registry()
    for kind, identity in compilers.items():
        compiler = registry.compiler(kind)
        assert [compiler.identity.name, compiler.identity.contract_version] == identity
entries = list(metadata.entry_points(group="console_scripts"))
assert sum(e.name == "lmpool" for e in entries) == 1
cli = next(e for e in entries if e.name == "lmpool")
assert cli.value == "lmpool.cli:main"
assert not any(e.name == "lmpool-calibration" for e in entries)
assert not Path(sys.executable).with_name("lmpool-calibration").exists()
from lmpool.cli import main
if not runs:
    assert main(["status", "R"]) == 2
if "lmpool_calibration" not in required:
    assert main(["calibration", "--help"]) == 2
else:
    import lmpool_calibration.cli as calibration
    try:
        calibration.main(["--help"], prog="lmpool calibration")
    except SystemExit as error:
        assert error.code == 0
    if not runs:
        assert "sqlite3" not in sys.modules
if not runs:
    assert "lmpool_runs" not in sys.modules
"""

COMPILERS = {
    "lmpool-annotation": {"annotation": ("lmpool.annotation", 3)},
    "lmpool-adjudication": {
        "adjudication": ("lmpool.adjudication", 4),
        "candidate_generation": ("lmpool.candidate_generation", 2),
        "tournament": ("lmpool.tournament", 2),
    },
    "lmpool-calibration": {
        "judge_calibration_evaluation": ("lmpool.judge_calibration_evaluation", 2),
        "judge_calibration_apply": ("lmpool.judge_calibration_apply", 1),
    },
}


def run(command: list[str], cwd: Path, *, stdout: int | None = None) -> None:
    subprocess.run(
        command,
        cwd=cwd,
        check=True,
        env={
            key: value
            for key, value in os.environ.items()
            if key not in {"PYTHONPATH", "VIRTUAL_ENV"}
        },
        stdout=stdout,
    )


def check_installations(
    folder: Path, rows: tuple[Distribution, ...], *, matrix: bool = False
) -> None:
    folder = folder.resolve()
    root = Path(__file__).resolve().parents[2]
    by_name = {row.name: row for row in rows}
    wheels = {row.name: next(folder.glob(f"{row.module}-{row.version}-*.whl")) for row in rows}
    scenarios: list[tuple[str, tuple[str, ...]]] = [(row.name, (row.name,)) for row in rows]
    scenarios += [
        ("custom-plugin", ("lmpool",)),
        ("annotation-runs", ("lmpool-annotation[runs]",)),
        ("adjudication-runs", ("lmpool-adjudication[runs]",)),
        ("calibration-runs", ("lmpool-calibration[runs]",)),
        ("provider-openai", ("lmpool-providers[openai]",)),
        ("provider-anthropic", ("lmpool-providers[anthropic]",)),
        ("provider-system-one", ("lmpool-providers[system-one]",)),
        ("provider-multiple", ("lmpool-providers[openai,anthropic]",)),
        ("calibration-runs-plots", ("lmpool-calibration[runs,plots]",)),
        (
            "combined",
            (
                *by_name,
                "lmpool-providers[openai,anthropic,system-one]",
                "lmpool-calibration[runs,plots]",
            ),
        ),
    ]
    with TemporaryDirectory(prefix="lmpool-install-check-") as directory:
        workdir = Path(directory)
        constraints = workdir / "constraints.txt"
        locked = tomllib.loads((root / "uv.lock").read_text())["package"]
        constraints.write_text(
            "".join(f"{name} @ {wheel.as_uri()}\n" for name, wheel in wheels.items())
            + "".join(
                f"{item['name']}=={item['version']}\n"
                for item in locked
                if "registry" in item["source"]
                and any(
                    Marker(marker).evaluate()
                    for marker in item.get("resolution-markers", ["python_version >= '3'"])
                )
            )
        )
        for label, requirements in scenarios:
            required: set[str] = set()
            extras: set[str] = set()
            pending = list(requirements)
            while pending:
                requirement = pending.pop()
                name = requirement.split("[")[0]
                if "[" in requirement:
                    for extra in requirement.split("[")[1].rstrip("]").split(","):
                        extras.add(extra)
                        pending.extend(by_name[name].extras[extra])
                name = name.split(">")[0]
                if name not in by_name:
                    continue
                if name not in required:
                    required.add(name)
                    pending.extend(by_name[name].dependencies)
            environment = workdir / label
            run(["uv", "venv", "--quiet", "--python", sys.executable, str(environment)], workdir)
            python = environment / "bin/python"
            run(
                [
                    "uv",
                    "pip",
                    "install",
                    "--quiet",
                    "--python",
                    str(python),
                    "--constraints",
                    str(constraints),
                    *requirements,
                ],
                workdir,
            )
            modules = sorted({module for name in required for module in by_name[name].namespaces})
            forbidden = sorted(
                {
                    module
                    for name in by_name.keys() - required
                    for module in by_name[name].namespaces
                }
            )
            providers = []
            if "lmpool-providers" in required:
                providers += [
                    "openai",
                    "azure_openai",
                    "anthropic",
                    "system_one",
                ]
            if "lmpool-llm-simulator" in required:
                providers += ["scripted", "scripted_decision"]
            compilers = {
                kind: identity
                for name in required
                for kind, identity in COMPILERS.get(name, {}).items()
            }
            sdk = []
            for extra, module in {
                "openai": "openai",
                "anthropic": "anthropic",
                "system-one": "httpx",
                "plots": "matplotlib",
            }.items():
                if extra in extras:
                    sdk.append(module)
            if "openai" in extras and "httpx" not in sdk:
                sdk.append("httpx")
            if "lmpool" in required:
                run(
                    [
                        str(python),
                        "-I",
                        "-c",
                        IMPORT_CHECK,
                        json.dumps(
                            [
                                modules,
                                forbidden,
                                "lmpool-runs" in required,
                                providers,
                                compilers,
                                sdk,
                            ]
                        ),
                    ],
                    workdir,
                )
                run([str(environment / "bin/lmpool"), "--help"], workdir, stdout=subprocess.DEVNULL)
                if "lmpool-calibration" in required:
                    run(
                        [str(environment / "bin/lmpool"), "calibration", "--help"],
                        workdir,
                        stdout=subprocess.DEVNULL,
                    )
            else:
                run([str(python), "-I", "-c", "import lmpool_resilience"], workdir)
            if matrix:
                check_behavior(root, workdir, environment, label)
            print(f"Installed package verified: {label}", flush=True)


def check_behavior(root: Path, workdir: Path, environment: Path, label: str) -> None:
    python = str(environment / "bin/python")
    constraints = str(workdir / "constraints.txt")
    if label == "custom-plugin":
        source = root / "tests/fixtures/provider_plugin"
        built = workdir / "custom-plugin-wheels"
        run(["uv", "build", str(source), "--out-dir", str(built)], workdir)
        run(
            [
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                python,
                "--constraints",
                constraints,
                str(next(built.glob("*.whl"))),
            ],
            workdir,
        )
        copied = workdir / "custom-plugin-example.py"
        shutil.copy2(source / "examples/verify_installed.py", copied)
        run([python, str(copied)], workdir)
    if label in {"lmpool-providers", "provider-system-one"}:
        copied = workdir / (label + "-sdk.py")
        shutil.copy2(
            root / "scripts/release/verify_system_one.py", copied
        )
        run(
            [python, str(copied), "--missing-extra" if label == "lmpool-providers" else "--check"],
            workdir,
        )
    if label == "calibration-runs-plots":
        run(
            [
                python,
                "-c",
                """
from pathlib import Path
from lmpool_calibration.plots import reliability_diagram
from lmpool_calibration.probability import ReliabilityBin
target = Path('reliability.png')
reliability_diagram((ReliabilityBin(0, 1, 10, 10, 0.7, 0.6),), str(target))
assert target.read_bytes().startswith(bytes.fromhex('89504e470d0a1a0a'))
assert target.stat().st_size > 1000
""",
            ],
            workdir,
        )
    if label == "lmpool-calibration":
        fixtures = workdir / "calibration-cli"
        shutil.copytree(root / "packages/lmpool-calibration/docs/fixtures", fixtures)
        output = fixtures / "report.json"
        run(
            [
                str(environment / "bin/lmpool"),
                "calibration",
                "evaluate",
                str(fixtures / "benchmark.json"),
                str(fixtures / "ballots.json"),
                "--manifest",
                str(fixtures / "manifest.json"),
                "--split",
                "test",
                "--output",
                str(output),
            ],
            fixtures,
        )
        report = json.loads(output.read_text())
        assert report["judges"][0]["stable_agreement"]["value"] == 1
        assert not tuple(fixtures.glob("*.db"))
    if label.startswith("provider-") and label not in {"provider-multiple"}:
        vendor = label.removeprefix("provider-")
        tests = {
            "openai": [
                "completion/test_openai_batch_results.py",
                "completion/test_owned_openai_retries.py",
            ],
            "anthropic": ["completion/test_anthropic.py", "completion/test_anthropic_batches.py"],
            "system-one": ["system_one/test_backend.py"],
        }[vendor]
        copied = workdir / (label + "-tests")
        shutil.copytree(
            root / "tests/lmpool-providers", copied, ignore=shutil.ignore_patterns("__*")
        )
        shutil.copy2(root / "tests/lmpool/_pool_testing.py", copied / "_pool_testing.py")
        run(
            [
                "uv",
                "pip",
                "install",
                "--quiet",
                "--python",
                python,
                "--constraints",
                constraints,
                "pytest",
                "pytest-asyncio",
            ],
            workdir,
        )
        run(
            [
                python,
                "-m",
                "pytest",
                "-q",
                "-o",
                "asyncio_mode=auto",
                "-o",
                f"pythonpath={copied}",
                *[str(copied / path) for path in tests],
            ],
            workdir,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path, help="directory containing built release artifacts")
    parser.add_argument(
        "--matrix", action="store_true", help="also run installed behavior checks"
    )
    args = parser.parse_args()
    rows = distributions(Path(__file__).resolve().parents[2], tag=None)
    check_artifacts(args.artifacts, rows)
    check_installations(args.artifacts, rows, matrix=args.matrix)


if __name__ == "__main__":
    main()
