
from __future__ import annotations

import argparse
import configparser
import re
import sys
import tarfile
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from email.message import Message
from email.parser import Parser
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

from packaging.requirements import Requirement

FAMILY = frozenset(
    {
        "lmpool",
        "lmpool-resilience",
        "lmpool-providers",
        "lmpool-batch",
        "lmpool-runs",
        "lmpool-annotation",
        "lmpool-adjudication",
        "lmpool-calibration",
        "lmpool-llm-simulator",
    }
)

PROJECT_URLS = {
    "Documentation": "https://github.com/hosamsh/lmpool/blob/master/README.md",
    "Source": "https://github.com/hosamsh/lmpool",
    "Issues": "https://github.com/hosamsh/lmpool/issues",
}


@dataclass(frozen=True)
class Distribution:
    name: str
    version: str
    python: str
    module: str
    readme: str
    license_text: bytes
    dependencies: tuple[str, ...]
    namespaces: tuple[str, ...]
    extras: dict[str, tuple[str, ...]]
    entry_points: dict[str, dict[str, str]]
    requirements: tuple[str, ...]


def require(condition: object, message: str) -> None:
    if not condition:
        raise ValueError(message)


def distributions(root: Path, *, tag: str | None) -> tuple[Distribution, ...]:
    workspace = tomllib.loads((root / "pyproject.toml").read_text())
    version = workspace["project"]["version"]
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:(?:a|b|rc)\d+|\.dev\d+)?", version)
    if match is None:
        raise ValueError(f"unsupported release version: {version}")
    if tag is not None:
        require(tag == f"v{version}", f"tag {tag!r} does not match package version {version}")
    major, minor = int(match[1]), int(match[2])
    ceiling = f"{major}.{minor + 1}.0" if major == 0 else f"{major + 1}.0.0"
    require(
        re.search(rf"^{re.escape(version)}(?:\s|$)", (root / "CHANGELOG.txt").read_text(), re.M),
        f"release notes missing for {version}",
    )
    manifests = tuple(
        path / "pyproject.toml"
        for path in sorted((root / "packages").iterdir())
        if path.is_dir() and not path.name.startswith("__") and (path / "pyproject.toml").is_file()
    )
    projects = tuple(tomllib.loads(path.read_text())["project"] for path in manifests)
    names = {project["name"] for project in projects}
    require(names == FAMILY, f"expected nine distributions, found {sorted(names)}")
    rows = []
    for manifest, project in zip(manifests, projects, strict=True):
        name = project["name"]
        require(project["version"] == version, f"{name}: version drift from {version}")
        require(
            project.get("requires-python") == ">=3.11", f"{name}: Python support missing/drifted"
        )
        require(project.get("readme") == "README.md", f"{name}: README metadata missing")
        require(project.get("license") == "0BSD", f"{name}: license metadata missing")
        require(project.get("license-files") == ["LICENSE"], f"{name}: license file missing")
        require(project.get("urls") == PROJECT_URLS, f"{name}: public project URLs missing/drifted")
        readme = (manifest.parent / "README.md").read_text()
        check_description_links(readme, name)
        extras = project.get("optional-dependencies", {})
        for dependency in (
            *project.get("dependencies", ()),
            *(dependency for values in extras.values() for dependency in values),
        ):
            sibling = re.split(r"[<>=!~\[; ]", dependency, maxsplit=1)[0]
            if sibling in names:
                require(
                    dependency == f"{sibling}>={version},<{ceiling}",
                    f"{name}: sibling range must match this release: {dependency}",
                )
        license_text = (manifest.parent / "LICENSE").read_bytes()
        require(license_text == (root / "LICENSE").read_bytes(), f"{name}: license text differs")
        rows.append(
            Distribution(
                name,
                version,
                project["requires-python"],
                name.replace("-", "_"),
                readme,
                license_text,
                tuple(
                    sibling
                    for dependency in project.get("dependencies", ())
                    if (sibling := re.split(r"[<>=!~\[; ]", dependency, maxsplit=1)[0]) in names
                ),
                tuple(
                    Path(path).name
                    for path in tomllib.loads(manifest.read_text())["tool"]["hatch"]["build"][
                        "targets"
                    ]["wheel"]["packages"]
                ),
                {key: tuple(values) for key, values in extras.items()},
                {
                    **project.get("entry-points", {}),
                    **({"console_scripts": project["scripts"]} if project.get("scripts") else {}),
                },
                tuple(project.get("dependencies", ())),
            )
        )
    for row in rows:
        require(
            row.namespaces == (row.module,),
            f"{row.name}: must ship only its canonical namespace {row.module}",
        )
        require(
            row.entry_points.get("console_scripts", {})
            == ({"lmpool": "lmpool.cli:main"} if row.name == "lmpool" else {}),
            f"{row.name}: only core may install the lmpool console script",
        )
    return tuple(rows)


def check_description_links(readme: str, name: str) -> None:
    for target in re.findall(r"\]\(([^\s)]+)", readme):
        require(
            target.startswith("#") or bool(urlsplit(target).scheme),
            f"{name}: package description contains a relative link: {target}",
        )
        target_path = unquote(urlsplit(target).path)
        parts = PurePosixPath(target_path).parts
        if ".process" in parts:
            process_path = parts[parts.index(".process") + 1 :]
            require(
                len(process_path) == 1
                and process_path[0] not in {".", ".."}
                and not target_path.endswith("/"),
                f"{name}: package description links private records",
            )


def check_metadata(metadata: Message, row: Distribution) -> None:
    require(metadata["Name"] == row.name, f"{row.name}: metadata name differs")
    require(metadata["Version"] == row.version, f"{row.name}: metadata version differs")
    require(metadata["Requires-Python"] == row.python, f"{row.name}: wheel Python support differs")
    require(metadata["License-Expression"] == "0BSD", f"{row.name}: artifact license missing")
    urls = dict(value.split(", ", 1) for value in metadata.get_all("Project-URL", []))
    require(urls == PROJECT_URLS, f"{row.name}: artifact project URLs missing/drifted")
    require(
        metadata.get_all("License-File") == ["LICENSE"],
        f"{row.name}: artifact license file missing",
    )
    require(
        metadata["Description-Content-Type"] == "text/markdown", f"{row.name}: README type missing"
    )
    payload = metadata.get_payload()
    require(
        isinstance(payload, str) and payload.strip() == row.readme.strip(),
        f"{row.name}: README description differs",
    )
    actual = {Requirement(value) for value in metadata.get_all("Requires-Dist", [])}
    expected = {Requirement(value) for value in row.requirements}
    for extra, values in row.extras.items():
        expected.update(Requirement(f'{value}; extra == "{extra}"') for value in values)
    require(actual == expected, f"{row.name}: artifact dependency/extra metadata differs")
    require(
        set(metadata.get_all("Provides-Extra", [])) == set(row.extras),
        f"{row.name}: artifact extras differ",
    )


def check_member_paths(names: Iterable[str]) -> None:
    for name in names:
        path = PurePosixPath(name)
        filename = path.name.lower()
        suffix = path.suffix.lower()
        forbidden = (
            filename == ".env"
            or (filename.startswith(".env.") and filename != ".env.example")
            or filename in {"id_rsa", "id_ed25519"}
            or filename in {"agents.md", "claude.md", "ideas.md", "all-runs.json"}
            or any(
                part.lower() in {".aws", ".ssh", ".process", ".agents", ".codex", "tests"}
                for part in path.parts[:-1]
            )
            or any(part.startswith("__") for part in path.parts[:-1])
            or suffix in {".db", ".sqlite", ".sqlite3", ".pem", ".key", ".p12", ".pfx", ".log"}
            or any(
                filename.endswith(f"{database}-{sidecar}")
                for database in (".db", ".sqlite", ".sqlite3")
                for sidecar in ("wal", "shm", "journal")
            )
        )
        require(
            not forbidden,
            f"release artifact includes private content, local state or a key-like file: {name}",
        )


def check_artifacts(folder: Path, rows: tuple[Distribution, ...]) -> None:
    expected = {row.name for row in rows}
    wheels = tuple(folder.glob("*.whl"))
    sources = tuple(folder.glob("*.tar.gz"))
    require(len(wheels) == len(sources) == len(rows), "expected one wheel and sdist per package")
    seen = set()
    for row in rows:
        wheel = tuple(folder.glob(f"{row.module}-{row.version}-*.whl"))
        require(len(wheel) == 1, f"{row.name}: wheel missing or duplicated")
        with ZipFile(wheel[0]) as archive:
            check_member_paths(archive.namelist())
            info = f"{row.module}-{row.version}.dist-info/"
            require(
                {PurePosixPath(name).parts[0] for name in archive.namelist()}
                == {row.module, info.rstrip("/")},
                f"{row.name}: wheel includes an unexpected top-level namespace",
            )
            check_metadata(Parser().parsestr(archive.read(info + "METADATA").decode()), row)
            for namespace in row.namespaces:
                require(
                    namespace + "/py.typed" in archive.namelist(),
                    f"{row.name}: {namespace}/py.typed missing",
                )
            config = configparser.ConfigParser()
            if info + "entry_points.txt" in archive.namelist():
                config.read_string(archive.read(info + "entry_points.txt").decode())
            require(
                {section: dict(config[section]) for section in config.sections()}
                == row.entry_points,
                f"{row.name}: entry points differ",
            )
            require(
                archive.read(info + "licenses/LICENSE") == row.license_text,
                f"{row.name}: license text differs",
            )
        source = folder / f"{row.module}-{row.version}.tar.gz"
        with tarfile.open(source, "r:gz") as archive:
            check_member_paths(member.name for member in archive)
            prefix = f"{row.module}-{row.version}/"
            for name in (
                "PKG-INFO",
                "LICENSE",
                *(f"src/{namespace}/py.typed" for namespace in row.namespaces),
            ):
                member = archive.extractfile(prefix + name)
                require(member is not None, f"{row.name}: {name} missing from sdist")
                if member is None:
                    raise ValueError(f"{row.name}: missing {name}")
                content = member.read()
                if name == "PKG-INFO":
                    check_metadata(Parser().parsestr(content.decode()), row)
                elif name == "LICENSE":
                    require(content == row.license_text, f"{row.name}: sdist license differs")
        seen.add(row.name)
    require(seen == expected, "release package set differs")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", type=Path)
    parser.add_argument("--tag")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    rows = distributions(root, tag=args.tag)
    check_artifacts(args.artifacts, rows)
    sys.stdout.write(
        f"Release metadata, versions, README, license and typing verified: {len(rows)} packages\n"
    )


if __name__ == "__main__":
    main()
