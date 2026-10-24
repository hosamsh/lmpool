
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from check_installation import check_installations
from validate_artifacts import check_artifacts, distributions


def verify(root: Path, artifacts: Path, *, tag: str | None) -> None:
    rows = distributions(root, tag=tag)
    subprocess.run(
        ["uv", "build", "--all-packages", "--out-dir", str(artifacts)], cwd=root, check=True
    )
    check_artifacts(artifacts, rows)
    print(f"Release artifacts verified: {len(rows)} distributions", flush=True)
    subprocess.run(
        [
            "uv",
            "tool",
            "run",
            "--from",
            "twine>=6.1",
            "twine",
            "check",
            "--strict",
            *(str(path) for path in sorted(artifacts.glob("*.whl"))),
            *(str(path) for path in sorted(artifacts.glob("*.tar.gz"))),
        ],
        cwd=root,
        check=True,
    )
    check_installations(artifacts, rows)
    print("Release verification passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", help="intended Git tag, such as v0.1.0")
    parser.add_argument(
        "--artifacts",
        type=Path,
        help="retain verified artifacts in a new or empty directory (default: temporary)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.artifacts is not None:
        artifacts = args.artifacts.resolve()
        if artifacts.exists() and (not artifacts.is_dir() or any(artifacts.iterdir())):
            parser.error("--artifacts must name a new or empty directory")
        artifacts.mkdir(parents=True, exist_ok=True)
        verify(root, artifacts, tag=args.tag)
    else:
        with TemporaryDirectory(prefix="lmpool-release-") as directory:
            verify(root, Path(directory), tag=args.tag)


if __name__ == "__main__":
    main()
