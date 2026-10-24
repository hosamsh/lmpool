
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from lmpool.documents import (
    DEFAULT_DOCUMENT_LIMITS,
    DocumentLimits,
    TabularInputLimits,
    load_document,
)
from lmpool.errors import ConfigurationError
from lmpool_adjudication import parse_ballot_evidence

from .benchmark import build_benchmark
from .errors import CalibrationError
from .evaluation import evaluate_judgments
from .evaluation_spec import EvaluationSpec
from .importing import load_human_judgments_csv
from .parsing import parse_benchmark
from .probability import ClippingPolicy, ProbabilityEvalSpec, evaluate_probabilities
from .resolution import ReferenceStatus
from .splits import Split


def _limits(args: argparse.Namespace) -> DocumentLimits:
    return DocumentLimits(
        max_bytes=args.max_document_bytes,
        max_depth=args.max_document_depth,
        max_nodes=args.max_document_nodes,
        max_expanded_string_bytes=args.max_expanded_string_bytes,
        max_yaml_aliases=args.max_yaml_aliases,
    )


def _load(path: str, args: argparse.Namespace) -> Any:
    return load_document(path, limits=_limits(args))


def _write(document: Any, output: str | None) -> None:
    text = json.dumps(document, indent=2, sort_keys=True)
    if output is None:
        sys.stdout.write(text + "\n")
    else:
        Path(output).write_text(text + "\n", encoding="utf-8")


def _validate_benchmark(args: argparse.Namespace) -> int:
    benchmark = parse_benchmark(_load(args.benchmark, args))
    resolved = sum(1 for ref in benchmark.references if ref.status is ReferenceStatus.RESOLVED)
    _write(
        {
            "id": benchmark.id,
            "version": benchmark.version,
            "fingerprint": benchmark.fingerprint,
            "cases": len(benchmark.cases),
            "resolved_references": resolved,
            "unresolved_references": len(benchmark.references) - resolved,
        },
        args.output,
    )
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    benchmark = parse_benchmark(_load(args.benchmark, args))
    evidence = tuple(parse_ballot_evidence(document) for document in _load(args.evidence, args))
    spec = EvaluationSpec.from_mapping(
        {
            "split": args.split,
            "slices": args.slice or (),
            "manifest": None if args.manifest is None else _load(args.manifest, args),
            "resampling": None if args.resampling is None else _load(args.resampling, args),
        }
    )
    report = evaluate_judgments(benchmark, evidence, spec)
    _write(report.summary() if args.summary else report.document(), args.output)
    return 0


def _evaluate_probabilities(args: argparse.Namespace) -> int:
    benchmark = parse_benchmark(_load(args.benchmark, args))
    evidence = tuple(parse_ballot_evidence(document) for document in _load(args.evidence, args))
    spec = ProbabilityEvalSpec.from_mapping(
        {
            "split": args.split,
            "manifest": None if args.manifest is None else _load(args.manifest, args),
            "clipping": (
                ClippingPolicy().document()
                if args.clipping_epsilon is None
                else ClippingPolicy("epsilon", args.clipping_epsilon).document()
            ),
        }
    )
    report = evaluate_probabilities(benchmark, evidence, spec)
    _write(report.summary() if args.summary else report.document(), args.output)
    return 0


def _import_judgments(args: argparse.Namespace) -> int:
    benchmark = parse_benchmark(_load(args.benchmark, args))
    judgments = load_human_judgments_csv(
        args.csv,
        limits=TabularInputLimits(
            max_bytes=args.max_csv_bytes,
            max_records=args.max_csv_records,
        ),
    )
    imported = build_benchmark(
        id=benchmark.id,
        version=benchmark.version,
        cases=benchmark.cases,
        judgments=judgments,
        policy=benchmark.policy,
        splits=benchmark.splits,
        metadata=benchmark.metadata,
    )
    _write(imported.document(), args.output)
    return 0


def _parser(*, prog: str = "lmpool calibration") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=prog)
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("validate-benchmark", help="Parse and summarize a benchmark file.")
    validate.add_argument("benchmark")
    validate.add_argument("--output")
    validate.set_defaults(func=_validate_benchmark)

    evaluate = sub.add_parser("evaluate", help="Evaluate saved ballot evidence against references.")
    evaluate.add_argument("benchmark")
    evaluate.add_argument("evidence")
    evaluate.add_argument("--split", choices=[split.value for split in Split])
    evaluate.add_argument("--slice", action="append", help="Declared slice key to report.")
    evaluate.add_argument("--output")
    evaluate.add_argument(
        "--summary", action="store_true", help="Write compact metrics and exclusions."
    )
    evaluate.add_argument("--manifest", help="Explicit expected-slot manifest (JSON/YAML).")
    evaluate.add_argument("--resampling", help="Typed grouped-bootstrap policy file (JSON/YAML).")
    evaluate.set_defaults(func=_evaluate)
    probabilities = sub.add_parser(
        "evaluate-probabilities", help="Score saved pairwise probability evidence."
    )
    probabilities.add_argument("benchmark")
    probabilities.add_argument("evidence")
    probabilities.add_argument("--split", choices=[split.value for split in Split])
    probabilities.add_argument("--manifest", help="Explicit expected-slot manifest (JSON/YAML).")
    probabilities.add_argument("--output")
    probabilities.add_argument(
        "--summary", action="store_true", help="Write compact scores and exclusions."
    )
    probabilities.add_argument(
        "--clipping-epsilon", type=float, help="Explicit log-loss clipping epsilon."
    )
    probabilities.set_defaults(func=_evaluate_probabilities)
    importer = sub.add_parser("import-judgments", help="Import CSV judgments into a benchmark.")
    importer.add_argument("benchmark")
    importer.add_argument("csv")
    importer.add_argument("--output")
    importer.add_argument(
        "--max-csv-bytes", type=_positive_int, default=TabularInputLimits().max_bytes
    )
    importer.add_argument(
        "--max-csv-records", type=_positive_int, default=TabularInputLimits().max_records
    )
    importer.set_defaults(func=_import_judgments)
    for command in (validate, evaluate, probabilities, importer):
        for name, default in (
            ("max-document-bytes", DEFAULT_DOCUMENT_LIMITS.max_bytes),
            ("max-document-depth", DEFAULT_DOCUMENT_LIMITS.max_depth),
            ("max-document-nodes", DEFAULT_DOCUMENT_LIMITS.max_nodes),
            ("max-expanded-string-bytes", DEFAULT_DOCUMENT_LIMITS.max_expanded_string_bytes),
            ("max-yaml-aliases", DEFAULT_DOCUMENT_LIMITS.max_yaml_aliases),
        ):
            command.add_argument(
                f"--{name}",
                type=_positive_int,
                default=default,
                help=f"Per structured input document ceiling (default: {default}); excludes CSV.",
            )
    return parser


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("limit must be a positive integer") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("limit must be a positive integer")
    return number


def main(argv: Sequence[str] | None = None, *, prog: str = "lmpool calibration") -> int:
    parser = _parser(prog=prog)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ConfigurationError, CalibrationError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
