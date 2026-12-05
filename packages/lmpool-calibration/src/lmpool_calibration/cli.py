
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from lmpool.documents import (
    DEFAULT_DOCUMENT_LIMITS,
    DocumentLimits,
    TabularInputLimits,
    load_document,
)
from lmpool.errors import ConfigurationError
from lmpool_adjudication import BallotEvidence, parse_ballot_evidence

from .benchmark import Benchmark, build_benchmark
from .errors import CalibrationError
from .evaluation import evaluate_judgments
from .evaluation_spec import EvaluationSpec
from .gate import EvaluationGatePolicy, evaluate_gate, gate_exit_code
from .importing import load_human_judgments_csv
from .manifest import EvidenceManifest, manifest_from_slots, parse_evidence_manifest
from .parsing import parse_benchmark
from .probability import ClippingPolicy, ProbabilityEvalSpec, evaluate_probabilities
from .regression import RegressionPolicy, evaluate_regression, regression_comparison
from .resolution import ReferenceStatus
from .splits import Split
from .uncertainty import parse_resampling_spec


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


def _confined_bundle_path(bundle_root: Path, relative_path: str, field_name: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ConfigurationError(f"bundle.{field_name} must be a non-empty relative path string")
    raw = Path(relative_path)
    if raw.is_absolute() or ".." in raw.parts:
        raise ConfigurationError(
            f"bundle.{field_name} must stay inside bundle directory: {relative_path!r}"
        )
    root_resolved = bundle_root.resolve(strict=True)
    candidate = (root_resolved / raw).resolve(strict=True)
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise ConfigurationError(
            f"bundle.{field_name} escapes bundle directory: {relative_path!r}"
        ) from exc
    if not candidate.is_file():
        raise ConfigurationError(f"bundle.{field_name} is not a file: {relative_path!r}")
    return candidate


def _load_manifest_or_slots(
    document: Any,
    benchmark: Benchmark,
) -> EvidenceManifest:
    if (
        isinstance(document, Mapping)
        and "benchmark_fingerprint" in document
        and "slots" in document
    ):
        return parse_evidence_manifest(document)
    if isinstance(document, Sequence) and not isinstance(document, (str, bytes)):
        return manifest_from_slots(benchmark, tuple(document))
    if isinstance(document, Mapping) and isinstance(document.get("expected_slots"), Sequence):
        return manifest_from_slots(benchmark, tuple(document["expected_slots"]))
    raise CalibrationError("manifest must be an EvidenceManifest document or expected_slots list")


def _extract_job_outputs(
    bundle_root: Path,
    job_path: Path,
    *,
    gate_node: str | None = None,
    judge_node: str | None = None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None, list[dict[str, Any]] | None]:
    """Execute job.yaml via lmpool-runs inside bundle_root and extract report or ballots/slots."""
    try:
        from lmpool_runs import RunRepository, RunService, load_job_spec
        from lmpool_runs.compilers import default_compiler_registry
    except ImportError as exc:
        raise ConfigurationError(
            "lmpool-runs must be installed to execute job bundles with --run-job"
        ) from exc

    state_db = bundle_root / ".lmpool" / "ci-gate.db"
    state_db.parent.mkdir(parents=True, exist_ok=True)
    spec = load_job_spec(job_path)
    registry = default_compiler_registry()

    async def _run() -> tuple[
        dict[str, Any] | None, list[dict[str, Any]] | None, list[dict[str, Any]] | None
    ]:
        repo = RunRepository(state_db)
        service = RunService(repo, compilers=registry)
        accepted = await service.submit(spec)
        while True:
            progressed = await service.work_once()
            view = await service.status(accepted.run_id)
            if view.status.value in {"succeeded", "failed", "partially_failed", "cancelled"}:
                break
            if not progressed:
                await asyncio.sleep(0.01)

        view = await service.status(accepted.run_id)
        if view.status.value != "succeeded":
            raise CalibrationError(
                f"CI gate job {job_path.name} did not succeed (status={view.status.value})"
            )

        report_doc: dict[str, Any] | None = None
        ballots_doc: list[dict[str, Any]] | None = None
        slots_doc: list[dict[str, Any]] | None = None

        if spec.kind == "graph":
            children = await service.graph_node_runs(accepted.run_id)
            by_node = {child.node_id: child for child in children}
            node_order = list(by_node.keys())

            target_eval_nodes = (
                [gate_node] if gate_node and gate_node in by_node else node_order
            )
            for nid in reversed(target_eval_nodes):
                child = by_node[nid]
                child_view = await service.status(child.child_run_id)
                if child_view.kind == "judge_calibration_evaluation":
                    raw = await service.result(child.child_run_id)
                    compiler = registry.compiler(child_view.kind)
                    projected: Any = compiler.project_result(raw)
                    if isinstance(projected, Mapping):
                        report_doc = {str(k): v for k, v in projected.items()}
                        break

            target_judge_nodes = (
                [judge_node] if judge_node and judge_node in by_node else node_order
            )
            for nid in reversed(target_judge_nodes):
                child = by_node[nid]
                child_view = await service.status(child.child_run_id)
                if child_view.kind in {"tournament", "adjudication"}:
                    raw = await service.result(child.child_run_id)
                    compiler = registry.compiler(child_view.kind)
                    projected = compiler.project_result(raw)
                    if isinstance(projected, Mapping):
                        proj_map: dict[str, Any] = {str(k): v for k, v in projected.items()}
                        raw_ballots = proj_map.get("ballots")
                        if isinstance(raw_ballots, list):
                            ballots_doc = [
                                {str(k): v for k, v in item.items()}
                                for item in raw_ballots
                                if isinstance(item, Mapping)
                            ]
                            raw_slots = proj_map.get("expected_slots")
                            if isinstance(raw_slots, list):
                                slots_doc = [
                                    {str(k): v for k, v in item.items()}
                                    for item in raw_slots
                                    if isinstance(item, Mapping)
                                ]
                            break
        else:
            raw = await service.result(accepted.run_id)
            compiler = registry.compiler(spec.kind)
            projected = compiler.project_result(raw)
            if isinstance(projected, Mapping):
                proj_map = {str(k): v for k, v in projected.items()}
                if spec.kind == "judge_calibration_evaluation":
                    report_doc = proj_map
                else:
                    raw_ballots = proj_map.get("ballots")
                    if isinstance(raw_ballots, list):
                        ballots_doc = [
                            {str(k): v for k, v in item.items()}
                            for item in raw_ballots
                            if isinstance(item, Mapping)
                        ]
                        raw_slots = proj_map.get("expected_slots")
                        if isinstance(raw_slots, list):
                            slots_doc = [
                                {str(k): v for k, v in item.items()}
                                for item in raw_slots
                                if isinstance(item, Mapping)
                            ]

        return report_doc, ballots_doc, slots_doc

    return asyncio.run(_run())


def _gate(args: argparse.Namespace) -> int:
    bundle_doc: Mapping[str, Any] | None = None
    bundle_root: Path | None = None

    if args.bundle:
        bundle_path = Path(args.bundle).resolve(strict=True)
        if not bundle_path.is_file():
            raise ConfigurationError(f"bundle manifest is not a file: {args.bundle}")
        loaded_bundle = _load(str(bundle_path), args)
        if not isinstance(loaded_bundle, Mapping):
            raise ConfigurationError("CI gate bundle manifest must be a JSON/YAML mapping")
        bundle_doc = loaded_bundle
        bundle_root = bundle_path.parent
    elif not args.benchmark:
        raise ConfigurationError("provide either --bundle <ci-gate.json> or <benchmark> <evidence>")

    def _resolve_field(cli_val: str | None, bundle_key: str) -> Path | None:
        if cli_val:
            return Path(cli_val)
        if bundle_doc is not None and bundle_root is not None:
            raw = bundle_doc.get(bundle_key)
            if isinstance(raw, str) and raw.strip():
                return _confined_bundle_path(bundle_root, raw, bundle_key)
        return None

    benchmark_path = _resolve_field(args.benchmark, "benchmark")
    if benchmark_path is None:
        raise ConfigurationError("CI gate requires a benchmark file")
    benchmark = parse_benchmark(_load(str(benchmark_path), args))

    split_value = args.split or (
        str(bundle_doc["split"]) if bundle_doc and bundle_doc.get("split") else None
    )
    bundle_slices = (
        bundle_doc.get("slices")
        if bundle_doc and isinstance(bundle_doc.get("slices"), list)
        else ()
    )
    slices_value = tuple(args.slice or bundle_slices)

    resampling_path = _resolve_field(args.resampling, "resampling")
    resampling_raw: Mapping[str, Any] | None = None
    if resampling_path is not None:
        loaded_resampling = _load(str(resampling_path), args)
        if not isinstance(loaded_resampling, Mapping):
            raise ConfigurationError("resampling file must be a mapping")
        resampling_raw = loaded_resampling
    elif bundle_doc is not None and isinstance(bundle_doc.get("resampling"), Mapping):
        resampling_raw = bundle_doc["resampling"]

    policy_path = _resolve_field(args.policy, "policy")
    policy_raw: Mapping[str, Any] | None = None
    if policy_path is not None:
        loaded_policy = _load(str(policy_path), args)
        if not isinstance(loaded_policy, Mapping):
            raise ConfigurationError("policy file must be a mapping")
        policy_raw = loaded_policy
    elif bundle_doc is not None and isinstance(bundle_doc.get("policy"), Mapping):
        policy_raw = bundle_doc["policy"]

    baseline_path = _resolve_field(args.baseline, "baseline_evidence")
    evidence_path = _resolve_field(args.evidence, "candidate_evidence") or _resolve_field(
        None, "evidence"
    )
    manifest_path = _resolve_field(args.manifest, "manifest") or _resolve_field(
        None, "candidate_manifest"
    )
    baseline_manifest_path = _resolve_field(args.baseline_manifest, "baseline_manifest")
    job_path = _resolve_field(None, "job")

    report_from_job: dict[str, Any] | None = None
    ballots_from_job: list[dict[str, Any]] | None = None
    slots_from_job: list[dict[str, Any]] | None = None

    should_run_job = bool(args.run_job) or (
        job_path is not None and evidence_path is None and baseline_path is None
    )
    if should_run_job:
        if job_path is None or bundle_root is None:
            raise ConfigurationError("--run-job requires a bundle manifest declaring a 'job' file")
        report_from_job, ballots_from_job, slots_from_job = _extract_job_outputs(
            bundle_root,
            job_path,
            gate_node=(
                str(bundle_doc["gate_node"])
                if bundle_doc and bundle_doc.get("gate_node")
                else None
            ),
            judge_node=(
                str(bundle_doc["judge_node"])
                if bundle_doc and bundle_doc.get("judge_node")
                else None
            ),
        )

    explicit_kind = str(bundle_doc.get("kind") or "").strip().lower() if bundle_doc else ""
    is_regression = explicit_kind == "regression" or baseline_path is not None

    if is_regression:
        if baseline_path is None:
            raise ConfigurationError("regression gate requires baseline_evidence (--baseline)")
        baseline_docs = _load(str(baseline_path), args)
        if not isinstance(baseline_docs, Sequence) or isinstance(baseline_docs, (str, bytes)):
            raise ConfigurationError("baseline evidence must be a list of ballot documents")
        baseline_evidence: tuple[BallotEvidence, ...] = tuple(
            parse_ballot_evidence(doc) for doc in baseline_docs
        )

        if ballots_from_job is not None:
            candidate_evidence = tuple(parse_ballot_evidence(doc) for doc in ballots_from_job)
        elif evidence_path is not None:
            cand_docs = _load(str(evidence_path), args)
            if not isinstance(cand_docs, Sequence) or isinstance(cand_docs, (str, bytes)):
                raise ConfigurationError("candidate evidence must be a list of ballot documents")
            candidate_evidence = tuple(parse_ballot_evidence(doc) for doc in cand_docs)
        else:
            raise ConfigurationError("regression gate requires candidate evidence or --run-job")

        baseline_manifest = (
            _load_manifest_or_slots(_load(str(baseline_manifest_path), args), benchmark)
            if baseline_manifest_path is not None
            else None
        )
        candidate_manifest: EvidenceManifest | None
        if slots_from_job is not None:
            candidate_manifest = manifest_from_slots(benchmark, tuple(slots_from_job))
        elif manifest_path is not None:
            candidate_manifest = _load_manifest_or_slots(_load(str(manifest_path), args), benchmark)
        else:
            candidate_manifest = None

        eval_spec = EvaluationSpec.from_mapping(
            {"split": split_value, "slices": list(slices_value)}
        )
        resampling_spec = (
            parse_resampling_spec(resampling_raw) if resampling_raw is not None else None
        )
        comparison = regression_comparison(
            benchmark,
            baseline_evidence,
            candidate_evidence,
            slices=slices_value,
            spec=eval_spec,
            baseline_manifest=baseline_manifest,
            candidate_manifest=candidate_manifest,
            resampling=resampling_spec,
        )
        reg_policy = (
            RegressionPolicy.from_mapping(policy_raw)
            if policy_raw is not None
            else RegressionPolicy()
        )
        test_access_count = (
            args.test_access_count
            if args.test_access_count is not None
            else int(bundle_doc.get("test_access_count", 1))
            if bundle_doc is not None
            else 1
        )
        decision = evaluate_regression(reg_policy, comparison, test_access_count=test_access_count)
        code = gate_exit_code(decision.outcome)
        _write(
            {
                "kind": "regression",
                "outcome": decision.outcome.value,
                "passed": code == 0,
                "exit_code": code,
                "decision": decision.document(),
                "comparison": comparison.document(),
            },
            args.output,
        )
        return code

    # Evaluation gate mode (EvaluationGatePolicy)
    gate_policy = (
        EvaluationGatePolicy.from_mapping(policy_raw)
        if policy_raw is not None
        else EvaluationGatePolicy()
    )
    if report_from_job is not None:
        report_document: dict[str, Any] = report_from_job
        gate_decision = evaluate_gate(report_document, gate_policy)
    else:
        if ballots_from_job is not None:
            cand_evidence = tuple(parse_ballot_evidence(doc) for doc in ballots_from_job)
        elif evidence_path is not None:
            ev_docs = _load(str(evidence_path), args)
            if not isinstance(ev_docs, Sequence) or isinstance(ev_docs, (str, bytes)):
                raise ConfigurationError("evidence must be a list of ballot documents")
            cand_evidence = tuple(parse_ballot_evidence(doc) for doc in ev_docs)
        else:
            raise ConfigurationError("evaluation gate requires an evidence file or --run-job")

        manifest_doc: dict[str, Any] | None = None
        if slots_from_job is not None:
            manifest_doc = manifest_from_slots(benchmark, tuple(slots_from_job)).document()
        elif manifest_path is not None:
            loaded_manifest = _load(str(manifest_path), args)
            manifest_doc = _load_manifest_or_slots(loaded_manifest, benchmark).document()

        eval_spec = EvaluationSpec.from_mapping(
            {
                "split": split_value,
                "slices": list(slices_value),
                "manifest": manifest_doc,
                "resampling": dict(resampling_raw) if resampling_raw is not None else None,
            }
        )
        report = evaluate_judgments(benchmark, cand_evidence, eval_spec)
        report_document = report.document()
        gate_decision = evaluate_gate(report, gate_policy)

    code = gate_exit_code(gate_decision.outcome)
    _write(
        {
            "kind": "evaluation",
            "outcome": gate_decision.outcome.value,
            "passed": gate_decision.passed,
            "exit_code": code,
            "decision": gate_decision.document(),
            "report": report_document,
        },
        args.output,
    )
    return code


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

    gate = sub.add_parser(
        "gate",
        help=(
            "Evaluate a calibration or regression CI gate with distinct exit codes "
            "(0=PASS, 1=FAIL, 2=INSUFFICIENT_EVIDENCE, 3=ERROR)."
        ),
    )
    gate.add_argument(
        "benchmark",
        nargs="?",
        help="Benchmark JSON/YAML file (omit when using --bundle).",
    )
    gate.add_argument("evidence", nargs="?", help="Candidate ballot evidence JSON/YAML file.")
    gate.add_argument("--bundle", help="Self-contained CI gate manifest JSON/YAML file.")
    gate.add_argument(
        "--baseline",
        help="Baseline ballot evidence JSON/YAML for regression gating.",
    )
    gate.add_argument("--policy", help="EvaluationGatePolicy or RegressionPolicy JSON/YAML file.")
    gate.add_argument("--manifest", help="Explicit expected-slot manifest for candidate evidence.")
    gate.add_argument(
        "--baseline-manifest",
        help="Explicit expected-slot manifest for baseline evidence.",
    )
    gate.add_argument("--split", choices=[split.value for split in Split])
    gate.add_argument("--slice", action="append", help="Declared slice key to check.")
    gate.add_argument("--resampling", help="Typed grouped-bootstrap policy file (JSON/YAML).")
    gate.add_argument(
        "--test-access-count",
        type=_positive_int,
        help="Frozen test-split access counter.",
    )
    gate.add_argument(
        "--run-job",
        action="store_true",
        help="Execute the bundle's job.yaml via lmpool-runs before gating its fresh outputs.",
    )
    gate.add_argument("--output", help="Write gate decision JSON document to file.")
    gate.set_defaults(func=_gate)

    for command in (validate, evaluate, probabilities, importer, gate):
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
    except (ConfigurationError, CalibrationError, OSError) as exc:
        error_code = 3 if getattr(args, "command", None) == "gate" else 2
        parser.exit(error_code, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
