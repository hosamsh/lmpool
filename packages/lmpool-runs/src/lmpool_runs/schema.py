from __future__ import annotations

from collections.abc import Mapping

RUN_SCHEMA_VERSION = 8


_RUN_SCHEMA_COLUMNS: Mapping[str, frozenset[str]] = {
    "worker_policy": frozenset({"singleton", "policy_json"}),
    "runs": frozenset(
        {
            "run_id",
            "name",
            "kind",
            "pool_kind",
            "status",
            "spec_json",
            "spec_path",
            "resolved_json",
            "active_pool_path",
            "fingerprint",
            "generation",
            "cost",
            "created_at",
            "updated_at",
            "estimated_cost_cold",
            "estimated_cost_warm",
            "estimated_cost_expected",
            "forecast_sample_count",
            "forecast_confidence",
            "next_poll_at",
        }
    ),
    "parts": frozenset(
        {
            "run_id",
            "part_id",
            "status",
            "generation",
            "input_text",
            "output_text",
            "failure_code",
            "cost",
            "output_revision",
            "logical_weight",
            "logical_item_ids_json",
        }
    ),
    "attempts": frozenset(
        {
            "attempt_id",
            "run_id",
            "part_id",
            "unit_id",
            "generation",
            "revision",
            "status",
            "model_name",
            "provider",
            "cost",
            "failure_code",
            "failure_message",
            "retryable",
            "failure_stage",
            "failure_status_code",
            "failure_provider_code",
            "failure_retry_after_seconds",
            "reconciled",
            "started_at",
            "finished_at",
            "input_tokens",
            "cached_input_tokens",
            "cache_write_input_tokens",
            "output_tokens",
            "requested_output_tokens",
            "finish_reason",
            "reasoning_tokens",
            "external_attempt_key",
            "output_text",
        }
    ),
    "work_units": frozenset(
        {
            "run_id",
            "unit_id",
            "part_id",
            "kind",
            "status",
            "generation",
            "input_text",
            "output_text",
            "failure_code",
            "model_name",
            "provider",
            "cost",
            "input_tokens",
            "cached_input_tokens",
            "cache_write_input_tokens",
            "output_tokens",
            "estimated_cost_cold",
            "estimated_cost_warm",
            "plan_generation",
        }
    ),
    "work_dependencies": frozenset({"run_id", "unit_id", "needs_unit_id"}),
    "part_dependencies": frozenset({"run_id", "part_id", "needs_part_id"}),
    "ballots": frozenset(
        {
            "run_id",
            "ballot_id",
            "part_id",
            "generation",
            "judge_id",
            "match_id",
            "candidate_a",
            "candidate_b",
            "presentation_order",
            "origin_model",
            "status",
            "label",
            "score",
            "recusal_reason",
            "payload_json",
            "created_at",
        }
    ),
    "worker_leases": frozenset({"run_id", "worker_id", "acquired_at", "heartbeat_at"}),
    "config_revisions": frozenset(
        {
            "run_id",
            "revision",
            "semantic_fingerprint",
            "pool_fingerprint",
            "pool_json",
            "created_at",
        }
    ),
    "provider_batch_jobs": frozenset(
        {
            "run_id",
            "part_id",
            "generation",
            "snapshot_json",
            "updated_at",
            "transient_poll_failures",
        }
    ),
    "run_failures": frozenset(
        {
            "failure_id",
            "run_id",
            "part_id",
            "code",
            "stage",
            "retryable",
            "message",
            "created_at",
            "status_code",
            "provider_code",
            "retry_after_seconds",
        }
    ),
    "forecast_observations": frozenset(
        {
            "observation_id",
            "deployment",
            "prefix_fingerprint",
            "cost",
            "input_tokens",
            "cached_input_tokens",
            "cache_write_input_tokens",
            "output_tokens",
            "created_at",
            "external_attempt_key",
        }
    ),
    "run_events": frozenset(
        {
            "sequence",
            "run_id",
            "generation",
            "occurred_at",
            "kind",
            "entity_type",
            "entity_id",
            "payload_json",
        }
    ),
}
