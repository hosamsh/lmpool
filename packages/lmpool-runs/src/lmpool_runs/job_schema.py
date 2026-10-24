
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from lmpool.splitting import TextBoundary

from .declarative import JobKind


def pool_selector_schema() -> dict[str, Any]:
    return {
        "oneOf": [
            {"type": "string", "minLength": 1},
            {
                "type": "object",
                "required": ["profile"],
                "properties": {"profile": {"type": "string", "minLength": 1}},
                "additionalProperties": False,
            },
        ]
    }


def job_json_schema() -> Mapping[str, Any]:
    split = {
        "type": "object",
        "properties": {
            "kind": {"type": "string", "minLength": 1},
            "boundaries": {
                "type": "array",
                "items": {"enum": [item.value for item in TextBoundary]},
            },
            "oversized": {"const": "error"},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "lmpool job",
        "type": "object",
        "required": ["name", "kind"],
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "kind": {"type": "string", "minLength": 1},
            "pool": pool_selector_schema(),
            "state": {
                "type": "object",
                "properties": {
                    "backend": {"const": "sqlite"},
                    "path": {"type": "string", "minLength": 1},
                },
            },
            "resume": {
                "type": "object",
                "properties": {
                    "enabled": {"type": "boolean"},
                    "default": {"const": "failed_and_unfinished"},
                },
            },
            "failure": {
                "type": "object",
                "properties": {
                    "max_attempts_per_unit": {"type": "integer", "minimum": 1},
                    "continue_independent_work": {"type": "boolean"},
                },
            },
            "execution": {
                "type": "object",
                "properties": {
                    "stop_after_accepted": {"type": "integer", "minimum": 1},
                    "max_parallel_parts": {"type": "integer", "minimum": 1},
                },
                "additionalProperties": True,
            },
            "job": {
                "type": "object",
                "properties": {
                    "parts": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "path": {"type": "string"},
                                "folder": {"type": "string"},
                                "zip": {"type": "string"},
                                "content": {"type": "string"},
                                "split": split,
                            },
                        },
                    }
                },
            },
            "jobs": {"type": "object", "minProperties": 1},
        },
        "allOf": [
            {
                "if": {"properties": {"kind": {"const": JobKind.GRAPH.value}}},
                "then": {"required": ["jobs"]},
                "else": {"required": ["pool", "job"]},
            }
        ],
        "additionalProperties": True,
    }


__all__ = ["job_json_schema", "pool_selector_schema"]
