"""Decode and validate IBM Quantum MCP SamplerV2 hardware job results."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmark.spec import (
    CONDITIONS_BY_ID,
    IBM_BACKEND,
    SHOTS,
    exact_reference,
    machine_metadata,
)
from qpu_rl.large_circuit import summarize_large_counts


def normalize_sampler_counts(raw_counts: dict[str, int]) -> dict[str, int]:
    """Validate and normalize bitstring counts from IBM MCP ``get_job_results_tool``."""
    normalized: dict[str, int] = {}
    for bits, count in raw_counts.items():
        clean = str(bits).replace(" ", "")
        if not clean or any(ch not in ("0", "1") for ch in clean):
            raise ValueError(f"Invalid bitstring in counts: {bits!r}")
        normalized[clean] = normalized.get(clean, 0) + int(count)
    return normalized


def build_ibm_condition_record(
    *,
    condition_id: str,
    job_id: str,
    backend_name: str,
    raw_counts: dict[str, int],
    submit_to_done_wall_s: float,
    qpu_usage_delta_s: float | None,
    error_mitigation: dict[str, Any],
    circuit_sha256: str,
    job_status_payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Analyze one completed IBM Quantum hardware job against the shared spec."""
    condition = CONDITIONS_BY_ID[condition_id]
    exp = condition.to_experiment()
    counts = normalize_sampler_counts(raw_counts)
    total_shots = sum(counts.values())
    summary = summarize_large_counts(counts, exp)
    ref = exact_reference(condition)
    summary["abs_error_vs_exact_fidelity"] = abs(
        summary["observed_ghz_fidelity"] - ref["global_fidelity"]
    )
    return {
        "condition": condition.to_dict(),
        "job_id": job_id,
        "backend_name": backend_name,
        "shots": total_shots,
        "exact_reference": ref,
        "circuit_sha256": circuit_sha256,
        "error_mitigation": error_mitigation,
        "metrics": summary,
        "timing": {
            "submit_to_done_wall_s": submit_to_done_wall_s,
            "qpu_usage_delta_s": qpu_usage_delta_s,
            "wall_us_per_shot": (submit_to_done_wall_s / total_shots) * 1e6,
            "qpu_us_per_shot": (qpu_usage_delta_s / total_shots) * 1e6
            if qpu_usage_delta_s is not None and total_shots > 0
            else None,
            "qpu_learners_per_second": total_shots / qpu_usage_delta_s
            if qpu_usage_delta_s is not None and qpu_usage_delta_s > 0
            else None,
        },
        "raw_counts": counts,
        "job_status_payload": job_status_payload,
    }


def save_ibm_results(
    *,
    records: list[dict[str, Any]],
    backend_name: str = IBM_BACKEND,
    usage_before: dict[str, Any] | None = None,
    usage_after: dict[str, Any] | None = None,
    output_path: Path = Path("results/benchmark/ibm_qpu.json"),
) -> dict[str, Any]:
    """Persist structured IBM Quantum hardware results with usage provenance."""
    total_qpu_delta_s: float | None = None
    if (
        usage_before is not None
        and usage_after is not None
        and "usage_consumed_seconds" in usage_before
        and "usage_consumed_seconds" in usage_after
    ):
        total_qpu_delta_s = float(usage_after["usage_consumed_seconds"]) - float(
            usage_before["usage_consumed_seconds"]
        )
    payload = {
        "backend": backend_name,
        "evidence_category": "real_quantum_hardware",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "shots": SHOTS,
        "machine": machine_metadata(),
        "usage_before": usage_before,
        "usage_after": usage_after,
        "total_qpu_usage_delta_s": total_qpu_delta_s,
        "conditions": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload
