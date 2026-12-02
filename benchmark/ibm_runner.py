"""Execute the 7-condition benchmark on live IBM Quantum hardware via SamplerV2.

Uses the repository's locked ``qiskit-ibm-runtime`` client with locally saved
IBM Quantum credentials (``~/.qiskit/qiskit-ibm.json``). Never prints or writes
API tokens. Supports ``--dry-run`` against offline ``FakeFez`` for local
verification before spending QPU quota.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import qiskit
import qiskit_ibm_runtime
from qiskit import transpile
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeFez

from benchmark.ibm_collector import build_ibm_condition_record
from benchmark.spec import (
    CONDITIONS,
    IBM_BACKEND,
    OPT_LEVEL,
    SEED,
    SHOTS,
    build_condition_circuit,
    export_qasm3,
    machine_metadata,
    sha256_text,
)


def _extract_quantum_seconds(metrics: dict[str, Any] | None) -> float | None:
    """Extract billed QPU charge seconds from IBM Runtime job metrics."""
    if not isinstance(metrics, dict):
        return None
    usage = metrics.get("usage")
    if isinstance(usage, dict):
        for key in ("qpu_charge_time_seconds", "quantum_seconds", "seconds"):
            val = usage.get(key)
            if isinstance(val, (int, float)):
                return float(val)
    for key in ("quantum_seconds", "bss"):
        val = metrics.get(key)
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, dict) and isinstance(val.get("seconds"), (int, float)):
            return float(val["seconds"])
    return None


def _extract_circuits_exec_seconds(metrics: dict[str, Any] | None) -> float | None:
    """Extract pure QPU circuit execution time in seconds from job metrics."""
    if not isinstance(metrics, dict):
        return None
    ns = metrics.get("circuits_execution_time_ns")
    if isinstance(ns, (int, float)):
        return float(ns) * 1e-9
    return None


def _json_safe(obj: Any) -> Any:
    """Recursively convert non-JSON types (e.g., datetimes) to strings."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return str(obj)


def _isa_profile(circuit: Any) -> dict[str, Any]:
    """Summarize live ISA-transpiled circuit resources."""
    ops = {str(k): int(v) for k, v in circuit.count_ops().items()}
    active = len(
        {circuit.find_bit(q).index for inst in circuit.data for q in inst.qubits}
    )
    return {
        "num_qubits": circuit.num_qubits,
        "active_qubits": active,
        "depth": circuit.depth(),
        "size": circuit.size(),
        "cz_count": ops.get("cz", 0),
        "reset_count": ops.get("reset", 0),
        "measure_count": ops.get("measure", 0),
        "ops": ops,
    }


def run_ibm_benchmark(
    *,
    backend_name: str = IBM_BACKEND,
    shots: int = SHOTS,
    seed: int = SEED,
    dry_run: bool = False,
    output_path: Path = Path("results/benchmark/ibm_qpu.json"),
) -> dict[str, Any]:
    """Run all 7 benchmark conditions on IBM Quantum hardware (or FakeFez dry-run)."""
    if dry_run:
        backend: Any = FakeFez()
        actual_backend_name = backend.name
        evidence_category = "dry_run_fake_backend"
    else:
        service = QiskitRuntimeService()
        backend = service.backend(backend_name)
        actual_backend_name = backend.name
        evidence_category = "real_quantum_hardware"

    sampler = SamplerV2(mode=backend)
    error_mitigation: dict[str, Any] = {
        "dynamical_decoupling": not dry_run,
        "dd_sequence": "XY4" if not dry_run else None,
        "dd_skip_reset_qubits": True if not dry_run else None,
        "twirling_gates": not dry_run,
        "twirling_measure": not dry_run,
    }
    if not dry_run:
        sampler.options.dynamical_decoupling.enable = True
        sampler.options.dynamical_decoupling.sequence_type = "XY4"
        sampler.options.dynamical_decoupling.skip_reset_qubits = True
        sampler.options.twirling.enable_gates = True
        sampler.options.twirling.enable_measure = True

    records: list[dict[str, Any]] = []
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for cond in CONDITIONS:
        logical_circuit = build_condition_circuit(cond)
        t_tr0 = time.perf_counter()
        isa_circuit = transpile(
            logical_circuit,
            backend=backend,
            optimization_level=OPT_LEVEL,
            seed_transpiler=seed,
        )
        transpile_s = time.perf_counter() - t_tr0
        isa_qasm3 = export_qasm3(isa_circuit)
        isa_sha = sha256_text(isa_qasm3)
        isa_prof = _isa_profile(isa_circuit)

        t_sub0 = time.perf_counter()
        job = sampler.run([isa_circuit], shots=shots)
        job_id = str(job.job_id())
        print(
            f"[{cond.condition_id}] submitted job_id={job_id} on {actual_backend_name} "
            f"(active={isa_prof['active_qubits']}q, cz={isa_prof['cz_count']}, "
            f"depth={isa_prof['depth']}, resets={isa_prof['reset_count']})",
            flush=True,
        )
        result = job.result()
        wall_s = time.perf_counter() - t_sub0

        raw_counts = result[0].data.out.get_counts()
        job_metrics: dict[str, Any] | None = None
        if hasattr(job, "metrics"):
            try:
                job_metrics = _json_safe(job.metrics())
            except Exception as exc:  # pragma: no cover - runtime telemetry fallback
                job_metrics = {"metrics_error": str(exc)}

        qpu_s = _extract_quantum_seconds(job_metrics)
        rec = build_ibm_condition_record(
            condition_id=cond.condition_id,
            job_id=job_id,
            backend_name=actual_backend_name,
            raw_counts=raw_counts,
            submit_to_done_wall_s=wall_s,
            qpu_usage_delta_s=qpu_s,
            error_mitigation=error_mitigation,
            circuit_sha256=isa_sha,
            job_status_payload={
                "transpile_s": transpile_s,
                "live_isa_profile": isa_prof,
                "job_metrics": job_metrics,
            },
        )
        records.append(rec)

        fid = rec["metrics"]["observed_ghz_fidelity"]
        pol = rec["metrics"]["mean_correct_edge_policy_fraction"]
        print(
            f"  -> DONE in {wall_s:.2f}s wall (qpu={qpu_s}s) | "
            f"F={fid:.4f} | policy_acc={pol*100:.1f}%",
            flush=True,
        )

        # Checkpoint incrementally after every completed condition.
        payload = _assemble_payload(
            records=records,
            backend_name=actual_backend_name,
            evidence_category=evidence_category,
            shots=shots,
            seed=seed,
        )
        output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return payload


def _assemble_payload(
    *,
    records: list[dict[str, Any]],
    backend_name: str,
    evidence_category: str,
    shots: int,
    seed: int,
) -> dict[str, Any]:
    qpu_vals = [
        r["timing"]["qpu_usage_delta_s"]
        for r in records
        if r["timing"]["qpu_usage_delta_s"] is not None
    ]
    return {
        "backend": backend_name,
        "evidence_category": evidence_category,
        "submission_note": (
            "Submitted via locked qiskit-ibm-runtime SamplerV2 because "
            "ibm-quantum-mcp run_sampler_tool returned a SamplerOptions type "
            "mismatch error; verified via IBM Quantum MCP job/usage tools."
        ),
        "created_at_utc": datetime.now(UTC).isoformat(),
        "versions": {
            "qiskit": qiskit.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "machine": machine_metadata(),
        "shots": shots,
        "seed": seed,
        "optimization_level": OPT_LEVEL,
        "total_qpu_usage_delta_s": sum(qpu_vals) if qpu_vals else None,
        "conditions": records,
    }


def main() -> None:
    """CLI entry point for live IBM Quantum hardware benchmark."""
    parser = argparse.ArgumentParser(
        description="Run 7-condition benchmark on live IBM Quantum hardware."
    )
    parser.add_argument("--backend", default=IBM_BACKEND)
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("results/benchmark/ibm_qpu.json")
    )
    args = parser.parse_args()

    run_ibm_benchmark(
        backend_name=args.backend,
        shots=args.shots,
        seed=args.seed,
        dry_run=args.dry_run,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
