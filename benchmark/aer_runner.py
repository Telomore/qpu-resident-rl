"""Qiskit Aer CPU benchmark (ideal + noisy FakeFez) and circuit exporter."""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import qiskit
import qiskit_aer
import qiskit_ibm_runtime
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.fake_provider import FakeFez

from benchmark.spec import (
    CONDITIONS,
    OPT_LEVEL,
    SEED,
    SHOTS,
    BenchmarkCondition,
    build_condition_circuit,
    exact_reference,
    export_qasm3,
    export_qpy_b64,
    machine_metadata,
    sha256_text,
)
from qpu_rl.large_circuit import summarize_large_counts


def _circuit_profile(
    circuit: QuantumCircuit, backend: Any | None = None
) -> dict[str, Any]:
    """Compute structural resource metrics for a circuit."""
    ops = {str(k): int(v) for k, v in circuit.count_ops().items()}
    active_qubits = len(
        {circuit.find_bit(q).index for inst in circuit.data for q in inst.qubits}
    )
    duration_us: float | None = None
    if backend is not None and getattr(backend, "target", None) is not None:
        total_s = 0.0
        target = backend.target
        for inst in circuit.data:
            name = inst.operation.name
            qargs = tuple(circuit.find_bit(q).index for q in inst.qubits)
            props = target.get(name, {}).get(qargs) if name in target else None
            if props is not None and props.duration is not None:
                total_s += float(props.duration)
        if total_s > 0.0:
            duration_us = total_s * 1e6
    return {
        "num_qubits": circuit.num_qubits,
        "active_qubits": active_qubits,
        "depth": circuit.depth(),
        "size": circuit.size(),
        "cz_count": ops.get("cz", 0),
        "reset_count": ops.get("reset", 0),
        "measure_count": ops.get("measure", 0),
        "ops": ops,
        "serial_instruction_duration_sum_us": duration_us,
    }


def _time_aer_runs(
    simulator: AerSimulator,
    circuit: QuantumCircuit,
    *,
    shots: int,
    seed: int,
    warm_repeats: int,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Run one primary seeded execution plus warm timing repeats."""
    t0 = time.perf_counter()
    counts = (
        simulator.run(circuit, shots=shots, seed_simulator=seed).result().get_counts()
    )
    first_exec_s = time.perf_counter() - t0

    warm_times_s: list[float] = []
    for rep in range(warm_repeats):
        tw0 = time.perf_counter()
        simulator.run(
            circuit, shots=shots, seed_simulator=seed + rep + 1
        ).result().get_counts()
        warm_times_s.append(time.perf_counter() - tw0)

    warm_median_s = statistics.median(warm_times_s)
    return counts, {
        "first_exec_s": first_exec_s,
        "warm_repeats": warm_repeats,
        "warm_exec_median_s": warm_median_s,
        "warm_exec_mean_s": statistics.mean(warm_times_s),
        "warm_exec_min_s": min(warm_times_s),
        "warm_exec_max_s": max(warm_times_s),
        "warm_us_per_shot": (warm_median_s / shots) * 1e6,
        "warm_learners_per_second": shots / warm_median_s
        if warm_median_s > 0
        else float("inf"),
    }


def run_aer_condition(
    condition: BenchmarkCondition,
    *,
    ideal_sim: AerSimulator,
    noisy_sim: AerSimulator,
    fake_backend: FakeFez,
    shots: int = SHOTS,
    seed: int = SEED,
    ideal_warm_repeats: int = 5,
    noisy_warm_repeats: int = 3,
    circuit_export_dir: Path | None = None,
) -> dict[str, Any]:
    """Run ideal and noisy FakeFez Aer benchmarks for one condition."""
    exp = condition.to_experiment()
    ref = exact_reference(condition)

    tb0 = time.perf_counter()
    logical_circuit = build_condition_circuit(condition)
    build_s = time.perf_counter() - tb0

    tt0 = time.perf_counter()
    transpiled = transpile(
        logical_circuit,
        backend=fake_backend,
        optimization_level=OPT_LEVEL,
        seed_transpiler=seed,
    )
    transpile_s = time.perf_counter() - tt0

    logical_qasm3 = export_qasm3(logical_circuit)
    transpiled_qasm3 = export_qasm3(transpiled)
    logical_qpy_b64 = export_qpy_b64(logical_circuit)
    transpiled_qpy_b64 = export_qpy_b64(transpiled)

    if circuit_export_dir is not None:
        circuit_export_dir.mkdir(parents=True, exist_ok=True)
        cid = condition.condition_id
        (circuit_export_dir / f"{cid}_logical.qasm3").write_text(
            logical_qasm3, encoding="utf-8"
        )
        (circuit_export_dir / f"{cid}_fake_fez.qasm3").write_text(
            transpiled_qasm3, encoding="utf-8"
        )
        (circuit_export_dir / f"{cid}_logical.qpy.b64").write_text(
            logical_qpy_b64, encoding="utf-8"
        )
        (circuit_export_dir / f"{cid}_fake_fez.qpy.b64").write_text(
            transpiled_qpy_b64, encoding="utf-8"
        )

    ideal_counts, ideal_timing = _time_aer_runs(
        ideal_sim,
        logical_circuit,
        shots=shots,
        seed=seed,
        warm_repeats=ideal_warm_repeats,
    )
    ideal_summary = summarize_large_counts(ideal_counts, exp)
    ideal_summary["abs_error_vs_exact_fidelity"] = abs(
        ideal_summary["observed_ghz_fidelity"] - ref["global_fidelity"]
    )

    noisy_counts, noisy_timing = _time_aer_runs(
        noisy_sim,
        transpiled,
        shots=shots,
        seed=seed,
        warm_repeats=noisy_warm_repeats,
    )
    noisy_summary = summarize_large_counts(noisy_counts, exp)
    noisy_summary["abs_error_vs_exact_fidelity"] = abs(
        noisy_summary["observed_ghz_fidelity"] - ref["global_fidelity"]
    )

    return {
        "condition": condition.to_dict(),
        "shots": shots,
        "seed": seed,
        "optimization_level": OPT_LEVEL,
        "exact_reference": ref,
        "circuit_build_s": build_s,
        "transpile_s": transpile_s,
        "logical_profile": _circuit_profile(logical_circuit),
        "transpiled_fake_fez_profile": _circuit_profile(transpiled, fake_backend),
        "hashes": {
            "logical_qasm3_sha256": sha256_text(logical_qasm3),
            "transpiled_fake_fez_qasm3_sha256": sha256_text(transpiled_qasm3),
        },
        "aer_ideal": {
            "metrics": ideal_summary,
            "timing": ideal_timing,
        },
        "aer_noisy_fake_fez": {
            "metrics": noisy_summary,
            "timing": noisy_timing,
        },
    }


def run_all_aer(
    *,
    shots: int = SHOTS,
    seed: int = SEED,
    ideal_warm_repeats: int = 5,
    noisy_warm_repeats: int = 3,
    circuit_export_dir: Path | None = Path("results/benchmark/circuits"),
) -> dict[str, Any]:
    """Run all 7 benchmark conditions on Aer Ideal and Aer Noisy (FakeFez)."""
    fake_backend = FakeFez()
    ideal_sim = AerSimulator()
    noisy_sim = AerSimulator.from_backend(fake_backend)

    results = [
        run_aer_condition(
            cond,
            ideal_sim=ideal_sim,
            noisy_sim=noisy_sim,
            fake_backend=fake_backend,
            shots=shots,
            seed=seed,
            ideal_warm_repeats=ideal_warm_repeats,
            noisy_warm_repeats=noisy_warm_repeats,
            circuit_export_dir=circuit_export_dir,
        )
        for cond in CONDITIONS
    ]
    return {
        "backend": "qiskit_aer_cpu",
        "evidence_category": "quantum_circuit_simulation",
        "noisy_snapshot_backend": fake_backend.name,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "versions": {
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
            "qiskit_ibm_runtime": qiskit_ibm_runtime.__version__,
        },
        "machine": machine_metadata(),
        "shots": shots,
        "seed": seed,
        "optimization_level": OPT_LEVEL,
        "conditions": results,
    }


def main() -> None:
    """CLI entry point for the Qiskit Aer benchmark."""
    parser = argparse.ArgumentParser(description="Run Qiskit Aer benchmark suite.")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--ideal-warm-repeats", type=int, default=5)
    parser.add_argument("--noisy-warm-repeats", type=int, default=3)
    parser.add_argument(
        "--output", type=Path, default=Path("results/benchmark/aer_laptop.json")
    )
    parser.add_argument(
        "--export-circuits", type=Path, default=Path("results/benchmark/circuits")
    )
    args = parser.parse_args()

    payload = run_all_aer(
        shots=args.shots,
        seed=args.seed,
        ideal_warm_repeats=args.ideal_warm_repeats,
        noisy_warm_repeats=args.noisy_warm_repeats,
        circuit_export_dir=args.export_circuits,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote Aer CPU results to {args.output}")
    for row in payload["conditions"]:
        cid = row["condition"]["condition_id"]
        fi = row["aer_ideal"]["metrics"]["observed_ghz_fidelity"]
        fn = row["aer_noisy_fake_fez"]["metrics"]["observed_ghz_fidelity"]
        ex = row["exact_reference"]["global_fidelity"]
        ti = row["aer_ideal"]["timing"]["warm_exec_median_s"] * 1e3
        tn = row["aer_noisy_fake_fez"]["timing"]["warm_exec_median_s"] * 1e3
        cz = row["transpiled_fake_fez_profile"]["cz_count"]
        depth = row["transpiled_fake_fez_profile"]["depth"]
        print(
            f"  {cid:14s} | cz={cz:3d} d={depth:4d} | exact={ex:.4f} | "
            f"ideal={fi:.4f} ({ti:6.1f} ms) | noisy={fn:.4f} ({tn:7.1f} ms)"
        )


if __name__ == "__main__":
    main()
