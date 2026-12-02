"""Large structured-circuit simulation without a dense-state allocation."""

from __future__ import annotations

import time
from typing import Any

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime.executor_sampler import Sampler

from qpu_rl.execution import circuit_resources, profile_ibm_target, versions
from qpu_rl.ibm_targets import resolve_snapshot, target_metadata


def execute_large_simulator(
    circuit: QuantumCircuit, *, shots: int = 128, seed: int = 1729
) -> dict[str, Any]:
    """Run complete resident training on MPS with an explicit simulator width.

    Aer 0.18.2 advertises 63 qubits by default for MPS. Its public
    set_max_qubits API expands this simulator configuration. This changes no
    hardware capacity and imposes no maximum MPS bond dimension.
    """
    if type(shots) is not int or shots <= 0:
        raise ValueError("shots must be a positive integer.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer.")
    backend = AerSimulator(
        method="matrix_product_state",
        seed_simulator=seed,
        max_parallel_threads=2,
        precision="double",
        matrix_product_state_max_bond_dimension=None,
        matrix_product_state_truncation_threshold=1e-16,
    )
    backend.set_max_qubits(circuit.num_qubits)
    start = time.perf_counter()
    compiled = transpile(
        circuit, backend=backend, optimization_level=1, seed_transpiler=seed
    )
    compile_seconds = time.perf_counter() - start
    start = time.perf_counter()
    result = Sampler(mode=backend).run([compiled], shots=shots).result()
    return {
        "counts": result[0].data.out.get_counts(),
        "seed": seed,
        "versions": versions(),
        "compile_seconds": compile_seconds,
        "execution_seconds": time.perf_counter() - start,
        "sampler_submissions": 1,
        "host_training_feedback_calls": 0,
        "resources": circuit_resources(compiled),
        "simulator": {
            "method": "matrix_product_state",
            "max_parallel_threads": 2,
            "advertised_simulator_qubits": backend.num_qubits,
            "max_bond_dimension": None,
            "truncation_threshold": 1e-16,
            "precision": "double",
            "noise": None,
            "limitation": (
                "Structured low-entanglement task; not arbitrary many-body simulation."
            ),
        },
    }


def profile_large_target(
    circuit: QuantumCircuit, *, seed: int = 1729, snapshot_name: str = "torino"
) -> dict[str, Any]:
    """Report hardware capacity before attempting target compilation."""
    target = resolve_snapshot(snapshot_name)
    if circuit.num_qubits > target.num_qubits:
        return {
            "status": "capacity_exceeded",
            "target": target.name,
            "required_qubits": circuit.num_qubits,
            "available_qubits": target.num_qubits,
            "instruction_compatible": False,
            "target_selection": target_metadata(target),
            "interpretation": "No target compilation attempted; circuit is too wide.",
        }
    _, report = profile_ibm_target(circuit, seed=seed, snapshot_name=snapshot_name)
    report["status"] = "compiled"
    return report
