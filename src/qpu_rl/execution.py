"""Simulator execution, result decoding, and IBM target resource accounting."""

from __future__ import annotations

import hashlib
import importlib.metadata
import math
import platform
import time
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
    reset_error,
    thermal_relaxation_error,
)
from qiskit_ibm_runtime.executor_sampler import Sampler

from qpu_rl.environment import TaskSpec


@dataclass(frozen=True)
class NoiseSettings:
    """Explicit synthetic noise settings; these are not device calibrations."""

    one_qubit_error: float = 0.0002
    two_qubit_error: float = 0.002
    reset_failure: float = 0.001
    readout_error: float = 0.01
    t1_us: float = 200.0
    t2_us: float = 150.0
    memory_delay_us: float = 0.0

    def __post_init__(self) -> None:
        for value in (
            self.one_qubit_error,
            self.two_qubit_error,
            self.reset_failure,
            self.readout_error,
        ):
            if not 0 <= value <= 1:
                raise ValueError("Noise probabilities must be in [0, 1].")
        if self.t1_us <= 0 or not 0 < self.t2_us <= 2 * self.t1_us:
            raise ValueError("Require T1 > 0 and 0 < T2 <= 2*T1.")
        if self.memory_delay_us < 0:
            raise ValueError("Memory delay must be nonnegative.")


def synthetic_noise(settings: NoiseSettings) -> NoiseModel:
    """Build a declared noise model including optional per-step memory exposure.

    The id channel represents the explicitly inserted memory-delay instruction,
    not a complete schedule-dependent idle-noise model.
    """
    noise = NoiseModel()
    noise.add_all_qubit_quantum_error(
        depolarizing_error(settings.one_qubit_error, 1), ["x", "sx", "h"]
    )
    noise.add_all_qubit_quantum_error(
        depolarizing_error(settings.two_qubit_error, 2), ["cx"]
    )
    noise.add_all_qubit_quantum_error(
        reset_error(1 - settings.reset_failure, settings.reset_failure), "reset"
    )
    probability = settings.readout_error
    noise.add_all_qubit_readout_error(
        ReadoutError([[1 - probability, probability], [probability, 1 - probability]])
    )
    if settings.memory_delay_us:
        noise.add_all_qubit_quantum_error(
            thermal_relaxation_error(
                settings.t1_us, settings.t2_us, settings.memory_delay_us
            ),
            "id",
        )
    return noise


def versions() -> dict[str, str]:
    """Return the actual execution environment versions."""
    packages = ("qiskit", "qiskit-aer", "qiskit-ibm-runtime", "numpy")
    return {"python": platform.python_version()} | {
        package: importlib.metadata.version(package) for package in packages
    }


def summarize_counts(counts: dict[str, int], task: TaskSpec) -> dict[str, Any]:
    """Decode the composition's 18-bit output, including independent task return."""
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("At least one shot is required.")
    returns: Counter[int] = Counter()
    nominal_returns: Counter[int] = Counter()
    q_counts: Counter[str] = Counter()
    joint: Counter[str] = Counter()
    correct_trajectories = 0
    for bitstring, count in counts.items():
        value = int(bitstring.replace(" ", ""), 2)
        q_table = tuple((value >> (2 * entry)) & 3 for entry in range(4))
        action0, action1 = (value >> 8) & 1, (value >> 13) & 1
        reward0, reward1 = (value >> 11) & 3, (value >> 16) & 3
        terminal0 = action0 == task.quit_action
        expected0 = (0, 1, 1) if terminal0 else (1, 0, 0)
        expected1 = (
            (0, 1, 0) if terminal0 else (1, 1, 3 if action1 == task.good_action else 0)
        )
        observed0 = ((value >> 9) & 1, (value >> 10) & 1, reward0)
        observed1 = ((value >> 14) & 1, (value >> 15) & 1, reward1)
        correct_trajectories += count * (
            observed0 == expected0 and observed1 == expected1
        )
        observed_return = reward0 + reward1
        nominal_return = 1 if terminal0 else 3 * (action1 == task.good_action)
        returns[observed_return] += count
        nominal_returns[nominal_return] += count
        q_key = ",".join(map(str, q_table))
        q_counts[q_key] += count
        joint[f"{q_key};{observed_return}"] += count
    mean = sum(value * count for value, count in returns.items()) / total
    variance = sum(
        count * (value - mean) ** 2 for value, count in returns.items()
    ) / max(total - 1, 1)
    standard_error = math.sqrt(variance / total)
    return {
        "shots": total,
        "mean_return": mean,
        "standard_error": standard_error,
        "approximate_95_percent_interval": [
            mean - 1.96 * standard_error,
            mean + 1.96 * standard_error,
        ],
        "return_counts": dict(sorted(returns.items())),
        "nominal_return_counts": dict(sorted(nominal_returns.items())),
        "mean_nominal_return": sum(
            value * count for value, count in nominal_returns.items()
        )
        / total,
        "trajectory_agreement": correct_trajectories / total,
        "q_counts": dict(q_counts),
        "joint_counts": dict(joint),
    }


def execute_simulator(
    circuit: QuantumCircuit,
    *,
    shots: int = 1024,
    seed: int = 1729,
    noise: NoiseSettings | None = None,
    native_basis: bool = False,
) -> dict[str, Any]:
    """Run one complete resident-learning circuit through the Runtime Sampler.

    There is one submission and one result collection, with no host update during
    training. Native-basis mode decomposes all multi-controlled gates to CX gates.
    """
    if shots <= 0:
        raise ValueError("shots must be positive.")
    backend = AerSimulator(
        method="matrix_product_state",
        seed_simulator=seed,
        max_parallel_threads=2,
        noise_model=synthetic_noise(noise) if noise else None,
    )
    start = time.perf_counter()
    if native_basis or noise:
        compiled = transpile(
            circuit,
            basis_gates=["rz", "sx", "x", "cx", "id", "reset"],
            optimization_level=0 if noise else 1,
            seed_transpiler=seed,
        )
    else:
        compiled = transpile(
            circuit, backend, optimization_level=1, seed_transpiler=seed
        )
    compile_seconds = time.perf_counter() - start
    sampler = Sampler(mode=backend)
    start = time.perf_counter()
    result = sampler.run([compiled], shots=shots).result()
    execution_seconds = time.perf_counter() - start
    return {
        "counts": result[0].data.out.get_counts(),
        "compile_seconds": compile_seconds,
        "execution_seconds": execution_seconds,
        "host_training_feedback_calls": 0,
        "sampler_submissions": 1,
        "simulator_method": "matrix_product_state",
        "seed": seed,
        "noise": asdict(noise) if noise else None,
        "resources": circuit_resources(compiled),
        "versions": versions(),
    }


def circuit_resources(circuit: QuantumCircuit) -> dict[str, Any]:
    """Report gates and active width without claiming an execution time."""
    active = {
        circuit.find_bit(bit).index
        for instruction in circuit.data
        for bit in instruction.qubits
    }
    return {
        "width": circuit.num_qubits,
        "active_qubits": len(active),
        "active_qubit_indices": sorted(active),
        "depth": circuit.depth(),
        "two_qubit_gates": sum(
            len(instruction.qubits) == 2 for instruction in circuit.data
        ),
        "operations": dict(circuit.count_ops()),
    }


def execute_backend(
    circuit: QuantumCircuit,
    backend: Any,
    *,
    shots: int = 1024,
    seed: int = 1729,
) -> dict[str, Any]:
    """Execute on a supplied backend through the same Sampler contract.

    Supplying a real IBM backend submits a real job. Project validation does not
    invoke this path with hardware. Credentials remain managed by Runtime.
    """
    if shots <= 0:
        raise ValueError("shots must be positive.")
    start = time.perf_counter()
    compiled = transpile(
        circuit, backend=backend, optimization_level=1, seed_transpiler=seed
    )
    compile_seconds = time.perf_counter() - start
    unsupported = [
        instruction.operation.name
        for instruction in compiled.data
        if not backend.target.instruction_supported(
            operation_name=instruction.operation.name,
            qargs=tuple(compiled.find_bit(q).index for q in instruction.qubits),
        )
    ]
    if unsupported:
        raise ValueError(f"Unsupported target instructions: {unsupported}")
    start = time.perf_counter()
    result = Sampler(mode=backend).run([compiled], shots=shots).result()
    return {
        "counts": result[0].data.out.get_counts(),
        "backend": backend.name,
        "compile_seconds": compile_seconds,
        "execution_seconds": time.perf_counter() - start,
        "host_training_feedback_calls": 0,
        "sampler_submissions": 1,
        "resources": circuit_resources(compiled),
        "versions": versions(),
        "seed_transpiler": seed,
    }


def profile_ibm_target(
    circuit: QuantumCircuit, *, seed: int = 1729, snapshot_name: str = "torino"
) -> tuple[QuantumCircuit, dict[str, Any]]:
    """Compile to an offline IBM snapshot, preserving Torino as the legacy default."""
    from qpu_rl.ibm_targets import resolve_snapshot, target_metadata

    target = resolve_snapshot(snapshot_name)
    if circuit.num_qubits > target.num_qubits:
        raise ValueError(
            f"Circuit requires {circuit.num_qubits} qubits; "
            f"{target.name} provides {target.num_qubits}."
        )
    start = time.perf_counter()
    compiled = transpile(circuit, target, optimization_level=1, seed_transpiler=seed)
    invalid = []
    for instruction in compiled.data:
        indices = tuple(compiled.find_bit(bit).index for bit in instruction.qubits)
        if not target.target.instruction_supported(
            operation_name=instruction.operation.name, qargs=indices
        ):
            invalid.append({"operation": instruction.operation.name, "qubits": indices})
    # This is an instruction-duration lower bound. It omits controller effects
    # and any added server-side operations, so it is not a hardware timing claim.
    durations = [0.0] * compiled.num_qubits
    missing_durations: set[str] = set()
    for instruction in compiled.data:
        indices = tuple(compiled.find_bit(bit).index for bit in instruction.qubits)
        properties = target.target[instruction.operation.name].get(indices)
        duration = None if properties is None else properties.duration
        if duration is None:
            missing_durations.add(instruction.operation.name)
            duration = 0.0
        finish = max((durations[index] for index in indices), default=0) + duration
        for index in indices:
            durations[index] = finish
    properties = target.properties().to_dict()
    digest = hashlib.sha256(repr(properties).encode()).hexdigest()
    report = {
        "backend": target.name,
        "source": f"bundled {type(target).__name__} snapshot; no live hardware queried",
        "target_selection": target_metadata(target),
        "snapshot_last_update": str(properties.get("last_update_date")),
        "snapshot_properties_sha256": digest,
        "compile_seconds": time.perf_counter() - start,
        "instruction_compatible": not invalid,
        "unsupported_instructions": invalid,
        "duration_lower_bound_seconds": max(durations),
        "missing_instruction_durations": sorted(missing_durations),
        "duration_limitation": (
            "No controller latency or server-side additions modeled."
        ),
        "resources": circuit_resources(compiled),
        "versions": versions(),
    }
    return compiled, report
