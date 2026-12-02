"""Run IBM-target-compiled circuits on a local, snapshot-based simulator."""

from __future__ import annotations

import hashlib
import io
import time
from typing import Any

from qiskit import QuantumCircuit, qpy
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.executor_sampler import Sampler

from qpu_rl.execution import circuit_resources, profile_ibm_target
from qpu_rl.ibm_targets import resolve_snapshot


def execute_target_simulator(
    circuit: QuantumCircuit,
    *,
    shots: int = 256,
    seed: int = 1729,
    noisy: bool = True,
    snapshot_name: str = "torino",
) -> dict[str, Any]:
    """Execute an IBM-target-compiled circuit with the local Runtime Sampler.

    The input circuit is compiled against the selected bundled IBM snapshot.
    Aer simulates that same physical-width transpiled circuit with the
    matrix-product-state method. This avoids allocating a dense target-width state
    vector. A fresh local ``Sampler`` submits one circuit and returns counts from
    the circuit's classical register named ``out``.

    With ``noisy=True``, the simulator uses ``NoiseModel.from_backend`` built
    from the same bundled target snapshot. This model applies calibrated gate,
    reset, and readout noise. It is a gate-based model. It does not schedule the
    circuit or model relaxation during idle periods.

    Args:
        circuit: Circuit to compile and execute. It must have a classical
            register named ``out``.
        shots: Number of independent simulator shots. Must be a positive integer.
        seed: Seed used for target transpilation and Aer sampling. Must be a
            nonnegative integer.
        noisy: Whether to apply the fake target's backend-derived noise model.
        snapshot_name: Offline IBM snapshot alias; defaults to legacy Torino.

    Returns:
        A report with output-register ``counts``, timing, simulator settings,
        compiled resources, and the target snapshot provenance from
        ``profile_ibm_target``.

    Raises:
        TypeError: If ``shots``, ``seed``, or ``noisy`` has an invalid type.
        ValueError: If ``shots`` is not positive, ``seed`` is negative, or the
            circuit has no ``out`` classical register.
        RuntimeError: If target compilation produces unsupported instructions.
    """
    if isinstance(shots, bool) or not isinstance(shots, int):
        raise TypeError("shots must be an integer")
    if shots <= 0:
        raise ValueError("shots must be positive")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    if seed < 0:
        raise ValueError("seed must be nonnegative")
    if not isinstance(noisy, bool):
        raise TypeError("noisy must be a bool")
    if "out" not in {register.name for register in circuit.cregs}:
        raise ValueError("circuit must contain a classical register named 'out'")

    fake_backend = resolve_snapshot(snapshot_name)
    compiled, target_report = profile_ibm_target(
        circuit, seed=seed, snapshot_name=snapshot_name
    )
    if not target_report["instruction_compatible"]:
        raise RuntimeError(
            "IBM target compilation left unsupported instructions: "
            f"{target_report['unsupported_instructions']}"
        )

    compiled_buffer = io.BytesIO()
    qpy.dump(compiled, compiled_buffer)
    compiled_sha256 = hashlib.sha256(compiled_buffer.getvalue()).hexdigest()

    noise_model = NoiseModel.from_backend(fake_backend) if noisy else None
    simulator = AerSimulator(
        method="matrix_product_state",
        max_parallel_threads=2,
        noise_model=noise_model,
        seed_simulator=seed,
    )
    # Expand simulator metadata to the already-validated physical circuit width.
    # This does not change the real target's capacity or allocate a dense state.
    simulator.set_max_qubits(compiled.num_qubits)
    sampler = Sampler(mode=simulator)
    start = time.perf_counter()
    result = sampler.run([compiled], shots=shots).result()
    execution_seconds = time.perf_counter() - start

    try:
        counts = result[0].data.out.get_counts()
    except AttributeError as error:
        raise ValueError(
            "Sampler result does not contain the required 'out' register"
        ) from error

    return {
        "counts": counts,
        "shots": shots,
        "seed": seed,
        "sampler_submissions": 1,
        "sampler": "qiskit_ibm_runtime.executor_sampler.Sampler",
        "simulator": "qiskit-aer",
        "simulator_method": "matrix_product_state",
        "simulator_max_parallel_threads": 2,
        "execution_seconds": execution_seconds,
        "noise_enabled": noisy,
        "compiled_circuit_qpy_sha256": compiled_sha256,
        "noise_model": (
            {
                "source": f"NoiseModel.from_backend({type(fake_backend).__name__})",
                "calibration_snapshot_sha256": target_report[
                    "snapshot_properties_sha256"
                ],
                "idle_relaxation_modeled": False,
                "limitation": (
                    "Gate-based calibration noise only; no circuit scheduling "
                    "or idle-period relaxation model."
                ),
            }
            if noisy
            else None
        ),
        "target": target_report,
        "resources": circuit_resources(compiled),
    }
