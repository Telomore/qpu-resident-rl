"""Smoke tests for local execution against the bundled IBM target."""

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qpu_rl.target_validation import execute_target_simulator


def test_execute_target_simulator_returns_noisy_out_counts() -> None:
    """Compile a small circuit and execute it through Aer and Runtime Sampler."""
    qubits = QuantumRegister(1, "q")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.x(qubits[0])
    circuit.measure(qubits[0], output[0])

    report = execute_target_simulator(circuit, shots=32, seed=821)

    assert sum(report["counts"].values()) == 32
    assert report["sampler_submissions"] == 1
    assert report["simulator_method"] == "matrix_product_state"
    assert report["noise_enabled"] is True
    assert len(report["compiled_circuit_qpy_sha256"]) == 64
    assert report["target"]["backend"] == "fake_torino"
    assert report["target"]["instruction_compatible"] is True
    assert len(report["target"]["snapshot_properties_sha256"]) == 64
    assert report["noise_model"]["idle_relaxation_modeled"] is False
    assert report["resources"]["active_qubits"] == 1


def test_execute_target_simulator_rejects_missing_out_register() -> None:
    """The execution result needs the contract's named output register."""
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)

    with pytest.raises(ValueError, match="classical register named 'out'"):
        execute_target_simulator(circuit)


def test_execute_target_simulator_rejects_nonpositive_shots() -> None:
    """Invalid shot counts fail before target compilation or execution."""
    circuit = QuantumCircuit(1, 1)
    with pytest.raises(ValueError, match="shots must be positive"):
        execute_target_simulator(circuit, shots=0)
