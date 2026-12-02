"""Tests for the audited bit-packed basis trajectory simulator."""

from __future__ import annotations

from collections import Counter

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.primitives import BackendSamplerV2
from qiskit_aer import AerSimulator

from qpu_rl.basis_simulator import (
    BasisTrajectorySimulator,
    audit_basis_circuit,
    execute_basis_simulator,
)


def _basis_circuit(
    num_qubits: int,
    value: int,
    gate_name: str,
) -> QuantumCircuit:
    qubits = QuantumRegister(num_qubits, "q")
    output = ClassicalRegister(num_qubits, "out")
    circuit = QuantumCircuit(qubits, output)
    for index in range(num_qubits):
        if (value >> index) & 1:
            circuit.x(qubits[index])
    if gate_name == "x":
        circuit.x(qubits[0])
    elif gate_name == "cx":
        circuit.cx(qubits[0], qubits[1])
    elif gate_name == "ccx":
        circuit.ccx(qubits[0], qubits[1], qubits[2])
    elif gate_name == "swap":
        circuit.swap(qubits[0], qubits[1])
    elif gate_name == "cswap":
        circuit.cswap(qubits[0], qubits[1], qubits[2])
    circuit.measure(qubits, output)
    return circuit


def _apply_classical_gate(value: int, gate_name: str) -> int:
    def bit(index: int) -> int:
        return (value >> index) & 1

    if gate_name == "x":
        return value ^ 1
    if gate_name == "cx":
        return value ^ (bit(0) << 1)
    if gate_name == "ccx":
        return value ^ (bit(0) & bit(1)) << 2
    if gate_name == "swap":
        return value ^ ((bit(0) ^ bit(1)) << 0) ^ ((bit(0) ^ bit(1)) << 1)
    if gate_name == "cswap":
        difference = bit(1) ^ bit(2)
        if bit(0):
            return value ^ (difference << 1) ^ (difference << 2)
        return value
    raise AssertionError(f"unknown gate {gate_name}")


@pytest.mark.parametrize(
    ("gate_name", "num_qubits"),
    (("x", 1), ("cx", 2), ("ccx", 3), ("swap", 2), ("cswap", 3)),
)
def test_reversible_gate_truth_tables(
    gate_name: str,
    num_qubits: int,
) -> None:
    backend = BasisTrajectorySimulator(num_qubits=max(3, num_qubits))
    for value in range(1 << num_qubits):
        circuit = _basis_circuit(num_qubits, value, gate_name)
        result = backend.run(circuit, shots=1).result()
        counts = result.get_counts()
        measured = int(next(iter(counts)), 2)
        assert counts == {next(iter(counts)): 1}
        assert measured == _apply_classical_gate(value, gate_name)


def test_sampler_v2_returns_out_register_counts_and_shot_ordered_memory() -> None:
    qubits = QuantumRegister(2, "q")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.h(qubits[0])
    circuit.cx(qubits[0], qubits[1])
    circuit.measure(qubits, output)

    report = execute_basis_simulator(circuit, shots=67, seed=41)
    assert report["sampler"] == "qiskit.primitives.BackendSamplerV2"
    assert report["sampler_submissions"] == 1
    assert sum(report["counts"].values()) == 67
    assert len(report["shot_memory"]) == 67
    assert Counter(report["shot_memory"]) == report["counts"]
    assert set(report["counts"]) <= {"00", "11"}
    assert report["basis_audit"]["passed"] is True
    assert "hardware behavior" in report["interpretation"]


def test_backend_sampler_v2_uses_the_backend_result_memory() -> None:
    qubits = QuantumRegister(1, "q")
    output = ClassicalRegister(1, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.h(qubits[0])
    circuit.measure(qubits[0], output[0])
    backend = BasisTrajectorySimulator(num_qubits=2, seed=17)
    sampler = BackendSamplerV2(
        backend=backend,
        options={"default_shots": 71, "seed_simulator": 17},
    )
    result = sampler.run([circuit], shots=71).result()
    bit_array = result[0].data.out
    assert len(bit_array.get_bitstrings()) == 71
    assert sum(bit_array.get_counts().values()) == 71
    assert backend.submission_count == 1


def test_seed_and_nonmultiple_of_word_size_are_reproducible() -> None:
    qubits = QuantumRegister(2, "q")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.h(qubits[0])
    circuit.h(qubits[1])
    circuit.measure(qubits, output)

    first = execute_basis_simulator(circuit, shots=65, seed=2026)
    second = execute_basis_simulator(circuit, shots=65, seed=2026)
    assert first["counts"] == second["counts"]
    assert first["shot_memory"] == second["shot_memory"]
    assert len(first["shot_memory"]) == 65
    assert set(first["counts"]) <= {"00", "01", "10", "11"}


def test_fresh_hadamard_coins_produce_independent_joint_distribution() -> None:
    qubits = QuantumRegister(3, "q")
    output = ClassicalRegister(3, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.h(qubits[0])
    circuit.h(qubits[1])
    circuit.cx(qubits[0], qubits[2])
    circuit.cx(qubits[1], qubits[2])
    circuit.measure(qubits, output)

    report = execute_basis_simulator(circuit, shots=4096, seed=112)
    assert set(report["counts"]) <= {"000", "011", "101", "110"}
    assert len(report["counts"]) == 4
    for count in report["counts"].values():
        assert abs(count / 4096 - 0.25) < 0.04


def test_sampled_joint_distribution_agrees_with_aer_for_coin_circuit() -> None:
    qubits = QuantumRegister(3, "q")
    output = ClassicalRegister(3, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.h(qubits[0])
    circuit.h(qubits[1])
    circuit.cx(qubits[0], qubits[2])
    circuit.cx(qubits[1], qubits[2])
    circuit.measure(qubits, output)

    basis = execute_basis_simulator(circuit, shots=4096, seed=91)["counts"]
    aer = (
        AerSimulator(seed_simulator=92)
        .run(circuit, shots=4096, seed_simulator=92)
        .result()
    )
    aer_counts = aer.get_counts()
    assert set(basis) <= {"000", "011", "101", "110"}
    assert set(aer_counts) <= {"000", "011", "101", "110"}
    for bitstring in ("000", "011", "101", "110"):
        basis_rate = basis.get(bitstring, 0) / 4096
        aer_rate = aer_counts.get(bitstring, 0) / 4096
        assert abs(basis_rate - aer_rate) < 0.06


def test_measure_and_reset_end_a_coin_before_reuse() -> None:
    qubits = QuantumRegister(1, "q")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(qubits, output)
    circuit.h(qubits[0])
    circuit.measure(qubits[0], output[0])
    circuit.reset(qubits[0])
    circuit.h(qubits[0])
    circuit.measure(qubits[0], output[1])

    audit = audit_basis_circuit(circuit)
    assert audit.hadamard_coin_roots == (0,)
    assert audit.measured_qubits == (0,)
    assert audit.reset_qubits == (0,)
    counts = (
        BasisTrajectorySimulator(num_qubits=1)
        .run(circuit, shots=2048, seed_simulator=123)
        .result()
        .get_counts()
    )
    assert set(counts) == {"00", "01", "10", "11"}
    for count in counts.values():
        assert abs(count / 2048 - 0.25) < 0.05


@pytest.mark.parametrize(
    ("builder", "message"),
    (
        (lambda qc: (qc.h(0), qc.h(0), qc.measure(0, 0)), "Hadamard"),
        (lambda qc: (qc.h(0), qc.cx(1, 0)), "target"),
        (lambda qc: (qc.h(0), qc.swap(0, 1)), "operand"),
        (lambda qc: (qc.h(0), qc.cx(0, 1), qc.h(1)), "dependencies"),
        (lambda qc: qc.z(0), "unsupported operation 'z'"),
        (lambda qc: qc.rz(0.3, 0), "unsupported operation 'rz'"),
    ),
)
def test_audit_rejects_interference_and_unsupported_gates(builder, message) -> None:
    circuit = QuantumCircuit(2, 1)
    builder(circuit)
    with pytest.raises(ValueError, match=message):
        audit_basis_circuit(circuit)


def test_audit_allows_coin_as_cswap_control_but_not_swap_target() -> None:
    allowed = QuantumCircuit(3, 1)
    allowed.h(0)
    allowed.cswap(0, 1, 2)
    allowed.measure(0, 0)
    assert audit_basis_circuit(allowed).passed

    forbidden = QuantumCircuit(3, 1)
    forbidden.h(0)
    forbidden.cswap(1, 0, 2)
    with pytest.raises(ValueError, match="operand"):
        audit_basis_circuit(forbidden)


def test_audit_rejects_control_flow_and_classical_conditions() -> None:
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with circuit.if_test((circuit.clbits[0], 1)):
        circuit.x(0)
    with pytest.raises(ValueError, match="unsupported operation"):
        audit_basis_circuit(circuit)


def test_backend_limits_and_run_options_are_validated() -> None:
    backend = BasisTrajectorySimulator(num_qubits=1)
    with pytest.raises(ValueError, match="capacity"):
        backend.run(QuantumCircuit(2), shots=1)
    with pytest.raises(ValueError, match="unsupported run option"):
        backend.run(QuantumCircuit(1), shots=1, unsupported=True)
    with pytest.raises(ValueError, match="positive"):
        backend.run(QuantumCircuit(1), shots=0)


def test_custom_gate_cannot_impersonate_a_supported_instruction() -> None:
    circuit = QuantumCircuit(1)
    circuit.append(Gate("h", 1, []), [0])
    with pytest.raises(ValueError, match="custom implementation"):
        audit_basis_circuit(circuit)


def test_noncoin_classical_gates_match_python_truth_tables() -> None:
    assert _apply_classical_gate(0b011, "ccx") == 0b111
    assert _apply_classical_gate(0b011, "cswap") == 0b101
    for value in range(8):
        assert _apply_classical_gate(value, "cswap") in range(8)


def test_audit_runs_once_per_circuit_in_backend_and_sampler_helper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qpu_rl import basis_simulator

    original_audit = basis_simulator.audit_basis_circuit
    calls = 0

    def counted_audit(circuit: QuantumCircuit) -> basis_simulator.BasisAudit:
        nonlocal calls
        calls += 1
        return original_audit(circuit)

    monkeypatch.setattr(basis_simulator, "audit_basis_circuit", counted_audit)

    qubits = QuantumRegister(2, "q")
    output = ClassicalRegister(2, "out")
    valid = QuantumCircuit(qubits, output)
    valid.h(qubits[0])
    valid.cx(qubits[0], qubits[1])
    valid.measure(qubits, output)

    report = execute_basis_simulator(valid, shots=8, seed=11)
    assert calls == 1
    assert report["basis_audit"]["passed"] is True

    calls = 0
    backend = BasisTrajectorySimulator(num_qubits=2)
    backend.run([valid, valid], shots=4).result()
    assert calls == 2
    assert len(backend.last_audits) == 2

    invalid = QuantumCircuit(QuantumRegister(1, "q"), ClassicalRegister(1, "out"))
    invalid.z(0)
    invalid.measure(0, 0)
    calls = 0
    with pytest.raises(ValueError, match="unsupported operation 'z'"):
        backend.run(invalid, shots=1)
    assert calls == 1
    assert backend.submission_count == 1

    calls = 0
    with pytest.raises(ValueError, match="unsupported operation 'z'"):
        execute_basis_simulator(invalid, shots=1, seed=11)
    assert calls == 1
