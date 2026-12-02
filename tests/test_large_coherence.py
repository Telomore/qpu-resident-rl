"""Global coherence controls on the full 64-qubit physical system."""

import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

from qpu_rl.large_execution import execute_large_simulator
from qpu_rl.quantum_environment import append_ghz_verifier


@pytest.mark.parametrize(("dephase", "expected"), [(False, 0.0), (True, 0.5)])
def test_64_qubit_verifier_distinguishes_phase_flip_and_incoherent_mixture(
    dephase: bool, expected: float
) -> None:
    """Identical Z-basis populations do not imply GHZ target coherence."""
    system = QuantumRegister(64, "system")
    ancilla = QuantumRegister(1, "dephaser")
    output = ClassicalRegister(64, "out")
    circuit = QuantumCircuit(system, ancilla, output)
    circuit.h(system[0])
    for edge in range(63):
        circuit.cx(system[edge], system[edge + 1])
    if dephase:
        # Tracing this entangled ancilla removes the GHZ off-diagonal terms.
        circuit.h(ancilla[0])
        circuit.cz(ancilla[0], system[0])
        circuit.reset(ancilla[0])
    else:
        circuit.z(system[0])
    append_ghz_verifier(circuit, system)
    circuit.measure(system, output)
    result = execute_large_simulator(circuit, shots=256, seed=3081)
    fidelity = result["counts"].get("0" * 64, 0) / 256
    assert fidelity == pytest.approx(expected, abs=0.10 if dephase else 1e-12)
