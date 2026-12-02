"""Output decoding, input validation, and backend-independent execution checks."""

import pytest
from qiskit import ClassicalRegister, QuantumCircuit
from qiskit_aer import AerSimulator

from qpu_rl.circuit import Experiment, build_circuit
from qpu_rl.environment import TaskSpec
from qpu_rl.execution import NoiseSettings, execute_backend, summarize_counts


def test_decode_quit_and_delayed_rewards() -> None:
    """The stored rewards and independently reconstructed task return agree."""
    quit_value = (1 << 10) | (1 << 11) | (1 << 15)
    delayed_value = (1 << 8) | (1 << 9) | (1 << 13) | (1 << 14)
    delayed_value |= (1 << 15) | (3 << 16)
    counts = {format(quit_value, "018b"): 2, format(delayed_value, "018b"): 2}
    summary = summarize_counts(counts, TaskSpec())
    assert summary["mean_return"] == pytest.approx(2)
    assert summary["mean_nominal_return"] == pytest.approx(2)
    assert summary["trajectory_agreement"] == 1


def test_corrupt_reward_is_not_reported_as_nominal_success() -> None:
    """Independent trajectory decoding exposes a flipped terminal reward bit."""
    corrupt = (1 << 10) | (3 << 11) | (1 << 15)
    result = summarize_counts({format(corrupt, "018b"): 1}, TaskSpec())
    assert result["mean_return"] == 3
    assert result["mean_nominal_return"] == 1
    assert result["trajectory_agreement"] == 0


@pytest.mark.parametrize("episodes", [-1, 129, True, 1.5])
def test_invalid_episode_count(episodes) -> None:
    with pytest.raises((ValueError, TypeError)):
        Experiment(episodes=episodes)


def test_invalid_noise() -> None:
    with pytest.raises(ValueError):
        NoiseSettings(t1_us=1, t2_us=3)
    with pytest.raises(ValueError):
        NoiseSettings(two_qubit_error=-0.1)


def test_shared_backend_adapter_locally() -> None:
    """Exercise the hardware adapter locally without an IBM account."""
    circuit = QuantumCircuit(1)
    circuit.add_register(ClassicalRegister(1, "out"))
    circuit.x(0)
    circuit.measure(0, 0)
    result = execute_backend(circuit, AerSimulator(), shots=4)
    assert result["counts"] == {"1": 4}
    assert result["sampler_submissions"] == 1


def test_memory_exposure_is_explicit_and_q_table_is_never_reset() -> None:
    circuit = build_circuit(Experiment(episodes=1, memory_exposure=True))
    assert circuit.count_ops()["id"] == 32
    q_bits = set(circuit.qregs[0])
    assert all(
        not q_bits.intersection(instruction.qubits)
        for instruction in circuit.data
        if instruction.operation.name == "reset"
    )
