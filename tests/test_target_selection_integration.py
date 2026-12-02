"""Offline target selection, capacity, and CLI integration tests."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
import qiskit_ibm_runtime
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

import qpu_rl.execution as execution
import qpu_rl.large_cli as large_cli
import qpu_rl.large_execution as large_execution
import qpu_rl.target_validation as target_validation
from qpu_rl.ibm_targets import max_system_qubits, resolve_snapshot, target_metadata
from qpu_rl.large_circuit import LargeExperiment, build_large_circuit
from qpu_rl.large_execution import profile_large_target
from qpu_rl.target_validation import execute_target_simulator


def test_largest_snapshot_selection_and_policy_width_boundaries() -> None:
    target = resolve_snapshot("largest")
    metadata = target_metadata(target)

    assert target.name == "fake_kingston"
    assert target.num_qubits == 156
    assert metadata["fake_class"] == "FakeKingston"
    assert metadata["programming_capacity"] == 156
    assert metadata["offline"] is True
    assert metadata["access_unverified"] is True
    assert max_system_qubits(156, 1) == 78
    assert max_system_qubits(156, 2) == 51

    compact_fit = LargeExperiment(system_qubits=78, policy_bits=1)
    compact_over = LargeExperiment(system_qubits=79, policy_bits=1)
    confidence_fit = LargeExperiment(system_qubits=51, policy_bits=2)
    confidence_over = LargeExperiment(system_qubits=52, policy_bits=2)
    assert compact_fit.total_qubits == 156
    assert compact_over.total_qubits == 158
    assert confidence_fit.total_qubits == 154
    assert confidence_over.total_qubits == 157


def test_profile_large_target_propagates_snapshot_and_checks_capacity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, int]] = []

    def fake_profile(
        circuit: QuantumCircuit, *, seed: int, snapshot_name: str
    ) -> tuple[QuantumCircuit, dict[str, Any]]:
        calls.append((snapshot_name, seed))
        return circuit, {
            "backend": "fake_kingston",
            "instruction_compatible": True,
            "target_selection": target_metadata(resolve_snapshot(snapshot_name)),
        }

    monkeypatch.setattr(large_execution, "profile_ibm_target", fake_profile)

    fitting = build_large_circuit(LargeExperiment(system_qubits=51, policy_bits=2))
    report = profile_large_target(fitting, seed=79, snapshot_name="largest")
    assert report["status"] == "compiled"
    assert report["target_selection"]["programming_capacity"] == 156
    assert calls == [("largest", 79)]

    too_wide = build_large_circuit(LargeExperiment(system_qubits=52, policy_bits=2))
    capacity_report = profile_large_target(too_wide, snapshot_name="FakeKingston")
    assert capacity_report["status"] == "capacity_exceeded"
    assert capacity_report["required_qubits"] == 157
    assert capacity_report["available_qubits"] == 156
    assert capacity_report["target_selection"]["name"] == "fake_kingston"
    assert calls == [("largest", 79)]


def test_profile_ibm_target_rejects_oversize_circuit_before_transpile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_transpile(*args: object, **kwargs: object) -> None:
        pytest.fail("oversize circuit must fail before transpilation")

    monkeypatch.setattr(execution, "transpile", unexpected_transpile)
    circuit = QuantumCircuit(157)
    with pytest.raises(ValueError, match="provides 156"):
        execution.profile_ibm_target(circuit, snapshot_name="kingston")


def test_ideal_small_probe_runs_on_offline_kingston_without_runtime_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_service(*args: object, **kwargs: object) -> None:
        pytest.fail("offline target simulation must not construct RuntimeService")

    monkeypatch.setattr(
        qiskit_ibm_runtime, "QiskitRuntimeService", unexpected_service, raising=False
    )
    system = QuantumRegister(2, "system")
    output = ClassicalRegister(2, "out")
    circuit = QuantumCircuit(system, output)
    circuit.h(system[0])
    circuit.cx(system[0], system[1])
    circuit.measure(system, output)

    result = execute_target_simulator(
        circuit,
        shots=8,
        seed=2089,
        noisy=False,
        snapshot_name="largest",
    )

    assert sum(result["counts"].values()) == 8
    assert set(result["counts"]).issubset({"00", "11"})
    assert result["sampler_submissions"] == 1
    assert result["noise_enabled"] is False
    assert result["noise_model"] is None
    assert result["simulator_method"] == "matrix_product_state"
    assert result["target"]["backend"] == "fake_kingston"
    assert "FakeKingston" in result["target"]["source"]
    selection = result["target"]["target_selection"]
    assert selection["programming_capacity"] == 156
    assert selection["offline"] is True
    assert selection["access_unverified"] is True
    assert selection["snapshot_date"] is not None
    snapshot_day = date.fromisoformat(selection["snapshot_date"][:10])
    assert snapshot_day < date(2026, 11, 5)


def test_large_cli_fit_target_uses_largest_snapshot_without_hardware(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    captured: dict[str, object] = {}

    def fake_execute(
        circuit: QuantumCircuit, *, shots: int, seed: int
    ) -> dict[str, Any]:
        captured["circuit"] = circuit
        captured["shots"] = shots
        captured["seed"] = seed
        classical_width = circuit.cregs[0].size
        return {"counts": {"0" * classical_width: shots}}

    def unexpected_service(*args: object, **kwargs: object) -> None:
        pytest.fail("offline fit-target CLI must not access RuntimeService")

    output_path = tmp_path / "fit.json"
    monkeypatch.setattr(large_cli, "execute_large_simulator", fake_execute)
    monkeypatch.setattr(
        qiskit_ibm_runtime, "QiskitRuntimeService", unexpected_service, raising=False
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qpu-rl-large",
            "--fit-target",
            "--episodes",
            "0",
            "--shots",
            "3",
            "--output",
            str(output_path),
        ],
    )

    large_cli.main()

    capsys.readouterr()
    payload = json.loads(output_path.read_text())
    config = payload["config"]
    assert config["system_qubits"] == 51
    assert config["policy_bits"] == 2
    assert payload["target_fitted"] is True
    assert payload["target_assumption"]["name"] == "fake_kingston"
    assert payload["target_assumption"]["offline"] is True
    assert payload["target_assumption"]["access_unverified"] is True
    assert captured["shots"] == 3
    assert captured["circuit"].num_qubits == 154


@pytest.mark.parametrize(
    ("extra_args", "error_text"),
    (
        (("--system-qubits", "8", "--fit-target"), "Choose --fit-target"),
        (("--fit-target", "--backend-name", "ibm_backend"), "For live execution"),
        (("--target-name", "unknown_snapshot"), "unknown IBM fake target"),
    ),
)
def test_large_cli_rejects_conflicting_or_unknown_target_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra_args: tuple[str, ...],
    error_text: str,
) -> None:
    def unexpected_execute(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid target arguments must stop before execution")

    monkeypatch.setattr(large_cli, "execute_large_simulator", unexpected_execute)
    monkeypatch.setattr(
        sys, "argv", ["qpu-rl-large", *extra_args, "--output", "/tmp/unused.json"]
    )

    with pytest.raises(SystemExit) as error:
        large_cli.main()

    assert error.value.code == 2
    assert error_text in capsys.readouterr().err


def test_large_cli_target_ideal_propagates_named_snapshot_and_checks_capacity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: dict[str, object] = {}

    def fake_target_execute(
        circuit: QuantumCircuit,
        *,
        shots: int,
        seed: int,
        noisy: bool,
        snapshot_name: str,
    ) -> dict[str, Any]:
        seen.update(
            circuit=circuit,
            shots=shots,
            seed=seed,
            noisy=noisy,
            snapshot_name=snapshot_name,
        )
        return {"counts": {"0" * circuit.cregs[0].size: shots}}

    monkeypatch.setattr(
        target_validation, "execute_target_simulator", fake_target_execute
    )
    output_path = tmp_path / "target.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qpu-rl-large",
            "--system-qubits",
            "3",
            "--policy-bits",
            "1",
            "--target-name",
            "kingston",
            "--target-ideal",
            "--shots",
            "2",
            "--output",
            str(output_path),
        ],
    )
    large_cli.main()
    capsys.readouterr()

    assert seen["snapshot_name"] == "kingston"
    assert seen["noisy"] is False
    payload = json.loads(output_path.read_text())
    assert payload["target_assumption"]["programming_capacity"] == 156

    def unexpected_target_execute(*args: object, **kwargs: object) -> None:
        pytest.fail("over-capacity target ideal mode must fail before execution")

    monkeypatch.setattr(
        target_validation, "execute_target_simulator", unexpected_target_execute
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "qpu-rl-large",
            "--system-qubits",
            "45",
            "--policy-bits",
            "2",
            "--target-name",
            "torino",
            "--target-ideal",
        ],
    )
    with pytest.raises(SystemExit) as error:
        large_cli.main()
    assert error.value.code == 2
    assert "exceeds the selected snapshot capacity" in capsys.readouterr().err
