"""Offline FakeBackend target selection and width-budget tests."""

from __future__ import annotations

import json

import pytest

from qpu_rl.ibm_targets import max_system_qubits, resolve_snapshot, target_metadata


def test_largest_snapshot_uses_stable_tie_break_and_156_capacity() -> None:
    """The maximum 156-qubit tie resolves to the first curated candidate."""
    backend = resolve_snapshot()
    metadata = target_metadata(backend)
    assert type(backend).__name__ == "FakeKingston"
    assert backend.num_qubits == 156
    assert metadata["name"] == "fake_kingston"
    assert metadata["programming_capacity"] == 156


@pytest.mark.parametrize(
    ("alias", "expected_name"),
    [
        ("kingston", "fake_kingston"),
        ("FakeKingston", "fake_kingston"),
        ("fake_kingston", "fake_kingston"),
        ("boston", "fake_boston"),
        ("FakeBoston", "fake_boston"),
        ("aachen", "fake_aachen"),
        ("FakeAachen", "fake_aachen"),
        ("fez", "fake_fez"),
        ("FakeFez", "fake_fez"),
        ("torino", "fake_torino"),
        ("FakeTorino", "fake_torino"),
        ("nighthawk", "fake_nighthawk"),
        ("FakeNighthawk", "fake_nighthawk"),
    ],
)
def test_short_and_full_names_resolve_offline_aliases(
    alias: str, expected_name: str
) -> None:
    """Resolve supported class and family aliases without network access."""
    assert resolve_snapshot(alias).name == expected_name


def test_largest_alias_is_case_insensitive_and_trims_whitespace() -> None:
    """Normalize harmless capitalization and surrounding whitespace."""
    assert resolve_snapshot("  LARGEST  ").name == "fake_kingston"


@pytest.mark.parametrize("name", ["", "IBM Quantum", "fake_unknown", None, 156])
def test_invalid_snapshot_names_raise_value_error(name: object) -> None:
    """Reject names outside the curated offline set."""
    with pytest.raises(ValueError, match="snapshot name|unknown IBM fake"):
        resolve_snapshot(name)  # type: ignore[arg-type]


def test_metadata_is_json_serializable_and_marks_access_unverified() -> None:
    """Metadata reports offline snapshot provenance without account claims."""
    metadata = target_metadata(resolve_snapshot("kingston"))
    json.dumps(metadata)
    assert set(metadata) == {
        "name",
        "fake_class",
        "programming_capacity",
        "snapshot_date",
        "offline",
        "access_unverified",
    }
    assert metadata["name"] == "fake_kingston"
    assert metadata["fake_class"] == "FakeKingston"
    assert metadata["programming_capacity"] == 156
    assert isinstance(metadata["snapshot_date"], str)
    assert metadata["offline"] is True
    assert metadata["access_unverified"] is True


@pytest.mark.parametrize(
    ("capacity", "policy_bits", "expected"),
    [(156, 1, 78), (156, 2, 51), (133, 1, 66), (133, 2, 44)],
)
def test_maximum_system_qubit_budgets(
    capacity: int, policy_bits: int, expected: int
) -> None:
    """Apply the 2*N and 3*N+1 width limits."""
    assert max_system_qubits(capacity, policy_bits) == expected


@pytest.mark.parametrize(
    ("capacity", "policy_bits"), [(0, 1), (-4, 2), (156, 0), (156, 3)]
)
def test_invalid_positive_capacity_or_policy_size_raises(
    capacity: int, policy_bits: int
) -> None:
    """Reject nonpositive capacity and unsupported policy widths."""
    with pytest.raises(ValueError):
        max_system_qubits(capacity, policy_bits)


@pytest.mark.parametrize("capacity,policy_bits", [(True, 1), (156, True), (156.0, 2)])
def test_budget_inputs_must_be_strict_integers(
    capacity: object, policy_bits: object
) -> None:
    """Reject bools and floats as integer capacities or policy widths."""
    with pytest.raises(TypeError):
        max_system_qubits(capacity, policy_bits)  # type: ignore[arg-type]
