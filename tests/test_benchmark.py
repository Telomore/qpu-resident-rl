"""Deterministic unit tests for the apples-to-apples benchmark suite."""

from __future__ import annotations

import pytest

from benchmark.ibm_collector import build_ibm_condition_record
from benchmark.jax_runner import run_jax_condition
from benchmark.spec import CONDITIONS, CONDITIONS_BY_ID, exact_reference


def test_benchmark_has_seven_distinct_conditions() -> None:
    """Confirm the frozen 7-condition benchmark matrix."""
    assert len(CONDITIONS) == 7
    assert len(CONDITIONS_BY_ID) == 7
    assert CONDITIONS_BY_ID["n2_k4_frozen"].learning_enabled is False


def test_jax_cpu_matches_exact_reference_at_high_shots() -> None:
    """Verify JAX CPU Monte Carlo closely tracks exact rational expectations."""
    shots = 16384
    for condition in CONDITIONS:
        result = run_jax_condition(
            condition, shots=shots, seed=1729, warm_repeats=2
        )
        ref = exact_reference(condition)
        observed = result["metrics"]["observed_ghz_fidelity"]
        expected = ref["global_fidelity"]
        assert abs(observed - expected) < 0.02, (
            f"{condition.condition_id}: JAX {observed:.4f} vs exact {expected:.4f}"
        )
        assert (
            abs(
                result["metrics"]["mean_correct_edge_policy_fraction"]
                - ref["mean_edge_correct"]
            )
            < 0.02
        )


def test_jax_cpu_is_deterministic_for_fixed_seed() -> None:
    """Confirm repeated runs with identical seed produce identical outcomes."""
    cond = CONDITIONS_BY_ID["n3_k2"]
    first = run_jax_condition(cond, shots=1024, seed=42, warm_repeats=2)
    second = run_jax_condition(cond, shots=1024, seed=42, warm_repeats=2)
    assert first["metrics"] == second["metrics"]


def test_jax_cpu_frozen_control_never_learns() -> None:
    """Confirm frozen control keeps initial policy bit 0 for all shots."""
    cond = CONDITIONS_BY_ID["n2_k4_frozen"]
    res = run_jax_condition(cond, shots=2048, seed=7, warm_repeats=2)
    assert res["metrics"]["mean_correct_edge_policy_fraction"] == pytest.approx(0.0)
    assert res["metrics"]["all_edge_policies_correct_fraction"] == pytest.approx(0.0)


def test_ibm_collector_decodes_little_endian_counts() -> None:
    """Verify SamplerV2 counts decode system and policy registers accurately."""
    # For N=2, policy_bits=1: output register has 3 bits:
    # bits[0:2] = system (LSBs), bit[2] = policy (MSB). Good action for N=2 is 1.
    # Bitstring '100' => policy=1 (correct), system=00 (GHZ success).
    # Bitstring '011' => policy=0 (wrong), system=11 (GHZ fail).
    rec = build_ibm_condition_record(
        condition_id="n2_k4",
        job_id="test-job",
        backend_name="ibm_fez",
        raw_counts={"100": 768, "011": 256},
        submit_to_done_wall_s=10.0,
        qpu_usage_delta_s=2.0,
        error_mitigation={"dynamical_decoupling": True},
        circuit_sha256="abc",
    )
    assert rec["shots"] == 1024
    assert rec["metrics"]["observed_ghz_fidelity"] == pytest.approx(0.75)
    assert rec["metrics"]["mean_correct_edge_policy_fraction"] == pytest.approx(0.75)
    assert rec["timing"]["qpu_learners_per_second"] == pytest.approx(512.0)
