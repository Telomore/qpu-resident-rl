"""Classical JAX CPU benchmark for the 1-bit fail-switch GHZ control task.

Runs ``S`` independent full training-and-evaluation trajectories in parallel
with ``jax.jit`` and ``jax.vmap`` on CPU. Implements the exact stochastic
Bell-probe reward kernel (``P(r=1 | CX) = 1``, ``P(r=1 | CZ) = 1/4``),
the 1-bit fail-switch update rule, and the exact GHZ fidelity projector law
(``P(all-zero | all edges correct) = 1``, else ``1/4``).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from benchmark.spec import (
    CONDITIONS,
    SEED,
    SHOTS,
    BenchmarkCondition,
    exact_reference,
    machine_metadata,
)
from qpu_rl.large_circuit import wilson_interval


@partial(jax.jit, static_argnums=(1, 2, 3))
def _run_batch_jax(
    key: jax.Array,
    episodes: int,
    learning_enabled: bool,
    shots: int,
    good_actions: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Execute ``shots`` independent learning-and-evaluation trajectories.

    Args:
        key: JAX PRNG key.
        episodes: Number of training probes per edge.
        learning_enabled: Whether to apply the fail-switch update rule.
        shots: Number of independent learners to run in parallel.
        good_actions: Binary array of shape ``(num_edges,)``.

    Returns:
        Tuple ``(ghz_success, final_policy)`` with shapes ``(shots,)`` and
        ``(shots, num_edges)``.
    """
    num_edges = good_actions.shape[0]
    shot_keys = jax.random.split(key, shots)

    def _single_learner(learner_key: jax.Array) -> tuple[jax.Array, jax.Array]:
        train_key, eval_key = jax.random.split(learner_key)
        policy = jnp.zeros((num_edges,), dtype=jnp.int32)

        if episodes > 0:
            train_u = jax.random.uniform(train_key, shape=(episodes, num_edges))

            def _episode_step(ep: int, curr_policy: jax.Array) -> jax.Array:
                is_correct = curr_policy == good_actions
                p_success = jnp.where(is_correct, 1.0, 0.25)
                reward = train_u[ep] < p_success
                if learning_enabled:
                    return jnp.where(reward, curr_policy, 1 - curr_policy)
                return curr_policy

            policy = jax.lax.fori_loop(0, episodes, _episode_step, policy)

        all_correct = jnp.all(policy == good_actions)
        p_ghz = jnp.where(all_correct, 1.0, 0.25)
        ghz_success = jax.random.uniform(eval_key) < p_ghz
        return ghz_success, policy

    return jax.vmap(_single_learner)(shot_keys)


def run_jax_condition(
    condition: BenchmarkCondition,
    *,
    shots: int = SHOTS,
    seed: int = SEED,
    warm_repeats: int = 25,
) -> dict[str, Any]:
    """Benchmark one condition on JAX CPU with separate cold and warm timing."""
    exp = condition.to_experiment()
    if exp.policy_bits != 1:
        raise ValueError("JAX benchmark currently implements policy_bits=1 only.")

    good_actions = jnp.asarray(exp.labels, dtype=jnp.int32)
    base_key = jax.random.PRNGKey(seed)

    # Cold run: includes XLA JIT compilation + first execution.
    t0 = time.perf_counter()
    ghz_success, final_policy = _run_batch_jax(
        base_key, exp.episodes, exp.learning_enabled, shots, good_actions
    )
    ghz_success.block_until_ready()
    final_policy.block_until_ready()
    cold_total_s = time.perf_counter() - t0

    # Primary metrics come strictly from the seeded first run (no cherry-picking).
    successes = int(jnp.sum(ghz_success))
    correct_mask = final_policy == good_actions[None, :]
    edge_fractions = [
        float(val) for val in jnp.mean(correct_mask, axis=0).tolist()
    ]
    all_correct_fraction = float(jnp.mean(jnp.all(correct_mask, axis=1)))

    # Warm runs: measure steady-state compiled execution latency.
    warm_times_s: list[float] = []
    for rep in range(warm_repeats):
        rep_key = jax.random.fold_in(base_key, rep + 1)
        tw0 = time.perf_counter()
        s_out, p_out = _run_batch_jax(
            rep_key, exp.episodes, exp.learning_enabled, shots, good_actions
        )
        s_out.block_until_ready()
        p_out.block_until_ready()
        warm_times_s.append(time.perf_counter() - tw0)

    warm_median_s = statistics.median(warm_times_s)
    warm_mean_s = statistics.mean(warm_times_s)
    jit_compile_est_s = max(0.0, cold_total_s - warm_median_s)

    ref = exact_reference(condition)
    return {
        "condition": condition.to_dict(),
        "shots": shots,
        "seed": seed,
        "exact_reference": ref,
        "metrics": {
            "observed_ghz_fidelity": successes / shots,
            "fidelity_wilson_95_percent_interval": wilson_interval(successes, shots),
            "global_target_projection_successes": successes,
            "mean_correct_edge_policy_fraction": sum(edge_fractions)
            / len(edge_fractions),
            "all_edge_policies_correct_fraction": all_correct_fraction,
            "edge_correct_policy_fractions": edge_fractions,
            "abs_error_vs_exact_fidelity": abs(
                successes / shots - ref["global_fidelity"]
            ),
        },
        "timing": {
            "cold_compile_and_first_run_s": cold_total_s,
            "estimated_jit_compile_s": jit_compile_est_s,
            "warm_repeats": warm_repeats,
            "warm_exec_median_s": warm_median_s,
            "warm_exec_mean_s": warm_mean_s,
            "warm_exec_min_s": min(warm_times_s),
            "warm_exec_max_s": max(warm_times_s),
            "warm_us_per_shot": (warm_median_s / shots) * 1e6,
            "warm_learners_per_second": shots / warm_median_s
            if warm_median_s > 0
            else float("inf"),
        },
    }


def run_all_jax(
    *, shots: int = SHOTS, seed: int = SEED, warm_repeats: int = 25
) -> dict[str, Any]:
    """Run all 7 benchmark conditions on JAX CPU."""
    cpu_devices = jax.devices("cpu")
    results = [
        run_jax_condition(
            cond, shots=shots, seed=seed, warm_repeats=warm_repeats
        )
        for cond in CONDITIONS
    ]
    return {
        "backend": "jax_cpu",
        "evidence_category": "classical_stochastic_simulation",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "jax_version": jax.__version__,
        "jax_default_backend": jax.default_backend(),
        "jax_devices": [str(dev) for dev in cpu_devices],
        "machine": machine_metadata(),
        "shots": shots,
        "seed": seed,
        "conditions": results,
    }


def main() -> None:
    """CLI entry point for the JAX CPU benchmark."""
    parser = argparse.ArgumentParser(description="Run JAX CPU benchmark suite.")
    parser.add_argument("--shots", type=int, default=SHOTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--warm-repeats", type=int, default=25)
    parser.add_argument(
        "--output", type=Path, default=Path("results/benchmark/jax_cpu.json")
    )
    args = parser.parse_args()

    payload = run_all_jax(
        shots=args.shots, seed=args.seed, warm_repeats=args.warm_repeats
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote JAX CPU results to {args.output}")
    for row in payload["conditions"]:
        cid = row["condition"]["condition_id"]
        fid = row["metrics"]["observed_ghz_fidelity"]
        ex = row["exact_reference"]["global_fidelity"]
        warm_ms = row["timing"]["warm_exec_median_s"] * 1e3
        cold_ms = row["timing"]["cold_compile_and_first_run_s"] * 1e3
        print(
            f"  {cid:14s} | F={fid:.4f} (exact {ex:.4f}) | "
            f"cold={cold_ms:7.2f} ms | warm={warm_ms:6.3f} ms "
            f"({row['timing']['warm_learners_per_second']:,.0f} learners/s)"
        )


if __name__ == "__main__":
    main()
