"""Review resident CartPole reports and archive compact, reproducible evidence."""

from __future__ import annotations

import ast
import hashlib
import json
import math
from collections import deque
from functools import cache
from pathlib import Path
from statistics import NormalDist, fmean, stdev
from typing import Any

from qpu_rl.cartpole_circuit import (
    CartPoleExperiment,
    decode_cartpole_count,
    summarize_cartpole_counts,
)
from qpu_rl.cartpole_environment import initial_state_codes, transition
from qpu_rl.cartpole_reference import (
    abstract_observation,
    continuous_macro_step,
    continuous_state_from_code,
    encode_state,
)
from qpu_rl.cartpole_reference import (
    transition as reference_transition,
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _score(bits: str, horizon: int) -> int:
    value = int(bits, 2)
    return sum((value >> (9 + 11 * step)) & 1 for step in range(horizon))


def _paired_effect(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the predeclared common-coin pairing, without selecting outcomes."""
    learned = next(
        row
        for row in rows
        if row["case"]["series"] == "learning" and row["case"]["episodes"] == 32
    )["result"]
    frozen = next(row for row in rows if row["case"]["series"] == "frozen")["result"]
    _require(learned["seed"] == frozen["seed"], "Pairing seeds disagree.")
    _require(
        learned["resources"]["operations"]["h"]
        == frozen["resources"]["operations"]["h"],
        "Coin schedules differ.",
    )
    _require(
        len(learned["shot_memory"]) == len(frozen["shot_memory"]),
        "Pairing requires equal shot counts.",
    )
    horizon = learned["config"]["horizon"]
    differences = [
        _score(left, horizon) - _score(right, horizon)
        for left, right in zip(
            learned["shot_memory"], frozen["shot_memory"], strict=True
        )
    ]
    mean = fmean(differences)
    standard_error = stdev(differences) / math.sqrt(len(differences))
    half_width = NormalDist().inv_cdf(0.975) * standard_error
    return {
        "paired_independent_learners": len(differences),
        "learned_minus_frozen_mean_return": mean,
        "standard_error": standard_error,
        "normal_approximate_95_percent_interval": [
            mean - half_width,
            mean + half_width,
        ],
        "method": "Predeclared common random numbers in ideal gate simulation.",
        "meaning": "Finite-model simulation comparison, not a hardware noise effect.",
    }


def _model_diagnostics() -> dict[str, Any]:
    """Expose coarse-grid limitations independently of circuit sampling."""
    mismatches = 0
    position_failures = 0
    angle_failures = 0
    max_errors = [0.0] * 4
    for state in range(256):
        codes = tuple((state >> (2 * i)) & 3 for i in range(4))
        for action in (0, 1):
            for done in (0, 1):
                next_codes, terminal, reward = reference_transition(
                    codes, bool(done), action
                )
                mismatches += transition(state, done, action) != (
                    encode_state(next_codes),
                    int(terminal),
                    reward,
                )
            endpoint, _ = continuous_macro_step(
                continuous_state_from_code(codes), action
            )
            position_failures += abs(endpoint[0]) > 2.4
            angle_failures += abs(endpoint[2]) > math.radians(12)
            next_codes, _, _ = reference_transition(codes, False, action)
            representative = continuous_state_from_code(next_codes)
            max_errors = [
                max(old, abs(real - rounded))
                for old, real, rounded in zip(
                    max_errors, endpoint, representative, strict=True
                )
            ]
    frontier = deque((*initial_state_codes("train"), *initial_state_codes("eval")))
    seen = set(frontier)
    while frontier:
        state = frontier.popleft()
        for action in (0, 1):
            following, done, _ = transition(state, 0, action)
            if following not in seen:
                seen.add(following)
                if not done:
                    frontier.append(following)
    train_starts = initial_state_codes("train")
    eval_starts = initial_state_codes("eval")
    obs_by_state = [
        abstract_observation(tuple((state >> (2 * i)) & 3 for i in range(4)))
        for state in range(256)
    ]
    train_obs = sorted({obs_by_state[state] for state in train_starts})
    eval_obs = sorted({obs_by_state[state] for state in eval_starts})
    reachable_obs: set[int] = set()
    step_frontier = set(train_starts)
    for _ in range(6):
        next_frontier: set[int] = set()
        for state in step_frontier:
            reachable_obs.add(obs_by_state[state])
            for action in (0, 1):
                following, done, _ = transition(state, 0, action)
                if not done:
                    next_frontier.add(following)
        step_frontier = next_frontier
    unreachable_eval_obs = sorted(set(eval_obs) - reachable_obs)
    trans_table = [(transition(s, 0, 0), transition(s, 0, 1)) for s in range(256)]

    @cache
    def random_eval_return(state: int, remaining: int) -> float:
        if remaining == 0:
            return 0.0
        total = 0.0
        for action in (0, 1):
            following, done, reward = trans_table[state][action]
            total += 0.5 * (
                reward + (0.0 if done else random_eval_return(following, remaining - 1))
            )
        return total

    exact_random_eval_return = sum(
        random_eval_return(state, 6) for state in eval_starts
    ) / len(eval_starts)
    optimal_16_state_return = 0.0
    for policy in range(1 << 16):
        total_return = 0
        for start in eval_starts:
            state = start
            for _ in range(6):
                action = (policy >> obs_by_state[state]) & 1
                following, done, reward = trans_table[state][action]
                total_return += reward
                state = following
                if done:
                    break
        average_return = total_return / len(eval_starts)
        if average_return > optimal_16_state_return:
            optimal_16_state_return = average_return
    return {
        "independent_transition_rows_checked": 1024,
        "mismatches": mismatches,
        "full_grid_active_state_action_rows": 512,
        "position_failure_rows": position_failures,
        "angle_failure_rows": angle_failures,
        "reachable_encoded_states_from_declared_starts": len(seen),
        "reachable_cart_position_codes": sorted({state & 3 for state in seen}),
        "train_start_observations": train_obs,
        "eval_start_observations": eval_obs,
        "training_reachable_observations_h6": sorted(reachable_obs),
        "eval_start_observations_unreachable_in_training": unreachable_eval_obs,
        "unreachable_eval_start_observation_fraction": (
            len(unreachable_eval_obs) / len(eval_obs)
        ),
        "exact_random_policy_eval_return_h6": exact_random_eval_return,
        "optimal_16_state_deterministic_eval_return_h6": optimal_16_state_return,
        "max_one_macrostep_quantization_error": {
            "x_m": max_errors[0],
            "x_dot_m_per_s": max_errors[1],
            "theta_rad": max_errors[2],
            "theta_dot_rad_per_s": max_errors[3],
        },
        "interpretation": (
            "Deterministic approximation diagnostics; not empirical data."
        ),
    }


def _write_report(report: dict[str, Any]) -> None:
    """Generate a readable report from the reviewed measurements and settings."""
    paired = report["paired_comparison"]
    low, high = paired["normal_approximate_95_percent_interval"]
    diag = report["model_diagnostics"]
    unreachable = diag["eval_start_observations_unreachable_in_training"]
    unreachable_pct = 100.0 * diag["unreachable_eval_start_observation_fraction"]
    lines = [
        "# Resident finite-grid CartPole experiment",
        "",
        "Version 0.5.0. All outcomes are ideal simulated quantities unless a row",
        "is explicitly marked as a noisy simulator pilot. No real QPU job was used.",
        "",
        "## What this experiment does",
        "",
        "One circuit contains the environment state, action selection, reward,",
        "Q table, learning updates, and final evaluation. Python constructs the",
        "finite physics map and unrolls the schedule before submission. It reads",
        "results after execution. There is no online host environment or optimizer.",
        "",
        "The environment has four two-bit coordinates. Gates implement the fixed",
        "Euler CartPole transition map. An action holds a left/right force for",
        "five 0.02-second substeps. Each active macro-step earns one point,",
        "including the failure step. The horizon is six macro-steps. This is a",
        "short, coarse approximation to CartPole, not the 500-step CartPole-v1 task.",
        "",
        "The policy sees four coordinate sign bits. It has 16 abstract states,",
        "two actions, and a three-bit Q value per state/action pair. Gates perform",
        "epsilon-greedy selection and bootstrapped, saturating Q updates. Training",
        "uses epsilon 1/2; evaluation uses greedy selection with uniform ties.",
        "The table starts at zero for each independent shot and persists across",
        "training episodes. The final scheduled training step ends its target.",
        "",
        "| Register | Qubits |",
        "| --- | ---: |",
        "| Persistent learned Q table | 96 |",
        "| Current and next environment state | 16 |",
        "| Action, reward, and two terminal flags | 4 |",
        "| Shared learner/environment workspace | 40 |",
        "| Total | 156 |",
        "",
        "![Resident CartPole workflow](../assets/cartpole_workflow.png)",
        "",
        "The [contract](cartpole-contract.md) defines the grids, physics, rounding,",
        "learning rule, time limit, and register cleanup. The copyable diagram is",
        "[cartpole-workflow.mmd](diagrams/cartpole-workflow.mmd).",
        "",
        "```mermaid",
        Path("docs/diagrams/cartpole-workflow.mmd").read_text().rstrip(),
        "```",
        "",
        "## Primary simulator results",
        "",
        "Every primary condition used 4,096 independent learners, seed 1729, and",
        "the same six-step task. Training starts use negative central cart",
        "position. Evaluation starts use positive central position. The other",
        "three signs are independently random inside the circuit. Because the",
        "16 central states map 1-to-1 to the 16 four-bit sign observations,",
        "this split leaves "
        f"{len(unreachable)} of {len(diag['eval_start_observations'])} "
        f"evaluation start observations ({unreachable}, {unreachable_pct:.1f}%)",
        "unreachable during training.",
        "",
        "| Series | Training episodes | Mean return | 95% Hoeffding interval | "
        "Survived horizon |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for row in report["conditions"]:
        if row["case"]["series"] not in ("learning", "frozen"):
            continue
        if row["status"] != "completed":
            lines.append(
                f"| {row['case']['series']} | {row['case']['episodes']} | "
                f"{row['status']} | — | — |"
            )
            continue
        summary = row["result"]["summary"]
        interval = summary["mean_return_95_percent_hoeffding_interval"]
        lines.append(
            f"| {row['case']['series']} | {row['case']['episodes']} | "
            f"{summary['mean_evaluation_return']:.4f} | "
            f"{interval[0]:.4f}–{interval[1]:.4f} | "
            f"{summary['survived_horizon_fraction']:.4f} |"
        )
    lines.extend(
        [
            "",
            "Return units are active macro-steps, including the failure step. These",
            "pointwise Hoeffding bounds use bounded independent shot returns. They",
            "are conservative and are not a simultaneous band. Normal-approximation",
            "intervals are also retained in the machine-readable evidence.",
            "",
            "The predeclared paired E=32 comparison gives a mean learned-minus-frozen",
            "difference of "
            f"**{paired['learned_minus_frozen_mean_return']:.4f} points**,",
            f"with a normal-approximation 95% interval **{low:.4f}–{high:.4f}**.",
            "The pairing uses identical initial/action coin streams and shot indices",
            "in the ideal simulator. This is modest finite-model learning evidence.",
            "It does not establish a general CartPole solution or "
            "hardware noise effect.",
            "",
            "![Primary return curve and frozen control]"
            "(../assets/cartpole_learning.png)",
            "",
            "## Simulator and device boundary",
            "",
            "Primary runs use a specialized Qiskit BackendV2 and BackendSamplerV2.",
            "The backend interprets the submitted X, CX, CCX, SWAP, CSWAP, reset,",
            "measurement, and audited Hadamard-coin instructions. It uses bit-packed",
            "trajectories for those gates. It never calls a CartPole transition or",
            "learner function at runtime. Each condition has one sampler submission.",
            "",
            "A static audit restricts the backend to phase-free basis computation",
            "with fresh coins that cannot interfere before discard. Unsupported",
            "coherent circuits are rejected. This restriction makes this circuit",
            "classically tractable. It is not a general quantum simulator or a speed",
            "comparison with a GPU. Independent Aer checks execute the same circuit.",
            "",
            "An independent classical reference is used after execution "
            "for validation.",
            "It does not feed states, rewards, actions, or updated Q values to the",
            "submitted circuit. The sampled and reference means are "
            "separate quantities.",
            "",
            "## Aer and IBM snapshot assessment",
            "",
            "| Series | Episodes | Horizon | Shots | Status | Mean return |",
            "| --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for row in report["conditions"]:
        case = row["case"]
        if case["series"] in ("learning", "frozen"):
            continue
        mean = (
            f"{row['result']['summary']['mean_evaluation_return']:.4f}"
            if row["status"] == "completed"
            else "—"
        )
        lines.append(
            f"| {case['series']} | {case['episodes']} | {case['horizon']} | "
            f"{row['shots']} | {row['status']} | {mean} |"
        )
    profile = report.get("full_native_profile", {})
    lines.extend(
        [
            "",
            "Short native pilots use the offline FakeKingston snapshot with 156",
            "programmable qubits. Their reports retain snapshot dates, property",
            "hashes, native gates, and instruction-duration lower bounds. They are",
            "ideal simulations of native circuits, not physical device outcomes.",
            "The full E=32/H=6 native compilation status is "
            f"**{profile.get('status', 'not recorded')}**",
            f"within its declared {profile.get('timeout_seconds', 'unspecified')}"
            "-second budget.",
            "The bounded calibration-noise pilot is reported even if it times out.",
            "A timeout provides no fidelity, return, or robustness estimate.",
            "",
            "## Approximation and hardware limits",
            "",
            "The independent numerical implementation matches all 1,024 state/action/",
            "done rows. Gate truth tables and sampled complete Q/trajectory laws are",
            "checked separately. Agreement proves the declared finite implementation;",
            "it does not prove fidelity to continuous dynamics.",
            "",
            "The frozen grid has an important limitation: small cart travel is not",
            "accumulated correctly. Only the two central position codes are reachable",
            "from the declared starts, and none of the 512 active transition rows",
            "exits the track. This task therefore tests short pole balance with",
            "coarse cart/velocity state. Higher precision or residual accumulators are",
            "needed for a faithful longer CartPole environment. Sign-only observation",
            "and omission of remaining time also alias states. Q values saturate at",
            "seven. No unrestricted convergence or continuous transfer claim is made.",
            "",
            f"Under this split, {len(unreachable)} of "
            f"{len(diag['eval_start_observations'])} held-out evaluation start",
            f"observations ({unreachable}) are never visited during training, so",
            "their tabular Q-rows remain (0, 0) and force uniform random",
            f"tie-breaking at step 0 on {unreachable_pct:.1f}% of evaluation starts.",
            "The exact random baseline on held-out starts is "
            f"{diag['exact_random_policy_eval_return_h6']:.4f}, while an optimal",
            "deterministic 16-state sign-aliased policy achieves "
            f"{diag['optimal_16_state_deterministic_eval_return_h6']:.4f}. Hard",
            "overwrites (alpha=1) with final-step time-limit termination",
            "(next_done=1 at step 5) also cap tabular learning even on visited rows.",
            "",
            "Native depth and reset costs are substantial. Full noisy learning and",
            "useful current-hardware execution remain unvalidated. The offline target",
            "does not verify personal account entitlement. No real job was submitted.",
            "",
            "## Reproduction and evidence",
            "",
            "```bash",
            "uv sync --locked",
            "uv run python scripts/run_cartpole.py --group primary",
            "uv run python scripts/run_cartpole.py --group aer "
            "--output results/cartpole_aer",
            "uv run python scripts/run_cartpole.py --group target "
            "--output results/cartpole_target",
            "uv run python scripts/run_cartpole.py --group noise "
            "--output results/cartpole_target --resume",
            "uv run python scripts/profile_cartpole.py",
            "uv run python scripts/archive_cartpole.py",
            "uv run python scripts/plot_cartpole.py",
            "uv run python scripts/create_cartpole_notebook.py",
            "uv run ruff check --fix notebooks/03_resident_cartpole.ipynb",
            "uv run ruff format notebooks/03_resident_cartpole.ipynb",
            "uv run python scripts/execute_notebook.py "
            "notebooks/03_resident_cartpole.ipynb",
            "```",
            "",
            "The [protocol](../configs/cartpole.json) fixes the settings before",
            "sampling. The [reviewed summary](cartpole-summary.json) retains all",
            "condition statuses, compact statistics, comparison intervals, snapshot",
            "resources, raw-file hashes, and source fingerprints. Large raw counts",
            "and ordered shot logs stay under ignored `results/`. No external dataset",
            "is required. Keep the original tabular and GHZ results separate.",
        ]
    )
    Path("docs/cartpole.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    """Validate raw reports and retain only reviewed summaries in Git."""
    raw_rows = []
    inputs = []
    report: dict[str, Any] = {}
    for directory in ("cartpole", "cartpole_aer", "cartpole_target"):
        path = Path("results") / directory / "report.json"
        if not path.exists():
            continue
        raw = json.loads(path.read_text())
        if not report:
            report = {
                key: raw[key]
                for key in (
                    "created_at_utc",
                    "protocol",
                    "model",
                    "versions",
                    "source_sha256",
                )
            }
        _require(
            raw["source_sha256"] == report["source_sha256"],
            "Circuit versions differ between groups.",
        )
        raw_rows.extend(raw["conditions"])
        inputs.append(
            {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    _require(bool(raw_rows), "No resident CartPole run reports are available.")
    reviewed = []
    for row in raw_rows:
        saved = {key: value for key, value in row.items() if key != "result"}
        if row["status"] != "completed":
            reviewed.append(saved)
            continue
        result = row["result"]
        config = CartPoleExperiment(**result["config"])
        _require(
            sum(result["counts"].values()) == row["shots"], "Shot total disagrees."
        )
        _require(
            summarize_cartpole_counts(result["counts"], config) == result["summary"],
            "Stored count decoding is inconsistent.",
        )
        _require(
            result["sampler_submissions"] == 1
            and result["host_training_feedback_calls"] == 0,
            "The resident execution boundary was not met.",
        )
        _require(
            result["boundary"]["logical_qubits"] == 156, "Unexpected logical width."
        )
        _require(
            all(len(bits) == config.output_bits for bits in result["counts"]),
            "Output register width is wrong.",
        )
        if row["case"]["series"] != "target_noise":
            _require(
                all(
                    result["post_execution_checks"][key] == 1
                    for key in (
                        "independent_trajectory_agreement",
                        "evaluation_policy_agreement",
                    )
                ),
                "Ideal trajectory or policy check failed.",
            )
        if "basis_audit" in result:
            _require(
                result["basis_audit"]["passed"], "Restricted simulator audit failed."
            )
        saved["raw_result_sha256"] = hashlib.sha256(
            Path(row["raw_file"]).read_bytes()
        ).hexdigest()
        keep = (
            "config",
            "resources",
            "post_execution_checks",
            "execution_seconds",
            "compile_seconds",
            "sampler_submissions",
            "host_training_feedback_calls",
            "simulator",
            "simulator_method",
            "basis_audit",
            "target",
            "noise_enabled",
            "noise_model",
            "boundary",
            "seed",
            "rng_policy",
        )
        saved["result"] = {key: result[key] for key in keep if key in result}
        saved["result"]["summary"] = {
            key: value for key, value in result["summary"].items() if key != "q_counts"
        }
        example_key = min(result["counts"])
        saved["illustrative_trajectory"] = decode_cartpole_count(example_key, config)
        saved["illustration_selection"] = (
            "Lexicographically first count key; not selected for performance."
        )
        if "reference" in saved:
            saved["reference"]["mean_evaluation_return"] = saved["reference"][
                "summary"
            ]["total_reward_per_episode"]["mean"]
        reviewed.append(saved)
    report["conditions"] = reviewed
    report["paired_comparison"] = _paired_effect(raw_rows)
    report["model_diagnostics"] = _model_diagnostics()
    _require(
        report["model_diagnostics"]["mismatches"] == 0, "Physics reference mismatch."
    )
    report["raw_report_inputs"] = inputs
    source_review = {}
    for source, original_hash in report["source_sha256"].items():
        current = Path(source)
        current_hash = hashlib.sha256(current.read_bytes()).hexdigest()
        if current_hash == original_hash:
            continue
        snapshot = Path("results/cartpole/source_as_run") / current.name
        _require(snapshot.exists(), f"Missing as-run source snapshot: {source}")
        _require(
            hashlib.sha256(snapshot.read_bytes()).hexdigest() == original_hash,
            "The as-run source snapshot hash differs from the execution record.",
        )
        before = ast.dump(ast.parse(snapshot.read_text()))
        after = ast.dump(ast.parse(current.read_text()))
        _require(
            before == after, f"Algorithm changed after recorded execution: {source}"
        )
        source_review[source] = {
            "current_sha256": current_hash,
            "as_run_sha256": original_hash,
            "identical_python_ast": True,
            "note": "Ruff formatting after execution; the Python AST is identical.",
        }
    report["post_run_format_review"] = source_review
    profile = Path("results/cartpole_target/full-profile.json")
    if profile.exists():
        report["full_native_profile"] = json.loads(profile.read_text())
    report["hardware_jobs_submitted"] = 0
    report["limitations"] = [
        "Six held-force steps and a coarse nonuniform grid; "
        "not standard CartPole-v1 solved.",
        "The declared grid does not accumulate small cart travel correctly; "
        "position exits are not represented by the current transition map.",
        "The policy observes coordinate signs and omits remaining time; "
        "state aliasing and finite Q saturation limit learning.",
        "Five of eight held-out evaluation start observations ([1, 5, 7, 9, 15]) "
        "are never visited during training, leaving their tabular Q-rows "
        "permanently at (0, 0).",
        "Primary evidence uses an audited specialized Qiskit gate simulator, "
        "with small independent Aer checks; "
        "no general coherent quantum simulation claim.",
        "Native ideal and noisy pilots are short. No full-length noisy "
        "hardware learning or speed advantage is established.",
        "Account entitlement and live calibration are unverified. "
        "No physical QPU job was submitted.",
    ]
    Path("docs/cartpole-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_report(report)
    print(
        "Archived completed and incomplete CartPole conditions with consistency checks."
    )
    print(json.dumps(report["paired_comparison"], indent=2))


if __name__ == "__main__":
    main()
