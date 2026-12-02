# QPU Resident RL

![Project logo](assets/logo.svg)

This project runs learning agents and their environments inside Qiskit circuits.
It includes an original tabular task, a many-qubit quantum-control workflow,
a separate finite-grid CartPole prototype, and a small-scale apples-to-apples
benchmark comparing classical JAX CPU, Qiskit Aer, and live IBM Quantum
hardware (`ibm_fez`). Learned memory, action selection, environment operations,
and updates execute on qubit registers. The host builds circuits and analyzes
final results.

Start with the [plain-language guide](docs/plain-language-guide.md). It explains
the learning loop and compares the circuit structure with a GPU system that keeps
the environment and agent in VRAM.
Use the [nomenclature and glossary](docs/nomenclature-and-glossary.md) to look up
symbols, units, abbreviations, and project terms.

## Real-hardware apples-to-apples benchmark (JAX CPU vs. Aer vs. ibm_fez)

The [benchmark suite](benchmark/README.md) compares the exact same 7-condition
compact one-bit fail-switch GHZ control workload (`policy_bits=1`, `N=2–3`,
`1,024` independent learners per condition, seed `1729`) across classical JAX CPU,
local Aer ideal and noisy `FakeFez` simulation, and live 156-qubit `ibm_fez`
hardware (`SamplerV2`, `XY4` dynamical decoupling, gate and measurement twirling):

![Apples-to-apples benchmark comparison](benchmark/benchmark_comparison.png)

- **Causal on-QPU learning verified:** `ibm_fez` GHZ fidelity rises from **0.2656**
  (`K=0`) to **0.7070** (`K=2`, **+0.4414**, 70.2% policy accuracy). At `K=4`,
  the trained circuit outperforms its depth-matched frozen control (**0.6377** vs.
  **0.3408**, **+0.2969**, 490 vs. 506 native depth).
- **Non-monotonic NISQ depth–learning trade-off:** Unlike the offline `FakeFez`
  noise model (`K=2`: 0.8594 → `K=4`: 0.8955), live `ibm_fez` peaks at `K=2`
  (79 CZ, 14 resets) and degrades at `K=4` (147 CZ, 26 resets); `N=3, K=2`
  (6 active qubits, 163 CZ, 27 resets) retains a **+0.1357** gain over baseline
  (**0.3545** vs. **0.2188**) but falls below `FakeFez` (0.7207).
- **Decomposed speed hierarchy:** Warm JAX CPU (**0.056–0.117 ms**) is
  **2,656×–5,524× faster** than pure `ibm_fez` circuit execution (**268.1–310.3 ms**;
  **2.027 s** total across 7 jobs, **21.00 s** billed QPU charge, **7.44–8.66 s**
  cloud wall time/job), while pure `ibm_fez` execution is **2.4×–3.2× faster**
  than local noisy `FakeFez` Aer CPU simulation (**712.0–904.6 ms**).
- **Scope boundary:** Confirms no classical speed or fidelity advantage on this
  small task and explains why deeper circuits in this repo (19-qubit tabular,
  156-qubit CartPole, `N=64–78` GHZ) remain simulator-only.

See [benchmark/README.md](benchmark/README.md) and
[benchmark/summary.json](benchmark/summary.json) for full tables, job IDs,
provenance, and reproduction commands.

## Separate resident CartPole experiment (v0.5.0)

This experiment stores a finite four-variable CartPole-like environment and a
state-conditioned Q learner in one 156-qubit circuit. All runtime transitions,
actions, rewards, and table updates are circuit operations. Python builds the
fixed program and analyzes its final output. There is no hybrid host optimizer
or online Python environment. Each shot trains a new independent learner.

The register budget is 96 Q-table qubits, 16 current/next-state qubits, four
action/reward/done qubits, and 40 shared workspace qubits. Primary runs use an
audited Qiskit gate simulator; independent Aer checks use the same circuit.
The original tabular and GHZ experiments remain separate.

```bash
uv run python -m qpu_rl.cartpole_cli --episodes 32 --horizon 6 --shots 4096 \
  --output results/cartpole/demo.json
uv run python -m qpu_rl.cartpole_cli --simulator aer --episodes 1 --horizon 2 \
  --shots 16 --output results/cartpole/aer-small.json
```

At 32 training episodes, 4,096 independent learners returned a mean 4.3726 points
out of six. The frozen control returned 4.2231. This is modest ideal-simulation
learning evidence. Five of eight held-out starting observations are never visited
during training (leaving their Q-table rows at zero), while the exact random
baseline is 4.2500 and the optimal 16-state policy ceiling is 6.0000. The
current coarse grid loses accumulated cart travel and does not represent track
exits. It is not a standard CartPole-v1 solution.
Short native IBM-target pilots completed. Full-length native compilation and
the calibration-noise pilot each timed out at 180 seconds. No real QPU job ran.

See the [report and reproduction commands](docs/cartpole.md),
[frozen contract](docs/cartpole-contract.md),
[reviewed evidence](docs/cartpole-summary.json), and
[separate notebook](notebooks/03_resident_cartpole.ipynb).

## How it works

![Resident training and evaluation workflow](assets/resident_workflow.png)

The blue area shows the operations encoded in one circuit. The agent selects
gate actions, the environment generates a quantum reward, and gates update the
agent's memory. Each shot follows a fixed training schedule, then prepares and
checks a GHZ state with learning disabled. Python reads the final measurements.
Aer currently simulates this circuit on a classical computer.

See the [visual walkthrough and Mermaid overview](docs/workflow.md) for each
stage, the qubit budget, and the code map. The copyable source is
[resident-workflow.mmd](docs/diagrams/resident-workflow.mmd). Recreate the visual
with `uv run python scripts/draw_workflow.py`.

## Largest IBM target workflow (v0.4.0)

The simulator now fits the environment and learned memory into a 156-qubit IBM
target. The offline `largest` alias selects the widest curated snapshot in the
locked SDK. It selects FakeKingston on a capacity tie. It does not query an
account or discover future systems. Explicit aliases include `kingston`,
`boston`, `aachen`, `fez`, `torino`, and `nighthawk`.

IBM's [public fleet](https://quantum.cloud.ibm.com/computers?system=&type=Heron)
lists 156 programmable qubits on its largest listed systems. The separate
physical-qubit count is not a circuit budget. The
[Advocate FAQ](https://www.ibm.com/downloads/documents/us-en/12f5a71116cdc15e) describes
tier-dependent compute access. Personal access to a 156-qubit QPU is unverified.
The simulation assumes that capacity and uses a historical local snapshot.

| Controller | Environment qubits | Learned memory qubits | Shared work | Total |
| --- | ---: | ---: | ---: | ---: |
| Compact one-bit fail-switch | 78 | 77 | 1 | 156 |
| Two-bit confidence | 51 | 100 | 3 | 154 |

Both trained circuits compiled to native IBM instructions and completed ideal
simulation with 64 independent full training runs. The compact model passed
64/64 GHZ target checks; its frozen initial policy passed 21/64. The confidence
model passed 55/64; its initial policy passed 14/64. These are simulated sample
rates with finite-shot uncertainty. The [target report](docs/advocate-target.md)
includes exact expectations, intervals, gate counts, and the archived evidence.
The trained circuits use 36,952 and 89,625 native CZ gates. Full noise and useful
hardware learning at these depths remain unvalidated.

```bash
uv run python -m qpu_rl.large_cli --fit-target --target-name largest \
  --policy-bits 1 --episodes 8 --shots 64 --target-ideal \
  --output results/advocate_target/compact78.json
uv run python -m qpu_rl.large_cli --fit-target --target-name largest \
  --policy-bits 2 --episodes 8 --shots 64 --target-ideal \
  --output results/advocate_target/confidence51.json
uv run python scripts/run_advocate_target.py --shots 64 --timeout 180
uv run python scripts/archive_advocate_results.py
```

`--fit-target` counts environment, learned memory, and shared work before building
the circuit. `--target-ideal` runs the native compiled circuit without hardware
noise. Neither option submits a real QPU job. Use an explicit system size for
the later live-backend adapter after checking access and target features.
The [extension notebook](notebooks/02_many_qubit_control.ipynb) reads both the
historical scaling summary and the new 156-qubit target summary.

## Many-qubit quantum-control extension (v0.3.0)

The new workflow grows both a physical quantum environment and learned policy
memory. It trains a separate controller for each neighboring-qubit connection.
Each controller receives a reward from an actual Bell-state verification circuit.
The learned controllers then assemble an N-qubit GHZ state. A final inverse-target
circuit measures global target fidelity, including phase coherence.

Training uses local calibration probes. Global GHZ assembly is the evaluation
task. This is a factorized finite-state policy, not a neural network or general
end-to-end many-body RL agent. No host reward feedback occurs during a shot.

Two learned models are available:

| Model | Persistent learned memory | Total circuit qubits | 64-qubit system |
| --- | ---: | ---: | ---: |
| Two-bit confidence per edge | 2(N−1) | 3N+1 | 193 total |
| Compact one-bit fail-switch per edge | N−1 | 2N | 128 total |

The compact model keeps its selected action after success and switches after
failure. The confidence model stores preference strength as well as action.
The compact model is not guaranteed to retain a correct action under noisy failed
probes. Neither model has been validated with full hardware noise at these sizes.

Run a many-qubit simulator experiment:

```bash
uv run python -m qpu_rl.large_cli --system-qubits 32 --episodes 8 --shots 128 \
  --output results/large/32-qubit.json
uv run python -m qpu_rl.large_cli --system-qubits 64 --policy-bits 1 \
  --episodes 8 --shots 64 --output results/large/64-compact.json
```

Add `--profile-ibm --target-name torino` for bundled FakeTorino resource assessment.
It checks capacity
before compilation. The default 64-system-qubit confidence model exceeds that
target's 133-qubit capacity. The compact model fits the raw qubit count; native
compilation used 130 active physical qubits, 29,325 CZ gates, and a 4.496 ms
instruction-duration lower bound. A later `--backend-name NAME`
selects the real IBM service through the shared execution adapter and submits a
real job. That live path was not used in this work.
Use `--target-ideal --target-name torino` to reproduce the historical IBM-target
compiled circuit in the simulator. It never submits a hardware job. The new CLI
default is the largest curated snapshot; shared helper APIs retain Torino defaults.

Reproduce the bounded ideal scaling suite:

```bash
uv run python scripts/run_large_scaling.py --shots 128 --large-shots 64 --timeout 180
uv run python scripts/run_large_scaling.py --shots 128 --large-shots 16 --timeout 180 --resume
uv run python -m qpu_rl.large_cli --system-qubits 64 --policy-bits 1 --episodes 8 \
  --shots 64 --output results/large_scaling/compact64.json
uv run python -m qpu_rl.large_cli --system-qubits 64 --policy-bits 1 --episodes 0 \
  --shots 64 --freeze-learning --output results/large_scaling/compact64-baseline.json
uv run python -m qpu_rl.large_cli --system-qubits 64 --policy-bits 1 --episodes 8 \
  --shots 64 --target-ideal --target-name torino \
  --output results/large_scaling/compact64-native.json
uv run python scripts/profile_large_targets.py
uv run python scripts/profile_large_targets.py --append-compact-64
uv run python scripts/archive_large_results.py
uv run python scripts/plot_large_scaling.py --output assets/large_scaling.png
```

The runner records failures and timeouts as well as completed runs. It supports
`--resume` to reuse completed conditions with matching seed and dependency
versions. A smaller 64-system shot count can be declared for a runtime-limited
retry. Successful shots are never selected after observing their outcomes.

Matrix-product-state simulation uses no forced bond-dimension cap and a numerical
truncation threshold of 1e-16. The task is structured and classically tractable.
These runs do not establish arbitrary many-body simulation or quantum advantage.
See [the many-qubit contract](docs/large-system-contract.md),
[the scaling report](docs/large-systems.md), and
[the extension notebook](notebooks/02_many_qubit_control.ipynb).

Execute the extension notebook from a fresh kernel:

```bash
uv run python scripts/execute_notebook.py notebooks/02_many_qubit_control.ipynb
```

## Original tabular demonstration

The implementation uses 19 circuit qubits. It implements a two-state, two-action
deterministic task, a four-entry two-bit Q table, exploration, terminal masking,
on-device Q updates, and frozen-policy evaluation. Every shot trains a new agent.
There is no host reward feedback between training steps.

This is a classical tabular learning rule implemented with quantum gates. It
establishes circuit placement. It does not establish a quantum speed advantage,
large-model training, or reliable learning on a real IBM processor.

See [the validation report](docs/validation.md),
[the exact contract](docs/contracts.md), and [the architecture](docs/architecture.md).

Use Python 3.12 and uv:

```bash
uv sync
uv sync --group benchmark   # optional: installs JAX CPU for benchmark/
uv run pytest
uv run ruff check .
```

The lockfile was resolved with Python 3.12.11, Qiskit 2.6.1, Aer 0.18.2, IBM
Runtime 0.51.0, and optional JAX 0.12.1 (CPU in the `benchmark` group). Use the
lockfile for the full dependency set. No Graphviz, PyMC, CUDA, or external
dataset is required. Aer and JAX run on the CPU in this project. After initial
sync, `uv run --no-sync ...` avoids redundant environment checks during offline
or local work.

## Run an experiment

Run a short complete training and evaluation circuit:

```bash
uv run python -m qpu_rl --episodes 2 --shots 128 --output results/demo.json
```

Run ideal learning and both ablations with the reviewed protocol:

```bash
uv run python scripts/run_validation.py --shots 512 --max-episodes 16 --skip-noise
```

This writes JSON evidence and a learning figure under `results/validation/`.
The suite tests the main learning curve and all four action-label assignments.
It can take several minutes. The complete pytest integration suite also takes
several minutes because each sampled shot executes the full gate network.

Run bounded reset/readout/memory sensitivities:

```bash
uv run python scripts/run_noise_assessment.py --shots 64 --timeout 150 --skip-full \
  --output results/noise-final
```

The `memory` noise profile sets gate depolarization to zero. It keeps reset and
readout errors. Its optional 1 microsecond exposure acts on table qubits once per
scheduled step. This is a declared sensitivity model, not full hardware noise.
Both sensitivity cases use the same optimization level. The sampled difference
between exposure settings is too uncertain to interpret as a causal effect.

## IBM target and later hardware transition

Compile and simulate the same algorithm against a bundled IBM target:

```bash
uv run python -m qpu_rl --backend fake-torino --episodes 4 --shots 32 \
  --output results/target_pilots/k4_ideal.json
```

Use `--profile-ibm` on an Aer experiment to add target resource estimates.
The bundled FakeTorino calibration is historical. The reports record its date,
properties hash, active width, instructions, and duration lower bound.

The full backend-noise attempt did not produce a result within the chosen
runtime budget. To retry it with an automatic per-condition deadline:

```bash
uv run python scripts/run_noise_assessment.py --backend fake-torino \
  --shots 32 --timeout 180 --output results/torino-noise
```

The CLI also implements a live-backend path. After a later decision to use QPU
time, configure credentials through IBM Runtime and run:

```bash
uv run python -m qpu_rl --backend ibm --backend-name YOUR_BACKEND \
  --episodes 4 --shots 32 --output results/hardware.json
```

This command submits a real hardware job. It was not run during this task.
The builder and learning algorithm stay the same; the adapter transpiles for
the selected target. Current calibration and feature checks remain necessary.
The live service path has only been exercised with a local backend substitute.

## Notebook workflow

Open `notebooks/01_resident_learning.ipynb` in the project environment:

```bash
uv run jupyter lab notebooks/01_resident_learning.ipynb
uv run python scripts/execute_notebook.py
uv run jupyter nbconvert --to html notebooks/01_resident_learning.ipynb \
  --output-dir results/notebook
```

The notebook reads the reviewed summary, recomputes exact expectations, and runs
a fresh small circuit. It states its inputs, units, seed, and limits. The full
suite command above regenerates the major sampled outputs. Do not edit outputs
manually. `scripts/create_notebook.py` recreates the notebook source and rendered
update equation; executing it clears old notebook outputs.

## Repository structure and generated artifacts

| Location | Content |
| --- | --- |
| `src/qpu_rl/` | Environment, independent reference, learner, composition, execution |
| `benchmark/` | Apples-to-apples JAX CPU, Aer, and `ibm_fez` benchmark suite, summary, and plot |
| `tests/` | Exhaustive component tests, benchmark checks, and integration checks |
| `scripts/` | Validation, bounded noise assessment, notebook creation/execution |
| `configs/validation.json` | Record of the executed protocol |
| `notebooks/` | Executable explanation and fresh simulation |
| `docs/` | Contracts, architecture, audit, reviewed evidence, and limitations |
| `assets/` | Project logo, rendered update equation, and reviewed figure |
| `results/` | Ignored generated raw reports and temporary experiment outputs |

No external data are acquired. Task constants and seeds define synthetic inputs.
The exact reference uses rational probabilities. Aer and JAX results are
simulated quantities. Target resources are estimates from a bundled snapshot.
Only the `ibm_fez` rows in `benchmark/summary.json` are real quantum-hardware
measurements. These categories must remain separate in reports.

Large generated outputs and credentials are ignored. Small reviewed summaries
are versioned in `docs/validation-summary.json`, `docs/large-summary.json`,
`docs/advocate-summary.json`, `docs/cartpole-summary.json`, and
`benchmark/summary.json`. The reports record skipped checks and which noise
assumptions were actually assessed.

## License

This project is licensed under the GNU General Public License v3.0 or later
(`GPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.
