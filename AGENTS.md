# QPU Resident RL project instructions

## Purpose and scope

Implement reproducible Qiskit demonstrations of an environment and learning
agent that train inside one circuit execution. Preserve the original tabular
Q-learning demonstration. The scalable extension trains local one- or two-bit
controllers on quantum entangler probes and assembles a many-qubit GHZ state.
The largest-target workflow uses a labelled offline 156-qubit IBM snapshot.
It does not establish personal Advocate entitlement or query live accounts.
The scope is
simulation, IBM-target compilation, and documented noise assessment. Do not submit
real QPU jobs without a later explicit user request.

The separate CartPole experiment uses a declared finite-grid physics map and a
96-qubit state-abstracted Q table in a 156-qubit circuit. Read
`docs/cartpole-contract.md` before changing it. The specialized basis simulator
may execute only statically audited gate circuits; it must never call an online
environment or learner. Keep independent Aer and reference validation. Preserve
timeouts and approximation limits, including missing accumulated cart travel.

## Structure and conventions

- Keep reusable Python code in `src/qpu_rl/`, the apples-to-apples benchmark suite
  in `benchmark/`, and tests in `tests/`.
- Keep experiment settings in `configs/`, explanations in `docs/`, and the project
  logo in `assets/`. Notebooks orchestrate package code.
- Use Python 3.12, Google-style docstrings, useful type hints, Ruff, and pytest.
- Use `uv sync` (plus `--group benchmark` when running JAX CPU benchmarks),
  `uv run pytest`, and `uv run ruff check .`. Use only uv for Python environment
  and dependency management. Commit intentional `uv.lock` changes.
- Use fixed simulator and transpiler seeds. Record package versions, target
  snapshots, settings, and output provenance in generated reports.
- Keep the v0.3 Torino evidence separate from the v0.4 largest-target evidence
  and the v0.5 `benchmark/` (`N=2–3`) JAX/Aer/`ibm_fez` evidence.
  The many-qubit CLI defaults to `largest`; legacy execution helpers default to
  `torino`. `--fit-target` applies only to offline snapshots. For future real
  execution, verify the backend and provide an explicit system size.
- Keep CartPole raw counts and shot logs under ignored `results/`. The compact
  archive is `docs/cartpole-summary.json`; reproduce it with the declared protocol
  in `configs/cartpole.json`. Preserve source-as-run hashes. Any post-run source
  formatting must have a verified identical Python AST and a recorded review.
- Keep `docs/plain-language-guide.md` consistent with actual results. The GPU
  comparison is structural; no matched GPU performance benchmark is implemented,
  though `benchmark/README.md` provides a matched JAX CPU vs. Aer vs. `ibm_fez`
  benchmark on small `N=2–3` GHZ circuits.
- Treat outputs as simulated quantities unless they came from real hardware
  (such as the `ibm_fez` job records in `benchmark/summary.json`). Do not claim
  hardware feasibility from ideal simulation alone.
- Keep generated experiment outputs under `results/`; do not commit large outputs.
  Commit small reviewed evidence summaries (`docs/*-summary.json`,
  `benchmark/summary.json`) and reproducible commands.
- No external dataset is required for this synthetic engineering validation task.
- Each important notebook must explain its inputs and assumptions and execute
  from a clean kernel. Inspect generated figures and equations before delivery.

## Device boundary

Environment state, action selection, learned policy state, and updates live in
qubit registers and gates. Python builds and submits circuits and analyzes final
results. No host reward feedback or host parameter update is allowed between
training steps. Resets and measurements are permitted device operations.

## Collaboration and Git

- Read `docs/contracts.md` before circuit work. Follow assigned file ownership.
- For the many-qubit extension, also read `docs/large-system-contract.md`.
- Preserve other workers' edits. Only the coordinator edits dependency files,
  integrates modules, creates commits, or pushes.
- Run relevant tests and static checks before coherent commits. Commit messages
  include the project semantic version. Do not rewrite history or force-push.
- Inspect status, branch, and remotes before a push. If no remote exists, finish
  local work and report that the repository destination is needed for a push.

## Validation and documentation

Use exhaustive component truth tables, an independent classical reference,
ideal and noisy simulation, target compilation, and a clean notebook execution.
Record skipped or failed checks. Keep README, contracts, and benchmark docs
consistent with the implementation. Use short, direct explanatory prose.
