# Resident CartPole experiment contract

## Scope and device boundary

Implement a separate finite-precision CartPole-like control experiment. Preserve
the original tabular and GHZ experiments. The environment represents cart
position, cart velocity, pole angle, and pole angular velocity with two bits
per coordinate. A declared numerical CartPole model defines the finite transition
map. This is an approximation to the continuous Gymnasium task, not a claim
that standard 500-step CartPole-v1 is solved.

All state transitions, actions, rewards, termination flags, Q values, and updates
reside in registers and gates. Python may precompute the finite transition map
and compile that map into gates before submission. It must not compute transitions
from returned runtime states, inspect rewards, or update policy during a shot.
No Python callback, state-setting simulator instruction, or host optimizer is
permitted in training. Each shot trains an independent learner from zero Q.
No real IBM jobs are authorized. Use Aer first and offline target compilation.

## Environment representation

Bits are least significant first. Coordinate order is cart position, cart
velocity, pole angle, and pole angular velocity. Each coordinate occupies two
adjacent bits. Each coordinate is an ordered four-value grid. The transition
uses standard CartPole Euler equations with explicitly recorded constants,
action-hold interval, rounding, clipping, and failure thresholds. The final
grid and all constants must be documented with the implementation.

Frozen coordinate grids, in index order zero through three:

| Coordinate | Centers | Unit |
| --- | --- | --- |
| Cart position | -2.0, -0.05, 0.05, 2.0 | m |
| Cart velocity | -1.4, -0.1, 0.1, 1.4 | m/s |
| Pole angle | -0.18, -0.005, 0.005, 0.18 | rad |
| Pole angular velocity | -1.0, -0.025, 0.025, 1.0 | rad/s |

Quantize to the nearest center; break exact ties toward the lower index. The
chosen action applies a force of -10 N or +10 N for five Euler substeps of
0.02 seconds each. Use gravity 9.8 m/s², cart mass 1 kg, pole mass 0.1 kg, and
pole half-length 0.5 m. The angular acceleration denominator contains the squared
cosine term from the standard CartPole equations. Stop at the first substep
where absolute position exceeds 2.4 m or absolute angle exceeds 12 degrees.
Quantize the endpoint. These are coarse, nonuniform grids; fidelity to continuous
dynamics must be assessed separately. They do not preserve every small motion.

Default training initial states fix cart-position index to one; the other three
coordinate indices are independently uniform over one and two. This gives eight
training starts. Held-out evaluation initial states fix position index to two
and use the same uniform choices for the other coordinates. This gives eight
evaluation starts. Held-out describes initial states, not states that cannot be
visited during training. Because the 16 central states map 1-to-1 to the 16
four-bit sign observations, fixing `x` index 1 in training and `x` index 2 in
evaluation leaves five of the eight evaluation start observations (`1, 5, 7, 9,
15`) unreachable during training under this finite map. Fixed integer starts may
be used for deterministic integration checks. Random starts are prepared and
dephased inside the circuit.

Action zero pushes left; action one pushes right. A transition from an active
state earns one point, including a failure transition. An already terminal
state is absorbing, earns zero, and retains its encoded state. The gate oracle
preserves state/action/done inputs and XORs the next-state, next-done, and reward
outputs. These outputs start at zero in composition. Shared work is cleaned or
reset without resetting live inputs or persistent learned Q memory.

The finite map must be checked exhaustively over 256 states, two actions, and
both done values. Independent continuous integration/quantization checks must
not call the circuit environment's transition function.

## Learner

The learner observes the most significant bit of each coordinate. Current-state
bits at indices 1,3,5,7 form a four-bit observation, in that order. It has 16
abstract observations and two actions. This aliases some environment states.
It is state-abstracted Q-learning, so convergence guarantees for a fully observed
Markov task are not assumed.

Each Q value is an unsigned three-bit integer, range zero to seven. The 32
entries occupy 96 persistent qubits. Entry `2*observation+action` occupies three
consecutive bits, least significant first. Initialize all entries to zero.

Training chooses a uniform action with probability one half and otherwise
chooses a largest-valued action. Break ties uniformly. Evaluation uses greedy
selection and uniform ties. Discard policy random coins correctly to match the
independent reference. Terminal-masked action output remains zero.

For active transitions, replace only the selected Q entry. If next_done is one,
the target equals reward. Otherwise the target is reward plus the larger next
observation Q value, saturated at seven. This uses learning rate and discount
one, plus explicit finite-precision saturation. An old_done mask prevents any
update after termination. Frozen learning leaves the entire table unchanged.

Use a default horizon of six scheduled steps. At the final training step, set
next_done to one for the finite-horizon update. This is a fixed precompiled time
limit, not host feedback. Record time-limit termination separately from physical
failure in evaluation. Horizon, training episode count, start-state schedules,
and random seeds are declared before sampling. Do not postselect successful runs.

## Registers and composition

| Register | Qubits |
| --- | ---: |
| Q table | 96 |
| Current environment state | 8 |
| Next environment state | 8 |
| Current and next done flags | 2 |
| Action and reward | 2 |
| Shared learner/environment workspace | 40 |
| Total logical width | 156 |

The four observation bits are views of existing state bits, not extra registers.
The environment and learner use shared workspace sequentially. The learner
workspace is reset at entry/exit. Preserve Q across episode resets. Discard old
state and transfer next state after the update. Reset action/reward/next buffers
before reuse. Unroll the entire training/evaluation schedule before execution.

During evaluation, learning is disabled. Passive per-step measurements may record
state, action, reward, and physical done before buffer reuse. They must not
control gates or host code. Measure the learned Q table at the end. All output
analysis occurs after the single Sampler result returns.

## Ownership and interfaces

- Environment worker: `src/qpu_rl/cartpole_environment.py` and its tests. Export
  `transition(state, done, action)` and `append_transition(circuit, state[8],
  done, action, next_state[8], next_done, reward, scratch)` with the frozen model.
  Scratch is a sequentially shared qubit sequence of length at least the declared
  environment requirement, drawn from the 40-qubit shared workspace.
- Learner worker: `src/qpu_rl/cartpole_learner.py` and its tests. Export
  `CartPoleLearnerWorkspace` for 40 qubits, `append_policy(...)`, and
  `append_update(...)`, matching the register contract above.
- Reference worker: `src/qpu_rl/cartpole_reference.py` and its tests. Independently
  implement numerical transitions, abstract observations, policy probabilities,
  Q updates, and seeded or exact-small training/evaluation summaries. Do not
  import environment transitions, circuit gates, or learner update functions.
- Coordinator: circuit composition, execution/CLI, protocols, reports, notebook,
  visuals, dependency/version files, documentation, integration checks, and Git.

## Required evidence and limits

Check truth tables, terminal and time-limit masking, memory persistence, lookup
cleanup, learning ablation, full trajectory decoding, and independent numerical
agreement. Compare trained and frozen policies on declared held-out starts.
Report confidence intervals and every timeout or failed condition. Improving
return is an empirical question; do not assume it from circuit correctness.

Compile compatible conditions to the selected 156-qubit offline snapshot.
Distinguish logical width, active physical width, instruction compatibility,
gate count, and duration lower bound. Native compilation and ideal simulation
do not establish practical performance on noisy hardware. A bounded noise
assessment may remain incomplete; retain and explain that result.

Source model: [Gymnasium CartPole implementation](https://github.com/Farama-Foundation/Gymnasium/blob/main/gymnasium/envs/classic_control/cartpole.py),
reviewed 2026-11-05. This project implements the declared equations and grid;
it does not require a live Gymnasium environment during training.
