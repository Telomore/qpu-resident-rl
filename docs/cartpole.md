# Resident finite-grid CartPole experiment

Version 0.5.0. All outcomes are ideal simulated quantities unless a row
is explicitly marked as a noisy simulator pilot. No real QPU job was used.

## What this experiment does

One circuit contains the environment state, action selection, reward,
Q table, learning updates, and final evaluation. Python constructs the
finite physics map and unrolls the schedule before submission. It reads
results after execution. There is no online host environment or optimizer.

The environment has four two-bit coordinates. Gates implement the fixed
Euler CartPole transition map. An action holds a left/right force for
five 0.02-second substeps. Each active macro-step earns one point,
including the failure step. The horizon is six macro-steps. This is a
short, coarse approximation to CartPole, not the 500-step CartPole-v1 task.

The policy sees four coordinate sign bits. It has 16 abstract states,
two actions, and a three-bit Q value per state/action pair. Gates perform
epsilon-greedy selection and bootstrapped, saturating Q updates. Training
uses epsilon 1/2; evaluation uses greedy selection with uniform ties.
The table starts at zero for each independent shot and persists across
training episodes. The final scheduled training step ends its target.

| Register | Qubits |
| --- | ---: |
| Persistent learned Q table | 96 |
| Current and next environment state | 16 |
| Action, reward, and two terminal flags | 4 |
| Shared learner/environment workspace | 40 |
| Total | 156 |

![Resident CartPole workflow](../assets/cartpole_workflow.png)

The [contract](cartpole-contract.md) defines the grids, physics, rounding,
learning rule, time limit, and register cleanup. The copyable diagram is
[cartpole-workflow.mmd](diagrams/cartpole-workflow.mmd).

```mermaid
flowchart TD
    HOST["Python host before execution<br/>Declare finite model and fixed schedule"]
    BUILD["Compile the finite map and unroll<br/>all training and evaluation gates"]
    SUBMIT["Compile and submit one circuit batch"]
    HOST --> BUILD --> SUBMIT

    subgraph CIRCUIT["Inside one 156-qubit circuit: one shot is one independent learner"]
        direction TB
        INIT["Initialize 8-bit environment state<br/>and 96-bit Q table"]
        subgraph TRAIN["Fixed training schedule; all values are computational-basis data"]
            direction LR
            OBS["Read four coordinate MSBs<br/>to form one of 16 observations"]
            POLICY["Read both Q values<br/>and select left/right action"]
            PHYSICS["Apply action through finite<br/>five-substep physics gates"]
            REWARD["Physics gates set done and<br/>one-bit survival reward"]
            UPDATE["Update selected Q entry:<br/>terminal r; else min(7, r + max Q′)"]
            OBS --> POLICY --> PHYSICS --> REWARD --> UPDATE
            UPDATE -->|"Next predetermined step; keep Q memory"| OBS
        end
        subgraph EVALUATE["Held-out evaluation: learning disabled"]
            direction LR
            RESET["Reset environment only;<br/>keep learned Q table"]
            GREEDY["Choose greedy action;<br/>uniform ties"]
            EVALPHYSICS["Advance finite physics;<br/>compute reward and done"]
            LOG["Passively measure state, action,<br/>reward, and physical done"]
            QOUT["Measure learned Q table<br/>at the end"]
            RESET --> GREEDY --> EVALPHYSICS --> LOG
            LOG -->|"Next scheduled evaluation step"| GREEDY
            LOG -->|"Evaluation complete"| QOUT
        end
        INIT --> TRAIN
        TRAIN -->|"All scheduled episodes complete"| EVALUATE
    end

    SUBMIT --> CIRCUIT
    CIRCUIT --> POST["Python host after execution:<br/>analyze final counts and compare the independent reference"]

    %% Allocation: Q memory96 + environment16 + flags4 + workspace40 =156.
    %% Scope: coarse finite-grid CartPole-like task; no real QPU run.
```

## Primary simulator results

Every primary condition used 4,096 independent learners, seed 1729, and
the same six-step task. Training starts use negative central cart
position. Evaluation starts use positive central position. The other
three signs are independently random inside the circuit. Because the
16 central states map 1-to-1 to the 16 four-bit sign observations,
this split leaves 5 of 8 evaluation start observations ([1, 5, 7, 9, 15], 62.5%)
unreachable during training.

| Series | Training episodes | Mean return | 95% Hoeffding interval | Survived horizon |
| --- | ---: | ---: | --- | ---: |
| learning | 0 | 4.2886 | 4.1613–4.4159 | 0.2676 |
| learning | 4 | 4.2476 | 4.1202–4.3749 | 0.2920 |
| learning | 8 | 4.2568 | 4.1295–4.3842 | 0.3027 |
| learning | 16 | 4.3420 | 4.2147–4.4694 | 0.3230 |
| learning | 32 | 4.3726 | 4.2452–4.4999 | 0.3291 |
| frozen | 32 | 4.2231 | 4.0958–4.3505 | 0.2427 |

Return units are active macro-steps, including the failure step. These
pointwise Hoeffding bounds use bounded independent shot returns. They
are conservative and are not a simultaneous band. Normal-approximation
intervals are also retained in the machine-readable evidence.

The predeclared paired E=32 comparison gives a mean learned-minus-frozen
difference of **0.1494 points**,
with a normal-approximation 95% interval **0.1036–0.1952**.
The pairing uses identical initial/action coin streams and shot indices
in the ideal simulator. This is modest finite-model learning evidence.
It does not establish a general CartPole solution or hardware noise effect.

![Primary return curve and frozen control](../assets/cartpole_learning.png)

## Simulator and device boundary

Primary runs use a specialized Qiskit BackendV2 and BackendSamplerV2.
The backend interprets the submitted X, CX, CCX, SWAP, CSWAP, reset,
measurement, and audited Hadamard-coin instructions. It uses bit-packed
trajectories for those gates. It never calls a CartPole transition or
learner function at runtime. Each condition has one sampler submission.

A static audit restricts the backend to phase-free basis computation
with fresh coins that cannot interfere before discard. Unsupported
coherent circuits are rejected. This restriction makes this circuit
classically tractable. It is not a general quantum simulator or a speed
comparison with a GPU. Independent Aer checks execute the same circuit.

An independent classical reference is used after execution for validation.
It does not feed states, rewards, actions, or updated Q values to the
submitted circuit. The sampled and reference means are separate quantities.

## Aer and IBM snapshot assessment

| Series | Episodes | Horizon | Shots | Status | Mean return |
| --- | ---: | ---: | ---: | --- | ---: |
| aer_cross_check | 4 | 6 | 8 | completed | 4.8750 |
| target_ideal | 0 | 1 | 4 | completed | 1.0000 |
| target_ideal | 1 | 1 | 4 | completed | 1.0000 |
| target_noise | 1 | 1 | 4 | timeout | — |

Short native pilots use the offline FakeKingston snapshot with 156
programmable qubits. Their reports retain snapshot dates, property
hashes, native gates, and instruction-duration lower bounds. They are
ideal simulations of native circuits, not physical device outcomes.
The full E=32/H=6 native compilation status is **timeout**
within its declared 180-second budget.
The bounded calibration-noise pilot is reported even if it times out.
A timeout provides no fidelity, return, or robustness estimate.

## Approximation and hardware limits

The independent numerical implementation matches all 1,024 state/action/
done rows. Gate truth tables and sampled complete Q/trajectory laws are
checked separately. Agreement proves the declared finite implementation;
it does not prove fidelity to continuous dynamics.

The frozen grid has an important limitation: small cart travel is not
accumulated correctly. Only the two central position codes are reachable
from the declared starts, and none of the 512 active transition rows
exits the track. This task therefore tests short pole balance with
coarse cart/velocity state. Higher precision or residual accumulators are
needed for a faithful longer CartPole environment. Sign-only observation
and omission of remaining time also alias states. Q values saturate at
seven. No unrestricted convergence or continuous transfer claim is made.

Under this split, 5 of 8 held-out evaluation start
observations ([1, 5, 7, 9, 15]) are never visited during training, so
their tabular Q-rows remain (0, 0) and force uniform random
tie-breaking at step 0 on 62.5% of evaluation starts.
The exact random baseline on held-out starts is 4.2500, while an optimal
deterministic 16-state sign-aliased policy achieves 6.0000. Hard
overwrites (alpha=1) with final-step time-limit termination
(next_done=1 at step 5) also cap tabular learning even on visited rows.

Native depth and reset costs are substantial. Full noisy learning and
useful current-hardware execution remain unvalidated. The offline target
does not verify personal account entitlement. No real job was submitted.

## Reproduction and evidence

```bash
uv sync --locked
uv run python scripts/run_cartpole.py --group primary
uv run python scripts/run_cartpole.py --group aer --output results/cartpole_aer
uv run python scripts/run_cartpole.py --group target --output results/cartpole_target
uv run python scripts/run_cartpole.py --group noise --output results/cartpole_target --resume
uv run python scripts/profile_cartpole.py
uv run python scripts/archive_cartpole.py
uv run python scripts/plot_cartpole.py
uv run python scripts/create_cartpole_notebook.py
uv run ruff check --fix notebooks/03_resident_cartpole.ipynb
uv run ruff format notebooks/03_resident_cartpole.ipynb
uv run python scripts/execute_notebook.py notebooks/03_resident_cartpole.ipynb
```

The [protocol](../configs/cartpole.json) fixes the settings before
sampling. The [reviewed summary](cartpole-summary.json) retains all
condition statuses, compact statistics, comparison intervals, snapshot
resources, raw-file hashes, and source fingerprints. Large raw counts
and ordered shot logs stay under ignored `results/`. No external dataset
is required. Keep the original tabular and GHZ results separate.
