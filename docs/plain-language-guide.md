# How this project works: a plain-language guide

Use the [nomenclature and glossary](nomenclature-and-glossary.md) to look up
symbols, units, abbreviations, and terms used in this guide and the reports.

## The main idea

The goal is to keep a learning agent and its practice environment together.
The agent should choose an action, see what happens, receive a reward, and change
what it has learned without asking Python to handle each individual step.

This is similar in structure to a well-designed GPU learning system that keeps
the environment and the agent in the GPU's own memory, called **VRAM**. The
shared idea is to keep repeated work close to the data.

Our implementation expresses that loop as a **Qiskit circuit**. A circuit is a
prepared sequence of operations on qubits. The tabular, large-scale GHZ, and
CartPole experiments described below run in classical simulators. **None of
those larger experiments have trained an agent on a real IBM quantum
processor.** Short versions were compiled to IBM's native operations and then
simulated. Separately, a small 4- to 6-qubit benchmark (`N=2–3` GHZ control) did
run on real `ibm_fez` hardware alongside a matched JAX CPU baseline; see
[the benchmark report](../benchmark/README.md). This distinction matters
throughout this guide.

![Structural comparison of GPU memory and resident quantum circuits](../assets/gpu_quantum_comparison.png)

## The CartPole task in everyday terms

Imagine balancing a stick upright on a small cart. The cart can push left or
right. The agent tries to keep the stick from falling. It must learn that a
push can help now and cause trouble later.

The environment tracks four things: the cart's position, its speed, the stick's
angle, and how fast that angle changes. Our separate CartPole experiment stores
each number using one of four representative values. After a simulated movement,
the result is rounded to one of those values.

This rounding makes the circuit small enough for the selected qubit budget.
It also makes the environment much less accurate. In particular, small cart
movements do not accumulate properly in the current grid. The cart does not
reach the ends of the track in this finite model. **This experiment tests a
short, coarse pole-balancing task. It does not solve the full CartPole benchmark.**

The standard CartPole environment permits up to 500 steps per episode. Our
default trial has six larger action intervals. Each interval holds a force for
five small physics updates. The maximum scheduled duration is 0.6 seconds in
the model. A failure can occur before an interval ends. The reported score is
therefore a point count, not an exact survival time in seconds.
[Gymnasium's CartPole description](https://gymnasium.farama.org/environments/classic_control/cart_pole/).

## What the agent remembers

The agent has a small table of scores, called a **Q table**. Each row describes
a coarse situation. Each situation has two scores: one for pushing left and
one for pushing right. A higher score means the agent currently expects that
choice to lead to more future reward.

The agent uses the signs of the four environment numbers to choose a row.
For example, it distinguishes a stick leaning left from one leaning right.
It does not retain every difference in angle or speed. This produces 16 kinds
of situation and 32 action scores.

Each score is a whole number from zero to seven. The 32 scores use 96 qubits.
In this experiment, those qubits store ordinary bit-valued information through
quantum operations. The agent is a small table-based controller. It is not a
large neural network.

The same scores contain only **12 bytes of information if packed as ordinary
classical bits**. This number is useful for perspective: a 96-qubit register is
not the equivalent of a large VRAM allocation for this particular model.

## What happens during one complete run

1. **Python prepares the instructions.** It declares the physics approximation,
   starting-state choices, training length, and learning rule. It converts the
   finite movement rules into gates. It builds the entire schedule before launch.
2. **The circuit creates a starting state.** Quantum coin operations choose
   among the declared starting values. The scores initially contain zeros.
3. **The agent chooses left or right.** During training it sometimes explores a
   random action. Otherwise it chooses a currently highest-scoring action.
4. **The environment advances.** Gates compute the next finite physical state,
   whether the stick has fallen, and a one-bit reward. An active interval gives
   one point, including the interval where failure occurs.
5. **The circuit changes one score.** The update considers the reward and the
   best score for the next situation. This connects an action to possible future
   reward. Python does not receive the reward to calculate this update.
6. **Training continues.** The environment resets between trials, but the scores
   remain. In the main trained condition, one agent completes 32 training trials.
7. **The circuit tests the agent.** It starts a fresh evaluation trial and uses
   the learned scores without changing them. Evaluation uses a different set of
   starting positions. These are held-out starting conditions, not a guarantee
   that every visited state is new. Because each starting sign combination maps
   to its own table row, five of the eight held-out starting observations are
   never visited during training and keep zeroed scores.
8. **Python reads the final results.** It calculates the score and checks the
   recorded movements. It also compares results with a separate reference model.
   These checks happen after training and do not guide that completed agent.

A **shot** is one independent complete run of this process. The next shot starts
with a new zero-valued table. Thus 4,096 shots mean 4,096 independently trained
agents. They do not mean one agent keeps learning across 4,096 separate jobs.

![The CartPole circuit and its host boundary](../assets/cartpole_workflow.png)

## What “all on the machine” means here

It means that the repeated action, environment, reward, and learning steps are
inside the submitted circuit. There is no Python `step` function deciding the
next state during training. There is no host optimizer changing the scores
between steps.

Python still prepares the program and reads the result. Physical quantum
computers also use classical control electronics to operate qubits. Keeping the
learning loop in a circuit does not remove those electronics. It removes the
need for a Python round trip for every learning step.

The project uses two ways to simulate the same circuit:

- **Aer** provides independent quantum-circuit checks. It also simulates short
  circuits after compilation to IBM's native operations.
- **The specialized Qiskit simulator** runs the larger ideal tests efficiently.
  It follows the circuit's individual bit-valued operations and checked coin
  operations. It never calls a CartPole environment or learning function at
  runtime. It rejects circuits with unsupported quantum interference.

Both simulators are classical software. The specialized simulator is useful
because this agent and finite physics model are mostly ordinary bit computation
written as gates. Its speed is not evidence that a real quantum processor would
train faster.

## How this compares with a GPU and VRAM

A GPU is a processor that performs many calculations in parallel. VRAM is the
memory attached to that processor. In the GPU design being compared here, the
environment state, agent parameters, and learning work remain in VRAM. GPU
programs advance the environment and update the agent using that memory.

JAX can compile compatible computations into programs for an accelerator. Its
array operations can execute on a GPU, and data placement determines where the
arrays reside. A device-local design must include the environment computation;
moving only the agent to a GPU does not move a separate Python environment.
[JAX compilation guide](https://docs.jax.dev/en/latest/jit-compilation.html),
[how to think in JAX](https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html).

| Part | GPU design with environment and agent in VRAM | This QPU circuit design |
| --- | --- | --- |
| Main storage | Arrays of ordinary numbers in VRAM | Qubit registers for state, scores, flags, and temporary work |
| Agent in this comparison | Could use the same table, or a larger neural network | Currently 32 small Q scores |
| Environment calculation | GPU instructions calculate the next state | Gates implement a fixed finite transition map |
| Learning update | GPU instructions update table values or model parameters | Gates overwrite the selected Q value |
| Precision | Chosen numeric types and implementation | Two bits per environment coordinate; three bits per score |
| Repetition | An accelerator program can keep the loop on the GPU | The current builder lays out all scheduled steps before launch |
| Python's role | Prepare, launch, inspect results, and manage longer runs | Prepare and submit the circuit, then inspect final results |
| Reset between independent tests | Software chooses which arrays to reset | This experiment resets the table for each shot |
| Main engineering concerns | Memory traffic, program efficiency, and parallelism | Qubit budget, gate count, routing, resets, and physical errors |
| What has been measured here | No matched **GPU** baseline was run (a matched **JAX CPU** baseline exists only for small `N=2–3` GHZ circuits in `benchmark/README.md`) | Ideal circuit simulations, short native-circuit pilots, and a small `N=2–3` live `ibm_fez` GHZ benchmark |

The structural similarity is real: both designs aim to keep repeated computation
beside the stored state. The storage and execution costs are very different.
We cannot transfer a VRAM size, neural-network capacity, or training speed claim
directly to a count of qubits.

## Does this remove the communication bottleneck?

The circuit removes the need to send each action, reward, and parameter update
through Python during one training run. A properly constructed GPU-resident
system can also avoid that repeated host traffic. JAX documents transfers
between host and devices and provides tools to detect unwanted transfers.
[JAX transfer guard](https://docs.jax.dev/en/latest/transfer_guard.html).

Less communication does not guarantee a faster overall system. The circuit may
need a very large number of physical gates to do work that a GPU can express
with ordinary arithmetic and memory operations. The quantum processor also has
noise and reset costs. A simulator's running time cannot settle that comparison.
IBM describes its backend-derived noise models as approximations to physical
errors; a successful ideal run is a different kind of evidence.
[IBM noise-model guide](https://quantum.cloud.ibm.com/docs/en/guides/build-noise-models).

For CartPole, our engineering assessment is that the current work demonstrates
where a learning loop can be placed. It provides no speed advantage over a GPU.
A fair performance test would need the same task, precision, agent, training
budget, and evaluation rules on both systems, with compilation, transfers,
execution, and sampling costs stated separately.

## What the current results say

The primary experiment ran 4,096 independent learners per condition. The
32-trial trained agents scored **4.373 points out of six** on average. A frozen
table control scored **4.223**. The paired difference was **0.149 points**, with
an approximate 95% interval from **0.104 to 0.195 points**. Five of the eight
held-out starting observations are never visited during training, so their table
rows remain `(0, 0)` and act randomly at step 0; this helps explain why the
32-trial gain over frozen is modest compared to the optimal 16-state
deterministic policy ceiling (**6.000**) and exact random baseline (**4.250**).
Training for fewer trials did not produce a clear rising curve in every condition.

The full test suite passed **345 tests**. The tests include independent physics
checks, gate behavior, whole recorded trajectories, learned memory, and simulator
agreement. The full-length IBM compilation and the calibration-noise pilot each
reached a 180-second deadline. Those timeouts do not provide hardware performance
or noise-robustness results. No physical quantum job was submitted.

The [experiment report](cartpole.md) contains the complete condition table.
The [machine-readable summary](cartpole-summary.json) contains settings,
intervals, resource information, provenance, and incomplete attempts.

## How the experiments in this repository relate

The original small experiment tests a two-state table-learning rule. The GHZ
experiment trains local gate controllers on quantum Bell probes and assembles
an entangled state. The separate CartPole experiment tests a changing finite
physics environment and state-conditioned Q learning. These tasks answer
different engineering questions. Their scores cannot be compared directly.

To extend CartPole further, we need a more accurate environment representation,
better state information for the controller, feasible full native compilation,
and a measured noise assessment. Real-hardware learning and any GPU comparison
come after those checks. The present code is a working, limited circuit prototype.

## Diagram source and further reading

The structural comparison's copyable source is
[gpu-quantum-comparison.mmd](diagrams/gpu-quantum-comparison.mmd).
The [CartPole notebook](../notebooks/03_resident_cartpole.ipynb) shows the model,
reviewed results, and a fresh small Aer check. The
[technical contract](cartpole-contract.md) records every important assumption.

The comparison describes a GPU architecture; it does not add a GPU
implementation or GPU benchmark to this repository. A separate small-scale
(`N=2–3` GHZ) **JAX CPU** vs. Aer vs. live `ibm_fez` benchmark is documented in
[the benchmark report](../benchmark/README.md). Source documentation was
checked on 2026-12-02.
