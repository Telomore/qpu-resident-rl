# Nomenclature and glossary

This page defines terms used in the three experiments in this repository. The
experiments use different tasks and different meanings for some symbols. Read
the experiment name beside a symbol before comparing values. Their rewards and
scores are not directly comparable.

Quick lookup: [symbols and units](#symbols-and-units),
[learning terms](#core-reinforcement-learning-terms),
[execution terms](#time-and-execution-terms),
[quantum terms](#quantum-and-circuit-terms),
[results and uncertainty](#results-and-uncertainty), and
[abbreviations](#abbreviations).

The canonical specifications are the [original task contract](contracts.md),
the [many-qubit contract](large-system-contract.md), and the
[CartPole contract](cartpole-contract.md). The [architecture overview](architecture.md)
and [plain-language guide](plain-language-guide.md) explain the shared execution
boundary and the GPU comparison.

## Symbols and units

| Symbol | Context | Meaning, domain, or unit |
| --- | --- | --- |
| $s$, $s'$ | Original table task | Current and next environment state. Each is a bit in $\{0,1\}$. |
| $o$ | CartPole | Abstract observation formed from four coordinate sign bits. There are 16 possible observations. The environment has 256 encoded states, so an observation does not identify every state. |
| $a$ | Original task and CartPole | Binary action. In CartPole, 0 pushes left and 1 pushes right. |
| $d$, $d'$ | Original task and CartPole | Current and next terminal flags. Each is 0 (active) or 1 (terminal). |
| $r$ | All tasks | Immediate reward. Its meaning depends on the task; see [Reward, return, and fidelity](#reward-return-and-fidelity). |
| $Q(s,a)$ | Original task | Q value for a state and action. It is an unsigned integer from 0 to 3. Entry index is $2s+a$. |
| $Q(o,a)$ | CartPole | Q value for an abstract observation and action. It is an unsigned integer from 0 to 7. Entry index is $2o+a$. The table has 32 entries. |
| $\alpha$ | Original task and CartPole | Learning rate. Both experiments use $\alpha=1$. |
| $\gamma$ | Original task and CartPole | Discount factor. Both experiments use $\gamma=1$, so future task rewards are not discounted. |
| $\epsilon$ | Original task and CartPole | Exploration probability in epsilon-greedy selection. Training uses $\epsilon=1/2$; evaluation uses $\epsilon=0$, with uniform tie breaking. The GHZ controllers do not use this exploration coin. |
| $K$ | Original tabular reports | Number of training episodes in reports that use this legacy label. Other original-task documents write “episodes” directly. |
| $K$ | GHZ reports and CLI | Number of Bell probes per edge. The CLI's episodes setting is this probe count. $K=0$ means no training probes. A frozen control can also schedule probes with learning disabled. This is not an environment-episode count. |
| $E$ | CartPole reports | Number of training episodes. For example, $E=32$ means 32 training episodes per learner. |
| $H$ | CartPole reports | Scheduled horizon in macro-steps. The default is $H=6$. The final scheduled training step is marked terminal for its learning target by the time limit. |
| $H$ | Circuit notation | Hadamard gate. In prose and tables, distinguish the gate from the CartPole horizon by context. |
| $N$ | GHZ experiment | Integer number of system qubits in the chain, at least 2. The chain has $N-1$ neighboring edges. |
| $i$ | GHZ experiment | Edge index, from 0 through $N-2$. Edge $i$ connects system qubits $i$ and $i+1$. |
| $g_i$ | GHZ experiment | Hidden good-action label for edge $i$, either 0 or 1. Selecting this label applies CX; selecting the other label applies CZ. |
| $c_i$ | Two-bit GHZ controller | Ordinal preference code for edge $i$, in $\{0,1,2,3\}$. Values 0 and 1 select action 0; values 2 and 3 select action 1. This code is not a confidence probability. |
| $b_i$ | Compact GHZ controller | One-bit action memory for edge $i$. It starts at 0. Probe success keeps the bit; failure toggles it. |
| $F$ | GHZ reports | Dimensionless global GHZ target fidelity. Reports estimate it by inverse GHZ preparation and an all-zero measurement. |
| $F$ | CartPole physics | Applied force: action 0 gives $-10\,\mathrm{N}$ and action 1 gives $+10\,\mathrm{N}$. Here $\mathrm{N}$ is the unit newton. The source contract states the force in words. The report symbol $F$ for GHZ fidelity has a different meaning. |
| $x$, $\dot{x}$ | CartPole physics | Cart position in metres and cart velocity in metres per second. |
| $\theta$, $\dot{\theta}$ | CartPole physics | Pole angle in radians and pole angular velocity in radians per second. |

### CartPole physical settings

The following symbols label physical quantities. Code uses descriptive names,
such as `cart_mass` and `half_length`. These settings define the finite model;
they are not measurements from a real cart.

| Symbol | Quantity | Setting and unit |
| --- | --- | --- |
| $g$ | Gravitational acceleration | $9.8\,\mathrm{m/s^2}$ |
| $m_c$ | Cart mass | $1\,\mathrm{kg}$ |
| $m_p$ | Pole mass | $0.1\,\mathrm{kg}$ |
| $\ell$ | Pole half-length | $0.5\,\mathrm{m}$; this is half the full pole length. |
| $\Delta t$ | Euler substep interval | $0.02\,\mathrm{s}$; one action is held for up to five substeps, or $0.10\,\mathrm{s}$. |

Position and angle failure thresholds are 2.4 metres and 12 degrees in either
direction. Coordinates use the four-value grids in the
[CartPole contract](cartpole-contract.md#environment-representation).
The encoded coordinate index is an integer from 0 through 3; it is not a
measurement in metres or radians. Reward points are also not seconds of
survival. A physical failure can occur before an action interval ends.

The source reports sometimes use the same bare letter for different quantities.
In particular, $K$ can count original-task episodes or GHZ probes per edge;
$H$ can mean a CartPole horizon or a Hadamard gate; and $F$ can mean GHZ
fidelity or CartPole force. The labels in the table above identify the intended
meaning. Do not compare values across those contexts.

## The three experiments

### Original two-state table task

This is a synthetic, deterministic, two-step episodic task. The environment has
two active states and a terminal flag. Each episode starts in state 0 and has
two scheduled steps. The four Q values use two bits each. Training and
evaluation use the same task, but evaluation does not update the table. The
frozen control keeps the initially zero table unchanged. Because both action
scores are zero, this control breaks ties uniformly.

On an active transition, the learner uses the reward as the target if the next
state is terminal. Otherwise, it uses the largest next-state Q value. That
nonterminal rule is specific to this contract because its nonterminal reward is
zero. The learner uses $\alpha=1$ and $\gamma=1$. Rewards are dimensionless
task points. See the [learner description](learner.md), the
[independent reference](reference.md), and [validation report](validation.md).

The Q values are classical values encoded in computational-basis qubits. They
are not amplitudes.

### GHZ edge-control task

This task uses an $N$-qubit chain. Each neighboring pair has one local
controller. Selecting the hidden good-action label applies CX; the other label
applies CZ. A Bell probe produces a reward flag from the probe state. In the
ideal model, CX earns reward 1 with probability 1, while CZ does so with
probability $1/4$.
That reward updates either a two-bit confidence controller or a separate
one-bit fail-switch controller. These are finite-state policies; they do not
use the original Q table or a Q-learning update.

After $K$ probes per edge, the chosen entanglers are applied along the chain
to prepare a GHZ candidate. Inverse preparation and an all-zero result sample
the global target fidelity. This terminal check consumes the candidate state.
For the documented action bank, any wrong edge gives target fidelity $1/4$,
while all correct edges give fidelity 1. This property is specific to that
construction. It is not a rule for arbitrary gate sequences or arbitrary
quantum states.

The two frozen controls begin differently from the original zero-Q control.
The confidence controller begins at $c_i=1$ and selects action 0; the compact
controller begins with action bit 0 and also selects action 0. The default
alternating good-action map makes about half the initial edge actions wrong.
See the [many-qubit contract](large-system-contract.md),
[Torino scaling report](large-systems.md), and
[largest-target report](advocate-target.md).

### Finite-grid CartPole task

This is a separate, coarse CartPole-like environment. Its encoded environment
state contains cart position, cart velocity, pole angle, and pole angular
velocity. Each coordinate has two bits and four grid values, giving 256
possible environment states. The policy observes only the four coordinate
sign bits. The observation has 16 possible values and can represent several
environment states. This loss of detail is called state aliasing.

The learner has 32 three-bit Q values, one for each of 16 observations and two
actions. Each value ranges from 0 to 7. An active macro-step earns one point,
including the step that first crosses a physical failure threshold. The default
horizon is six macro-steps. At the final training step, the time limit marks
the target terminal even if the physical failure condition is false. Evaluation
records physical failure and time-limit termination separately.

The grid and short horizon differ from standard CartPole-v1, which can run for
up to 500 steps. There is no rescaling or equivalence between that 500-step
benchmark limit and this experiment's maximum six points. See the
[CartPole contract](cartpole-contract.md) and [experiment report](cartpole.md).

## Core reinforcement-learning terms

| Term | Meaning in this repository |
| --- | --- |
| **Agent** | The policy and learned memory that select actions. In these experiments, gates implement them inside each training circuit. |
| **Environment state** | The task variables used to determine what happens next. The CartPole modeled physical state is the four-coordinate grid value; the policy receives only its sign-bit observation. The original task state is one bit. |
| **Observation** | The information available to a policy. The original policy observes its one-bit state. CartPole observes only four sign bits, not the full encoded state. |
| **Action** | A choice made by the policy. The original and CartPole tasks have two actions. GHZ controllers choose the entangler for one edge. |
| **Policy** | A rule that maps available state or observation information and learned memory to an action. |
| **Markov decision process / MDP** | A task model in which the current state and action determine the next-state and reward distribution without needing earlier history. A reduced observation can lose this property. The CartPole sign-bit abstraction does not preserve every distinction in the encoded state. |
| **Reward** | The immediate task signal for one transition or probe. It is not the total episode score. |
| **Return** | The sum of an episode's immediate task rewards. The original and CartPole Q-learning tasks use $\gamma=1$, so their return is not discounted. GHZ policies do not use discounted returns. Return units are task points. |
| **Q value** | A learned score for an action in a state or observation. It estimates future return under the task's learning rule. A higher score is preferred. It is ordinary binary data in these circuits. |
| **Q table** | The finite array of Q values. The original experiment has four entries. CartPole has 32. The GHZ policies have confidence or action bits, not Q tables. |
| **Epsilon-greedy** | A policy that explores with probability $\epsilon$ and otherwise chooses a highest-valued action. Ties are selected uniformly in the original and CartPole tasks. |
| **Bootstrap target** | A learning target that includes the estimated value of the next state when that state is not terminal. In CartPole, the target is capped at the maximum representable Q value, 7. |
| **Saturation** | Clipping a computed value to its representable limit. CartPole Q values cannot exceed 7, even if the uncapped update target is larger. |
| **Quantization** | Replacing a numerical value with a grid representative. CartPole rounds to the nearest center, with exact midpoint ties assigned to the lower index. Small changes can disappear through this rounding. |
| **State aliasing** | Different environment states produce the same observation. A CartPole observation contains only sign bits, so the controller cannot distinguish all encoded states. |
| **Terminal / done** | A flag that marks an episode as complete. A terminal mask prevents later actions or updates when required by the task. |
| **Frozen control** | A condition that leaves learned memory unchanged. In the original and CartPole tasks, the zero Q table gives uniform tie breaking. In GHZ, frozen $c_i=1$ or compact action bit 0 selects action 0. |
| **Held-out starting states** | Evaluation starting conditions not used as training starts. This describes initial states only. The policy may visit those same states during training. |

### Reward, return, and fidelity

These three quantities are different.

| Quantity | What it measures | Examples here |
| --- | --- | --- |
| **Reward** | One immediate transition or probe result. | The original task earns 0, 1, or 3 points on a step. CartPole earns reward 1 for each active macro-step, including a physical failure step. A GHZ Bell probe produces a one-bit success flag. |
| **Return** | Total task reward collected over an episode. | The original task has a maximum return of 3. The default CartPole horizon has a maximum return of 6. These values use different tasks and cannot be compared directly. |
| **Fidelity** | How much the prepared quantum state matches a specified target state. | GHZ fidelity is sampled by applying the inverse target preparation and checking whether every decoded system bit is zero. It is not the sum of rewards and is not the Bell-probe reward. |

The standard 500-step CartPole-v1 limit is a benchmark episode-length limit.
It is not the unit or scale of this finite-grid experiment's six-point return.
See [Gymnasium's CartPole reward and episode rules](https://gymnasium.farama.org/environments/classic_control/cart_pole/).

## Time and execution terms

| Term | Meaning |
| --- | --- |
| **Episode** | One task rollout from an initial condition through its terminal or fixed-horizon point. The original task schedules two steps. CartPole schedules six macro-steps by default; physical failure can end active work earlier. The GHZ probe count is $K$, not an environment-episode count. |
| **Step** | One action and environment transition. In CartPole, one macro-step applies a held force over up to five Euler substeps. |
| **Euler substep** | One small numerical update used inside a CartPole macro-step. The declared interval is 0.02 seconds. |
| **Probe** | One GHZ edge-training cycle: reset a pair, prepare and test a Bell state with the selected entangler, compute a reward flag, update local policy memory, and clean the work registers. |
| **Shot** | One independently sampled complete circuit execution. For the resident tasks, a shot starts a fresh learner and contains its declared training and evaluation schedule. It is not one environment step. |
| **Job** | An execution request sent to an execution service or simulator interface. A job may contain many shots. A job name alone does not show that a physical QPU ran it; check the execution backend and report. |
| **Batch** | A submitted collection of circuits or execution items. It may be processed in one job and may contain many shots. |

## Quantum and circuit terms

| Term | Meaning |
| --- | --- |
| **Qubit** | A two-level quantum information unit. In this project, some qubits store computational-basis task bits; GHZ preparation also uses coherent superposition and entanglement. |
| **Environment state** | The task's encoded state, such as CartPole coordinates. It is distinct from the quantum state of the qubits that encode and process it. |
| **Quantum state** | The full quantum description of qubits, including amplitudes and relative phase. It differs from an environment state, which is the task's position in its finite state space. |
| **Superposition** | A quantum state with several basis components and their amplitudes. Those amplitudes affect later interference and measurement probabilities. They are not separate readable memory cells. |
| **Relative phase / coherence** | The phase relationships between quantum-state components. The GHZ inverse-preparation check can detect a phase change that ordinary all-zero/all-one bit correlations cannot reveal. |
| **Entanglement** | A shared quantum state that cannot be described by independent states for the parts, even with classical randomness. Matching measured bits alone do not establish entanglement. |
| **Computational basis** | The bit basis represented by $\lvert0\rangle$ and $\lvert1\rangle$. A register in a computational-basis state stores a definite bit string before measurement. |
| **LSB-first encoding** | The lowest-index bit of an encoded integer has weight 1. Higher-index bits have successively larger binary weights. The register contracts use this order; printed Qiskit bit strings must be decoded according to the classical-register layout. |
| **Circuit** | A program of gates, resets, and measurements. This project builds its schedule before execution. The training loop does not call Python for each reward or update. See [IBM's circuit reference](https://quantum.cloud.ibm.com/docs/en/api/qiskit/circuit). |
| **Gate** | A reversible quantum operation. On basis data, $X$ flips a bit; CX flips a target when its control is 1; CCX flips a target when both controls are 1. $H$ is the Hadamard gate. CZ changes the phase of the joint 11 component. SWAP exchanges two qubit states; CSWAP does so when its control is 1. |
| **Reset** | An operation that returns a qubit to $\lvert0\rangle$ and discards its previous information. A reset is not a reversible unitary operation. |
| **Workspace / ancilla** | Temporary qubits used during a calculation. They must be cleared or reset before reuse, while live environment and learned-memory registers are preserved. |
| **Uncomputation** | Reversing a calculation to clear temporary data without discarding it through reset. The project uses both reversible cleanup and explicit reset, under each component's contract. |
| **Measurement** | An operation that produces classical output from a quantum state. In these experiments, training does not use a host measurement result to select a later action or update. |
| **Entangler** | A two-qubit gate that can create entanglement. The GHZ task selects between CX and CZ for each edge. |
| **Bell state $\lvert\Phi^+\rangle$** | A maximally entangled two-qubit target used by the GHZ edge probe. The circuit decodes the probe and rewards the all-zero decoded outcome. |
| **GHZ state** | A coherent state of multiple qubits with correlated all-zero and all-one components. The inverse-preparation check is sensitive to phase coherence, not only computational-basis correlation. |
| **Fidelity** | A state-agreement measure from 0 to 1. For this project's pure GHZ target, fidelity equals the all-zero probability under ideal inverse preparation and readout. A finite fraction of passing shots estimates that probability. See [Qiskit's state-fidelity definition](https://quantum.cloud.ibm.com/docs/en/api/qiskit/quantum_info#state_fidelity). |
| **Quantum advantage** | A demonstrated benefit in a stated task or resource measure over suitable classical alternatives, under a fair comparison. More qubits, entanglement, or an in-circuit learning rule alone do not establish quantum advantage. |

Computational-basis encoding means that much of the learning state is ordinary
bit-valued data processed by gates. It does not mean the GHZ probe or candidate
state has no quantum coherence. Conversely, using a quantum circuit and
preparing an entangled state does not by itself show a general quantum
advantage. The project reports no such claim.

## Simulation, backends, and hardware

| Term | Meaning |
| --- | --- |
| **Classical simulation** | Software on a classical computer that calculates or samples circuit behavior. Sampled circuit outcomes here are simulator outputs. Exact-reference values are separate classical calculations. |
| **Ideal simulation** | Simulation without an added gate, reset, or measurement noise model. It checks the declared circuit behavior under ideal operations. |
| **Noisy simulation** | Simulation with an explicit assumed error model. It measures behavior under that model; it is not a measurement of a physical processor. |
| **Aer** | Qiskit's circuit simulator used for independent checks and some target-compiled circuits. It runs on classical computing hardware. |
| **MPS** | Matrix-product-state simulation method. It represents a state with linked tensors. It can be efficient when the required tensor sizes remain small. Its success here does not imply efficient simulation of arbitrary quantum circuits. |
| **Basis simulator** | The project's specialized simulator for a statically audited subset of basis-valued gates and fresh random coins. It rejects unsupported circuits and does not call the environment or learner at runtime. It is not a general quantum simulator. |
| **Classical reference** | An independent classical implementation used to check expected task behavior. It does not send rewards or updated parameters into the already-built circuit. |
| **Backend** | An execution or compilation target. In Qiskit, it can refer to a simulator or quantum device. Read the report to see which one was used. |
| **Target compilation** | Mapping and rewriting a circuit to instructions and connectivity supported by a chosen target. Compilation checks do not execute the circuit on that target. |
| **Offline IBM snapshot** | A bundled fake-target model with recorded properties. FakeTorino and FakeKingston are snapshots, not live devices, current calibration checks, or account-access checks. |
| **Real QPU execution** | Running a submitted circuit on physical quantum hardware. The tabular, large-scale (`N=8–78`) GHZ, and CartPole simulator reports did not submit real QPU jobs; the separate small-scale (`N=2–3`) benchmark in [benchmark/README.md](../benchmark/README.md) executed 7 jobs on live `ibm_fez`. |
| **Native instruction** | An operation supported by a target's declared instruction set. Passing a native-instruction check establishes compatibility with that target snapshot only. |
| **Logical circuit width** | Number of abstract circuit wires before routing. Here, “logical” does not mean error-corrected logical qubits. |
| **Compiled register width** | Number of qubits in the transpiled circuit register. Routing and target layout can make it wider than logical circuit width. |
| **Active physical qubits** | Target qubits touched by compiled instructions. This can be fewer than the compiled register width. |
| **Gate count / depth** | Gate count is the number of gates. Depth counts layers of operations that cannot run in parallel in the circuit representation. Neither quantity alone is a measured execution time. |
| **Duration lower bound** | Estimated time from instruction durations alone. It excludes additional scheduling and service overhead and is not a measured hardware runtime. |

Keep these evidence levels separate:

1. An exact reference checks the intended mathematical task.
2. Ideal simulation checks the implemented circuit under ideal operations.
3. Target compilation checks compatibility with an offline instruction set.
4. Noisy simulation checks a declared software noise model.
5. Real QPU execution measures a physical run and requires a live backend.

Evidence at one level does not automatically establish the next. In
particular, a successful ideal run or target compile does not show hardware
feasibility, noise robustness, speed, or account entitlement.

## Results and uncertainty

| Term | Meaning |
| --- | --- |
| **Sample estimate** | A quantity calculated from finitely many shots, such as mean return or the fraction passing a GHZ check. A simulated sample is not a physical-hardware observation; real-hardware samples are labeled explicitly by backend and job ID. |
| **Exact expectation** | A probability or mean calculated by the independent finite reference, without shot sampling. It is exact for its stated ideal model, not a guarantee for a real processor. |
| **Confidence interval / CI** | An interval produced by a method with stated repeated-sampling coverage under its assumptions. A pointwise 95% interval does not guarantee coverage of every condition in a plot. It is separate from a GHZ controller's confidence code. |
| **Wilson interval** | The sampling interval used for binary GHZ pass/fail outcomes. A perfect observed pass rate still has uncertainty. |
| **Hoeffding interval** | A conservative interval based on independent, bounded shot returns. The CartPole learning plot uses these pointwise bounds. |
| **Normal-approximation interval** | An approximate interval based on an estimate and its standard error. Its validity depends on the sampling assumptions and adequacy of the approximation. |
| **Paired comparison** | A comparison of two outcomes matched by a declared rule. The CartPole ideal learned/frozen comparison shares random coin streams and shot indices. This does not establish a hardware-noise effect. |
| **Random seed** | An input that makes a pseudorandom sequence reproducible under the stated software and settings. It does not remove sampling uncertainty or guarantee identical real-hardware outcomes. |
| **Timeout** | A run or compilation reached its declared time budget. An incomplete attempt supplies no return, fidelity, or robustness estimate. |

The [CartPole report](cartpole.md#primary-simulator-results) and
[GHZ target report](advocate-target.md) state which estimates and intervals were
used. Their evidence and assumptions remain experiment-specific.

## GPU and VRAM comparison

| Term | Meaning |
| --- | --- |
| **GPU** | Graphics processing unit. In this comparison, it is a classical accelerator that runs many numerical operations in parallel. |
| **VRAM** | Memory attached to a GPU. A GPU-resident design keeps environment state, agent parameters, and working values in this memory during repeated updates. |
| **Host** | The CPU-side program that prepares work and reads results. In the QPU circuit workflow, Python is the host that builds and submits a complete circuit before execution. |
| **Device** | The execution target, such as a GPU, simulator, or physical QPU. A device-resident loop keeps repeated operations near its data. |
| **Resident loop** | A repeated environment-agent update sequence that runs on the execution device without a host round trip after every step. This project implements that structure as a prebuilt circuit. |
| **JAX** | A Python library for array computation and program transformations. A GPU-resident environment must use compatible device computations. JAX does not automatically move an arbitrary Python environment onto a GPU. Its [transfer guard](https://docs.jax.dev/en/latest/transfer_guard.html) can detect host/device transfers. |
| **Structural comparison** | A comparison of where data and repeated work live. It is not a speed benchmark or proof that storage on one device equals storage on another. |

The GPU discussion describes an architecture only. This repository has no
matched GPU implementation or GPU performance benchmark (a separate small-scale
`N=2–3` GHZ benchmark comparing **JAX CPU**, Aer CPU, and live `ibm_fez` is in
[benchmark/README.md](../benchmark/README.md)). VRAM bytes, classical table
entries, logical qubits, and physical qubits are different measures and must not
be treated as interchangeable.

## Abbreviations

| Abbreviation | Expansion |
| --- | --- |
| RL | Reinforcement learning |
| MDP | Markov decision process |
| CPU | Central processing unit |
| QPU | Quantum processing unit |
| GPU | Graphics processing unit |
| VRAM | Video random-access memory; GPU-attached memory |
| GHZ | Greenberger–Horne–Zeilinger, a family of multipartite entangled states |
| MPS | Matrix-product state |
| CX / CNOT | Controlled-X / controlled-NOT gate |
| CZ | Controlled-Z gate |
| CCX / Toffoli | Controlled-controlled-X gate |
| CSWAP / Fredkin | Controlled-SWAP gate |
| LSB / MSB | Least-significant bit / most-significant bit |
| ANF | Algebraic normal form; the Boolean representation used to compile the CartPole map into gates |
| XOR | Exclusive OR; bit addition modulo two |
| CI | Confidence interval |
| CLI | Command-line interface |
| API | Application programming interface |
| SDK | Software development kit |
| JIT | Just-in-time compilation |
| Aer | Qiskit Aer simulator package name |
| QPY | Qiskit's circuit serialization format, used for reproducible circuit artifacts and hashes |

## Related implementation and reports

- [Original task contract](contracts.md), [learner implementation](../src/qpu_rl/learner.py), and [learner explanation](learner.md)
- [Many-qubit contract](large-system-contract.md), [quantum environment](../src/qpu_rl/quantum_environment.py), [confidence policy](../src/qpu_rl/confidence_policy.py), and [large-system reference](../src/qpu_rl/large_reference.py)
- [CartPole contract](cartpole-contract.md), [CartPole report](cartpole.md), [CartPole environment](../src/qpu_rl/cartpole_environment.py), and [CartPole learner](../src/qpu_rl/cartpole_learner.py)
- [GPU and VRAM comparison](plain-language-guide.md)
