# How the resident learning workflow works

The environment and the agent's learned memory share one Qiskit circuit.
The Python host builds the full circuit before submission. During each shot,
gates generate rewards and update policy memory. The host reads results after
the circuit finishes.

![Workflow showing host setup, resident training, and final evaluation](../assets/resident_workflow.png)

The blue area contains the device operations. For the large `N=51–78` workflow
shown below, Aer simulates those operations on a classical computer; the diagram
describes the circuit boundary and does not claim hardware execution at that
scale. (A separate small-scale `N=2–3` benchmark ran on live `ibm_fez` hardware;
see [the benchmark report](../benchmark/README.md).) Initialization is included
in the Mermaid view below. Each shot starts a new independent agent.

## Walk through one shot

1. **Initialize registers.** Allocate system qubits, one policy cell per edge,
   and shared reward/work qubits. Initialize the selected controller's memory.
2. **Select an action.** The current edge's policy bit controls a choice between
   the environment's CX and CZ gate actions. The action-label mapping is fixed
   in the environment. The agent does not receive that mapping directly.
3. **Probe the environment.** Prepare and decode a Bell-state test on a neighboring
   pair. Gates set a reward flag when the decoded pair is zero. The flag stays
   on a qubit and goes directly to the learner's gates.
4. **Update and repeat.** Update only this edge's policy. Reset the probe and
   shared work. Preserve learned memory. Advance through the fixed edge schedule
   for the configured number of rounds. The loop arrows show scheduled gates
   that Python unrolls before submission. They do not introduce host feedback
   or a runtime decision about whether to continue training.
5. **Evaluate the learned policy.** Reset the system and keep policy memory.
   Use the learned actions to assemble a GHZ candidate. Apply inverse GHZ
   preparation and measure the decoded system and policy memory. This terminal
   check consumes the candidate. The all-zero system probability is its global
   GHZ target fidelity, including phase coherence.
6. **Analyze final results.** After execution, Python decodes counts, reports
   uncertainty, and compares the samples with an independent exact reference.
   Those results do not feed back into the completed training shot.

The compact controller holds its action after success and switches after failure.
The confidence controller stores a two-bit preference and strengthens or weakens
that preference. See the [controller contract](large-system-contract.md) for its
full transition table. Both are local finite-state controllers.

## Copyable Mermaid overview

The canonical source is [resident-workflow.mmd](diagrams/resident-workflow.mmd).
The block below uses standard [Mermaid flowchart syntax](https://mermaid.js.org/syntax/flowchart.html).
The rendered image above is available in viewers that do not render Mermaid.

<!-- mermaid:start -->

```mermaid
flowchart TD
    HOST["Python host: choose target and fit qubit budget"]
    BUILD["Build full circuit, compile, and submit once"]
    HOST --> BUILD

    subgraph CIRCUIT["One circuit execution: one independent training shot"]
        direction TB
        INIT["Initialize system, policy memory, and work qubits"]
        subgraph TRAIN["Training: fixed rounds over every neighboring pair"]
            direction LR
            ACTION["Policy selects gate action"]
            PROBE["Environment: Bell probe on a pair"]
            REWARD["Compute quantum reward flag"]
            UPDATE["Update edge policy; reset probe and work"]
            ACTION --> PROBE --> REWARD --> UPDATE
            UPDATE -->|"Next scheduled probe; keep memory"| ACTION
        end
        subgraph EVALUATE["Evaluation: learning disabled"]
            direction LR
            RESET["Reset system; keep learned policy"]
            GHZ["Assemble GHZ with learned actions"]
            VERIFY["Inverse GHZ preparation"]
            MEASURE["Measure system and policy at the end"]
            RESET --> GHZ --> VERIFY --> MEASURE
        end
        INIT --> TRAIN
        TRAIN -->|"All fixed training rounds complete"| EVALUATE
    end

    BUILD --> CIRCUIT
    CIRCUIT --> RESULTS["Python host: analyze final counts and compare exact reference"]
```

<!-- mermaid:end -->

## Where the qubits go

| Mode | System/environment | Persistent learned memory | Shared work/reward | Total |
| --- | ---: | ---: | ---: | ---: |
| Compact, 78-system-qubit task | 78 | 77 | 1 | 156 |
| Confidence, 51-system-qubit task | 51 | 100 | 3 | 154 |

Both modes fit the selected 156-qubit offline target. The confidence mode leaves
two qubits of capacity unused. These counts are logical allocations. Native
compilation can use spare physical qubits for routing. See the
[target report](advocate-target.md) for compiled resources and ideal-simulation limits.

## Code map and reproduction

| Stage | Implementation |
| --- | --- |
| Target selection and budget | `src/qpu_rl/ibm_targets.py` |
| Register allocation and fixed schedule | `src/qpu_rl/large_circuit.py` |
| Bell probe, gate actions, GHZ assembly and verifier | `src/qpu_rl/quantum_environment.py` |
| Gate-based policy updates | `src/qpu_rl/confidence_policy.py` |
| Simulator and target execution | `src/qpu_rl/large_execution.py`, `src/qpu_rl/target_validation.py` |
| Independent ideal reference | `src/qpu_rl/large_reference.py` |

Recreate the SVG/PNG and synchronize this Mermaid block from the repository root:

```bash
uv run python scripts/draw_workflow.py
```

The notebook generator reads the same `.mmd` source. To update its overview:

```bash
uv run python scripts/create_large_notebook.py
uv run ruff format notebooks/02_many_qubit_control.ipynb
uv run python scripts/execute_notebook.py notebooks/02_many_qubit_control.ipynb
```

This is a conceptual explanation of the implemented circuit. It adds no new
experimental result. Real-hardware reliability at large scale (`N=8–78`),
large-system noise robustness, and quantum performance advantages remain
unvalidated (small-scale `N=2–3` live `ibm_fez` vs. JAX CPU measurements are in
[the benchmark report](../benchmark/README.md)).
