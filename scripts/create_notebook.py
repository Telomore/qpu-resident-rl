"""Create the clean-kernel notebook from reproducible, small analysis cells."""

from pathlib import Path

import matplotlib
import nbformat

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    """Write a notebook that audits archived results and runs a fresh circuit."""
    figure, axes = plt.subplots(figsize=(8.5, 1.8))
    axes.axis("off")
    axes.text(0.02, 0.70, r"$Q(s,a)\leftarrow r\quad(d=1)$", fontsize=17)
    axes.text(
        0.02,
        0.22,
        r"$Q(s,a)\leftarrow \max_{a'\in\{0,1\}}Q(s',a')\quad(d=0)$",
        fontsize=17,
    )
    figure.suptitle("Q-learning update on an active transition")
    figure.savefig("assets/update-rule.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    notebook = nbformat.v4.new_notebook()
    notebook.metadata.kernelspec = {
        "display_name": "Python 3 (QPU Resident RL)",
        "language": "python",
        "name": "python3",
    }
    notebook.cells = [
        nbformat.v4.new_markdown_cell(
            "# QPU Resident RL: bounded training inside one circuit\n\n"
            "This notebook explains a synthetic engineering validation. It reads "
            "the reviewed simulation summary, recomputes exact expectations, and "
            "runs a fresh small circuit. All reported execution results are "
            "simulated. No real IBM hardware is used.\n\n"
            "Inputs: the frozen task, `docs/validation-summary.json`, the locked "
            "environment, and seed 1729. Each shot trains a new learner.\n\n"
            "The host builds and submits a circuit. Qubit registers hold the "
            "environment, learned table, actions, and updates during training."
        ),
        nbformat.v4.new_code_cell(
            "import json\nfrom pathlib import Path\n\n"
            "import matplotlib.pyplot as plt\n"
            "from IPython.display import Image, display\n\n"
            "from qpu_rl.circuit import Experiment, build_circuit\n"
            "from qpu_rl.execution import execute_simulator, "
            "summarize_counts, versions\n"
            "from qpu_rl.reference import expected_return, train_and_evaluate\n\n"
            "root = Path.cwd()\n"
            "if not (root / 'pyproject.toml').exists():\n    root = root.parent\n"
            "assert (root / 'pyproject.toml').exists()\n"
            "SEED = 1729\nversions()"
        ),
        nbformat.v4.new_markdown_cell(
            "## Task and mathematical rule\n\n"
            "There are two decision states and two actions. At the start, one "
            "action terminates for 1 point. The other gives 0 points and moves "
            "to the second state. At that state, one action terminates for 3 "
            "points and the other for 0. Labels are permuted in validation.\n\n"
            "Let $s$ and $s'$ be current and successor decision states. Let $a$ "
            r"be the action and $a'$ a candidate successor action in $\{0,1\}$. "
            r"Let $d\in\{0,1\}$ indicate transition termination. The observed "
            r"reward $r\in\{0,1,3\}$ and stored value $Q(s,a)\in\{0,1,2,3\}$ "
            "use dimensionless task points. With learning rate and discount "
            "both equal to one, and zero nonterminal reward, the update is\n\n"
            "![Rendered update equation](../assets/update-rule.png)"
            "\n\n"
            "The update transfers a later reward estimate to an earlier action. "
            "It applies only to active transitions. This deterministic acyclic "
            "task needs no fractional arithmetic. The chosen learning rate is "
            "not a general stochastic convergence prescription."
        ),
        nbformat.v4.new_code_cell(
            "summary_path = root / 'docs/validation-summary.json'\n"
            "summary = json.loads(summary_path.read_text())\n"
            "[(row['config']['episodes'], row['exact_mean_return'])\n"
            " for row in summary['ideal'] if row['series'] == 'learning']"
        ),
        nbformat.v4.new_code_cell(
            "ks = [0, 1, 2, 4, 8, 16, 32]\n"
            "exact = [float(expected_return(train_and_evaluate(k))) for k in ks]\n"
            "fig, ax = plt.subplots(figsize=(7, 3.8))\n"
            "ax.plot(ks, exact, 'o-', label='Exact mathematical expectation')\n"
            "ax.axhline(1.25, linestyle='--', color='gray', label='Uniform policy')\n"
            "ax.axhline(3, linestyle=':', color='gray', label='Optimal policy')\n"
            "ax.set(xlabel='Training episodes',\n"
            "       ylabel='Evaluation return (task points)',\n"
            "       title='Independent exact reference: no sampled or hardware data')\n"
            "ax.legend()\nfig.tight_layout()\nplt.show()"
        ),
        nbformat.v4.new_markdown_cell(
            "## Fresh execution\n\n"
            "The following cell constructs all training and evaluation before "
            "submission. Evaluation uses the learned values with learning and "
            "exploration disabled. Uniform ties remain. It logs the evaluation "
            "trajectory through passive measurements. The host reads results "
            "only after the complete circuit. The small sample is a fresh "
            "execution check; the reviewed suite supplies the main evidence."
        ),
        nbformat.v4.new_code_cell(
            "config = Experiment(episodes=2)\n"
            "circuit = build_circuit(config)\n"
            "fresh = execute_simulator(circuit, shots=128, seed=SEED)\n"
            "fresh_summary = summarize_counts(fresh['counts'], config.task)\n"
            "assert fresh_summary['trajectory_agreement'] == 1.0\n"
            "assert fresh['host_training_feedback_calls'] == 0\n"
            "{'qubits': circuit.num_qubits,\n"
            " 'observed_mean': fresh_summary['mean_return'],\n"
            " 'exact_mean': float(expected_return(train_and_evaluate(2))),\n"
            " 'trajectory_agreement': fresh_summary['trajectory_agreement'],\n"
            " 'execution_seconds': fresh['execution_seconds']}"
        ),
        nbformat.v4.new_markdown_cell(
            "## Reviewed simulator evidence\n\n"
            "The figure compares complete simulated training runs with exact "
            "expectations. Error bars are approximate 95% intervals across "
            "independent shots. Frozen-table and no-bootstrap controls test "
            "learning and delayed value propagation. These ideal controls have "
            "different circuit costs; they are not a matched-noise experiment."
        ),
        nbformat.v4.new_code_cell(
            "display(Image(filename=str(root / 'assets/learning.png')))\n"
            "[{'episodes': p['episodes'], 'compatible': p['instruction_compatible'],\n"
            "  'two_qubit_gates': p['resources']['two_qubit_gates'],\n"
            "  'duration_lower_bound_seconds': p['duration_lower_bound_seconds']}\n"
            " for p in summary['ibm_profiles']]"
        ),
        nbformat.v4.new_markdown_cell(
            "## Limits and reproduction\n\n"
            "Snapshot compilation establishes instruction compatibility with "
            "that snapshot. Noise results apply only to their declared models. "
            "They do not establish successful hardware training or speed over "
            "a CPU or GPU. Ordinary basis-state values are stored in qubits; "
            "the project claims placement, not a quantum algorithmic advantage.\n\n"
            "Reproduce the main suite from the repository root with "
            "`uv run python scripts/run_validation.py`. Generated outputs go "
            "to `results/validation/`. See the README and validation report for "
            "the exact executed command, shot counts, noise omissions, and "
            "remaining work. The sources are listed in `docs/architecture.md`."
        ),
    ]
    destination = Path("notebooks/01_resident_learning.ipynb")
    destination.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(notebook, destination)
    print(destination)


if __name__ == "__main__":
    main()
