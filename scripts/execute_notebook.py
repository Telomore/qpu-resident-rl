"""Execute the analysis notebook from a clean kernel and save its outputs."""

import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def main() -> None:
    """Run all cells using the project's current Python environment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "notebook",
        nargs="?",
        type=Path,
        default=Path("notebooks/01_resident_learning.ipynb"),
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    path = root / args.notebook
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(root)}},
    )
    client.execute()
    nbformat.write(notebook, path)
    print(f"Executed {len(notebook.cells)} cells: {path}")


if __name__ == "__main__":
    main()
