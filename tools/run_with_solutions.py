"""Run a lesson notebook with its own solutions filled in, to prove that the stubs, checks and solutions agree.

Usage (from the repository root, with the lab environment active):

    python tools/run_with_solutions.py notebooks/06_lstm_runoff.ipynb [--timeout 1800] [--keep out.ipynb]

How it works. Every stub cell contains a marker line `# TASK: name` above a function. The solution of that task
sits in a collapsed `<details>` block as a fenced python code block whose first line repeats the marker. This tool
replaces each stub function (marker line, `def` line and body) by the solution text, executes the notebook from
top to bottom with nbclient, and reports the first failing cell. The learner's notebook file is never changed:
the solved copy is written to a temporary file unless `--keep` is given.
"""

import argparse
import re
import sys
import tempfile
import textwrap
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

MARKER = re.compile(r"^(?P<indent>[ \t]*)# TASK: (?P<name>\w+)\s*$")
FENCE = re.compile(r"```python\n(?P<body>.*?)```", re.S)


def collect_solutions(notebook):
    """Return {task name: solution text} found in the markdown cells."""
    solutions = {}
    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        for match in FENCE.finditer(cell.source):
            first, _, rest = match.group("body").partition("\n")
            found = MARKER.match(first)
            if found:
                solutions[found.group("name")] = rest.rstrip("\n")
    return solutions


def fill_stub(source, name, solution):
    """Return `source` with the stub below `# TASK: name` replaced by `solution`."""
    lines = source.split("\n")
    for position, line in enumerate(lines):
        found = MARKER.match(line)
        if found and found.group("name") == name:
            break
    else:
        return None
    indent = found.group("indent")
    stop = position + 2  # marker line and the def line
    while stop < len(lines) and (not lines[stop].strip() or len(lines[stop]) - len(lines[stop].lstrip()) > len(indent)):
        stop += 1
    while stop > position + 2 and not lines[stop - 1].strip():
        stop -= 1  # keep trailing blank lines outside the replaced block
    body = textwrap.indent(textwrap.dedent(solution), indent)
    return "\n".join(lines[: position + 1] + body.split("\n") + lines[stop:])


def solve(notebook):
    """Replace every stub for which a solution exists. Return the names that were filled."""
    solutions = collect_solutions(notebook)
    filled = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        for name, solution in solutions.items():
            replaced = fill_stub(cell.source, name, solution)
            if replaced is not None:
                cell.source = replaced
                filled.append(name)
    missing = sorted({m.group("name") for c in notebook.cells if c.cell_type == "code"
                      for line in c.source.split("\n") if (m := MARKER.match(line))} - set(filled))
    return filled, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("notebook", type=Path)
    parser.add_argument("--timeout", type=int, default=1800, help="seconds per cell")
    parser.add_argument("--keep", type=Path, help="write the executed, solved notebook here")
    arguments = parser.parse_args()

    notebook = nbformat.read(arguments.notebook, as_version=4)
    filled, missing = solve(notebook)
    print(f"Filled {len(filled)} task(s): {', '.join(filled) or '-'}")
    if missing:
        print(f"WARNING: no solution found for: {', '.join(missing)}")

    folder = str(arguments.notebook.resolve().parent)
    client = NotebookClient(notebook, timeout=arguments.timeout, kernel_name="python3", resources={"metadata": {"path": folder}})
    status = 0
    try:
        client.execute()
        print("OK: every cell ran.")
    except CellExecutionError as error:
        print(f"FAILED in {arguments.notebook.name}:\n{error}")
        status = 1
    target = arguments.keep or Path(tempfile.gettempdir()) / f"solved_{arguments.notebook.name}"
    nbformat.write(notebook, target)
    print(f"Executed copy: {target}")
    return status if not missing else max(status, 2)


if __name__ == "__main__":
    sys.exit(main())
