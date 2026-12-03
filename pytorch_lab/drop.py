"""Read DROP's source and run DROP code with DROP's own interpreter.

The lab never imports DROP. Lessons 8 and 9 start DROP's Python as a subprocess, so the two environments
stay separate. The helpers disable bytecode and the pytest cache, so nothing is written into the DROP checkout.
"""

import ast
import json
import os
import subprocess
from pathlib import Path

PROBES = Path(__file__).parent / "probes"


def drop_python(drop_root="../drop-ch"):
    """Return the interpreter of DROP's own virtual environment."""
    python = Path(drop_root).resolve() / ".venv" / "bin" / "python"
    if not python.is_file():
        raise FileNotFoundError(f"No DROP interpreter at {python}. Create DROP's environment first.")
    return python


def run_in_drop(args, drop_root="../drop-ch", timeout=900):
    """Run `python *args` with DROP's interpreter from the DROP checkout. Return the CompletedProcess."""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run(
        [str(drop_python(drop_root)), *map(str, args)],
        cwd=Path(drop_root).resolve(),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_probe(name, payload=None, drop_root="../drop-ch", timeout=900):
    """Run `pytorch_lab/probes/<name>.py` in DROP's environment and return its JSON result.

    A probe receives (payload as JSON, absolute DROP root) on the command line and prints one line
    starting with RESULT_JSON:.
    """
    script = PROBES / f"{name}.py"
    result = run_in_drop(
        [script, json.dumps(payload or {}), Path(drop_root).resolve()], drop_root=drop_root, timeout=timeout
    )
    if result.returncode != 0:
        raise RuntimeError(f"Probe {name} failed:\n{result.stderr[-3000:]}")
    for line in reversed(result.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise RuntimeError(f"Probe {name} printed no RESULT_JSON line:\n{result.stdout[-2000:]}")


def run_pytest(targets, drop_root="../drop-ch", extra=(), timeout=1800):
    """Run DROP's tests on CPU without writing a cache into the checkout. Return the CompletedProcess."""
    args = ["-m", "pytest", "-q", "-p", "no:cacheprovider", *extra, *targets]
    return run_in_drop(args, drop_root=drop_root, timeout=timeout)


def show_lines(relative_path, start, stop, drop_root="../drop-ch"):
    """Print lines start..stop (1-based, inclusive) of a DROP file with line numbers."""
    lines = (Path(drop_root) / relative_path).read_text().splitlines()
    for number in range(start, min(stop, len(lines)) + 1):
        print(f"{number:4d}  {lines[number - 1]}")


def show_symbol(relative_path, name, drop_root="../drop-ch"):
    """Print the source of a class, function or method such as "RunoffNet.training_step"."""
    text = (Path(drop_root) / relative_path).read_text()
    nodes = ast.parse(text).body
    node = None
    for part in name.split("."):
        # The last definition wins: overloads come first and the implementation comes last.
        node = next(
            (n for n in reversed(nodes) if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part), None
        )
        if node is None:
            raise KeyError(f"{name} not found in {relative_path}")
        nodes = node.body
    print(f"# {relative_path}:{node.lineno}")
    print(ast.get_source_segment(text, node))


def search(pattern, relative_paths, drop_root="../drop-ch", context=0):
    """Print every line matching the regular expression `pattern` in the given DROP files or folders.

    Folders are searched recursively for `.py` and `.yaml` files. Output lines look like `path:number: text`.
    """
    import re

    regex = re.compile(pattern)
    root = Path(drop_root)
    files = []
    for relative in relative_paths:
        target = root / relative
        if not target.exists():
            continue
        files += sorted([*target.rglob("*.py"), *target.rglob("*.yaml")]) if target.is_dir() else [target]
    for file in files:
        lines = file.read_text(errors="replace").splitlines()
        for number, line in enumerate(lines, start=1):
            if regex.search(line):
                for shown in range(max(1, number - context), min(len(lines), number + context) + 1):
                    print(f"{file.relative_to(root)}:{shown}: {lines[shown - 1]}")
                if context:
                    print("--")
