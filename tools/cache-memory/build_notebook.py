"""Build the standard-library cache memory notebook using a Jupyter kernel.

Use a build environment with nbformat, nbclient, and a python3 kernelspec:
    python tools/cache-memory/build_notebook.py
The notebook and source script themselves need no third-party packages.
"""

import ast
from collections import defaultdict
import csv
from pathlib import Path
import re

import nbformat as nb
from nbclient import NotebookClient


SOURCE = Path(__file__).with_name("cache.py")
TARGET = SOURCE.parents[2] / "assets/notebooks/cache-memory.ipynb"


def check_samples():
    """The offline notebook embeds all timings, in CSV pair order."""
    seen = defaultdict(list)
    with TARGET.with_name("cache-memory-timings.csv").open() as stream:
        for row in csv.DictReader(stream):
            key = int(row["n"]), int(row["stride_elements"]), row["scan"]
            assert int(row["pair"]) == len(seen[key])
            seen[key].append(int(row["elapsed_ns"]))
    tree = ast.parse(SOURCE.read_text(encoding="utf8"))
    samples = [node.value for node in tree.body
               if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id == "timings"]
    assert len(samples) == 1 and ast.literal_eval(samples[0]) == dict(seen)


def build():
    check_samples()
    cells = []
    for raw in re.split(r"^# %%", SOURCE.read_text(encoding="utf8"), flags=re.M)[1:]:
        if raw.startswith(" [markdown]"):
            lines = raw.strip().splitlines()[1:]
            assert all(line.startswith("#") or not line for line in lines)
            text = "\n".join(line[1:].removeprefix(" ") for line in lines)
            cell = nb.v4.new_markdown_cell(text)
        else:
            cell = nb.v4.new_code_cell(raw.strip())
        cell.id = f"cache-{len(cells):02d}"
        cells.append(cell)
    doc = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    })
    # Keep each printed table together regardless of when the kernel flushes stdout.
    NotebookClient(doc, kernel_name="python3", timeout=60,
                   record_timing=False, coalesce_streams=True).execute()
    nb.validate(doc)
    code = [c for c in doc.cells if c.cell_type == "code"]
    assert len(code) >= 15
    assert all(c.execution_count == i for i, c in enumerate(code, start=1))
    assert not any(o.output_type == "error" for c in code for o in c.outputs)
    nb.write(doc, TARGET)
    print(f"Executed {len(code)} code cells in {len(cells)} cells: {TARGET}")


if __name__ == "__main__":
    build()
