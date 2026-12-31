"""Build and test assets/notebooks/chip-routing.ipynb from the percent script.

Run with a python3 Jupyter kernel containing Matplotlib, nbformat and nbclient:
    python tools/chip-routing/build_notebook.py
"""

import re
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient

SOURCE = Path(__file__).with_name("routing_lab.py")
TARGET = SOURCE.parents[2] / "assets/notebooks/chip-routing.ipynb"


def build():
    cells = []
    for raw in re.split(r"^# %%", SOURCE.read_text(), flags=re.M)[1:]:
        if raw.startswith(" [markdown]"):
            lines = raw.strip().splitlines()[1:]
            assert all(line.startswith("#") or not line for line in lines)
            content = "\n".join(line[1:].removeprefix(" ") for line in lines)
            cell = nb.v4.new_markdown_cell(content)
        else:
            cell = nb.v4.new_code_cell(raw.strip())
        cell.id = f"routing-{len(cells):02d}"
        cells.append(cell)
    doc = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    })
    NotebookClient(doc, timeout=60, kernel_name="python3", record_timing=False).execute()
    nb.validate(doc)
    code = [cell for cell in doc.cells if cell.cell_type == "code"]
    assert all(cell.execution_count for cell in code)
    images = sum("image/png" in out.get("data", {}) for c in code for out in c.outputs)
    assert images >= 5
    nb.write(doc, TARGET)
    print(f"Executed {len(code)} code cells with {images} plots: {TARGET}")


if __name__ == "__main__":
    build()
