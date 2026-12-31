"""Make the DTCO companion notebooks from reviewed posts; run trusted Python examples only.

Requires nbformat and numpy, plus rsvg-convert for the embedded diagrams.
Run after node tools/dtco/build.cjs. Each language gets a fresh namespace.
"""
from pathlib import Path
from base64 import b64encode
from contextlib import redirect_stdout
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import json
import re
import subprocess
import sys
import nbformat as nb

ROOT = Path(__file__).resolve().parents[2]
DB = json.loads((ROOT / "_data/dtco.json").read_text())["articles"]
OUTPUT = ROOT / "assets/notebooks/dtco"
OUTPUT.mkdir(exist_ok=True, parents=True)
URL = "https://pilkwangkim.github.io/posts/"
IMAGES = {}


def attachment(src):
    if src not in IMAGES:
        raw = subprocess.check_output(["rsvg-convert", "-w", "900", ROOT / src[1:]])
        IMAGES[src] = b64encode(raw).decode()
    return {"image/png": IMAGES[src]}


def publish(post):
    head, body = post.read_text().split("---\n", 2)[1:]
    def field(key):
        return re.search("^"+key+r": (.+)$", head, re.M)[1]
    lang = field("lang")
    units = [s[:2] for s in json.loads(field("dtco_units"))]
    intro, *parts = re.split(r"^## (.+)\n\{: #unit-(\d+) \}$", body, flags=re.M)
    assert parts[1::3] == units
    total = 0
    for i, (title, key, section) in enumerate(zip(parts[::3], units, parts[2::3])):
        text = (intro if i == 0 else "") + section
        total += chapter(post, key, lang, title, text)
    return total


def chapter(post, key, lang, title, body):
    data = DB[key]
    suffix = "-KR" if lang == "ko" else ""
    page = URL + post.stem[11:] + "/"
    doc = nb.v4.new_notebook(metadata={
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
    })
    def add(cell):
        cell.id = f"dtco-{key}-{lang}-{len(doc.cells):03d}"
        doc.cells.append(cell)
    add(nb.v4.new_markdown_cell("# " + title +
        "\n\n[Interactive article](" + page + "#unit-" + key + ")\n\nPython 3.10+, NumPy"))
    body = body.replace("{% include dtco/notebook.html %}", "").replace(
        "{% include dtco/ispd.html %}", "[ISPD 2027](" + URL + "ISPD-2027-Post-CTS-Buffering-and-Sizing" + suffix + "/)")
    body = re.sub(r"</?details[^>]*>", "", body)
    body = re.sub(r"<summary>(.*?)</summary>", r"#### \1", body)
    # Reference definitions in later cells cannot resolve across Markdown cells.
    refs = dict(re.findall(r"^\[([^\]]+)\]:\s+(\S+)", body, re.M))
    for name, link in refs.items():
        body = body.replace(f"[{name}]: {link}", "").replace(f"][{name}]", f"]({link})")
    env = {"__name__":"__main__"}
    count = 0
    for s in re.split(r'(^```python\n.*?^```[ \t]*$|{% include dtco/[^%]+%})', body, flags=re.M|re.S):
        s = s.strip()
        if s.startswith("```python"):
            code = s.split("\n", 1)[1][:-3].rstrip()
            # A reader may copy just this block from a folded section. It must
            # work both alone and after the preceding cells, with the same answer.
            program = compile(code, f"{post.name}: unit {key}, block {count+1}", "exec")
            isolated, output = StringIO(), StringIO()
            with redirect_stdout(isolated):
                exec(program, {"__name__": "__main__"})
            with redirect_stdout(output):
                exec(program, env)
            if isolated.getvalue() != output.getvalue():
                raise ValueError(f"{program.co_filename}: result depends on cell order")
            count += 1
            results = [nb.v4.new_output("stream", name="stdout", text=output.getvalue())] if output.getvalue() else []
            add(nb.v4.new_code_cell(code, execution_count=count, outputs=results))
        elif s.startswith("{% include dtco/"):
            if "diagram.html" in s:
                index = int(re.search(r'panel="(\d+)"', s)[1]) if "panel=" in s else 1
                fig = data["diagrams"][index-1]
                images, label = [fig], fig["caption"][lang]
                before = ""
            else:
                assert "experiment.html" in s
                lab = re.search(r'lab="(\w+)"', s)
                subkey = lab[1] if lab else key
                exp = DB[subkey]
                before = "### [" + exp["title"][lang] + "](" + page + "#lab-dtco-" + subkey + ")\n\n" + exp["lead"][lang]
                before += "\n\n" + exp["question"][lang]
                images = exp["plots"]
                label = exp["initial"][lang] + "\n\n" + exp["note"][lang]
            refs_img = {}
            for j, item in enumerate(images, 1):
                src = item["src"]
                image = Path(src).stem + ".png"
                alt = item["alt"][lang] if "alt" in item else exp["title"][lang]
                before += f"\n\n![{alt} ({j})](attachment:{image})"
                refs_img[image] = attachment(src)
            add(nb.v4.new_markdown_cell((before+"\n\n"+label).strip(), attachments=refs_img))
        elif s:
            assert "{%" not in s, s
            add(nb.v4.new_markdown_cell(re.sub(r"^### ", "## ", s, flags=re.M)))
    assert count >= 1
    nb.validate(doc)
    nb.write(doc, OUTPUT / f"{key}-{lang}.ipynb")
    return count


if __name__ == "__main__":
    files = sorted((ROOT / "_posts/2026-4Q").glob("2026-12-??-DTCO-??-*.md"))
    if len(sys.argv) > 1:
        files = [f for f in files if f.name[8:10] in sys.argv[1:]]
        if not files:
            raise SystemExit("Use two-digit article IDs, e.g. 02 03")
    units = [u for f in files for u in re.findall(r"^\{: #unit-(\d+) \}$", f.read_text(), re.M)]
    sources = {item["src"] for key, data in DB.items() if key[:2] in units
               for kind in ("diagrams", "plots") for item in data[kind]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(attachment, sorted(sources)))
    print(len(units), "notebooks,", sum(map(publish, files)), "executed Python cells")
