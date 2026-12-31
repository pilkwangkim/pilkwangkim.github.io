#!/usr/bin/env python3
"""Check reader-facing punctuation without modifying the index or working tree."""

import argparse
import collections
import html
import json
import os
from pathlib import Path
import re
import subprocess
import sys


MARKDOWN = {".md", ".markdown", ".mdown"}
TEXT = MARKDOWN | {".html", ".liquid", ".yml", ".yaml", ".json", ".svg", ".ipynb"}
CODE = {".js", ".cjs", ".mjs", ".py", ".rb", ".css", ".scss"}
DOTS = "·ㆍ・･‧∙"
DASHES = "–—―‒"
MARK = re.compile(f"[{DOTS}{DASHES}]")
# Kramdown converts double/triple hyphens in prose to typographic dashes.
SMART = re.compile(r"(?<=[^\W_])(?:-{2,3}| +-{2,3} +)(?=[^\W_])")


def selected(path):
    if path.parts[0] in ("_posts", "_tabs", "_includes", "_layouts", "_data"):
        return path.suffix in TEXT
    if path.parts[0] in ("assets", "_sass"):
        return path.suffix in TEXT | CODE and "dist" not in path.parts
    if path.parts[0] == "tools":
        return path.suffix in CODE and not path.name.startswith(("check_", "test_"))
    return str(path) in ("index.html", "_config.yml")


# Mask entire spans before looking at individual lines, including when the
# opening fence or math delimiter is outside the changed hunk.
PROTECTED = re.compile(
    r"<!--.*?-->|<(pre|code|kbd|math)\b[^>]*>.*?</\1\s*>"
    r"|\\\[.*?\\\]|\\\(.*?\\\)"
    r"|\\begin\{((?:align(?:ed)?|equation|gather|multline|displaymath)\*?)\}.*?\\end\{\2\}"
    r"|(?<!\\)\$\$.*?(?<!\\)\$\$"
    r"|(?<![\\$])\$(?![\s$])[^$\n]+?(?<![\\\s])\$(?!\$)"
    r"|(`+)[^`\n]+?\3"
    r"|\]\((?:[^()\n]|\([^()\n]*\))+\)"
    r"|\b(?:https?://|mailto:)[^\s<>\"']+"
    r"""|\b(?:id|href|src|srcset|permalink)\s*=\s*(?:"[^"]*"|'[^']*')"""
    r"|^[ \t]*\[[^\]\n]+\]:[ \t]*\S+",
    re.S | re.M | re.I,
)


def without_fences(text):
    closing = None
    for line in text.split("\n"):
        if closing:
            if closing.fullmatch(line):
                closing = None
            yield ""
        else:
            match = re.match(r"^\s*(?:>\s*)*(`{3,}|~{3,})", line)
            if match:
                fence = match[1]
                closing = re.compile(r"\s*(?:>\s*)*%s{%d,}\s*" % (fence[0], len(fence)))
                yield ""
            else:
                yield line


# Bare unit products often have a Korean particle attached to the last unit.
UNIT = re.compile(
    r"(?:[qryzafpnµμumcdhkMGTPEZYRQ]?(?:Ω|Ohm|mol|rad|Hz|Pa|Wb|cd|eV|Wh|lm|lx|[gmsAKNJVWCFHST])"
    r"|joule|second|newton|meter|metre|volt|ampere|watt|ohm|Å|°C)"
)
ATOM = re.compile(r"(?:\d+(?:\.\d+)?)?[a-zA-Zα-ωΑ-Ωπ](?:_\w+|[₀-₉]+)?|\d+(?:\.\d+)?")
LEFT = re.compile(r"([A-Za-zα-ωΑ-Ω₀-₉µÅ°_0-9.]+)(?:\^[+−-]?\d+|[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)?$")
RIGHT = re.compile(r"[A-Za-zα-ωΑ-Ω₀-₉µÅ°_0-9]+(?:\.\d+)?")


def math_dot(before, after):
    left, right = before.rstrip(), after.lstrip()
    if left.endswith("(") and right.startswith(")"):  # min(·)
        return True
    a, b = LEFT.search(left), RIGHT.match(right)
    if a and b:
        x, y = a[1], b[0]
        if re.search(r"=\s*[\d.]+\s*\w+$", left) and re.match(r"\s*=(?!=)", right[b.end():]):
            return False  # W = 10 nm <separator> H = 8 nm
        if UNIT.fullmatch(re.sub(r"^\d+\.?\d*", "", x)) and UNIT.fullmatch(y):
            return True
        if re.match(r"(?:편|위|년|월|일|번|개|명|장|절|열|행|차|단계|방향|교환)", right[b.end():].lstrip()):
            return False
        if ATOM.fullmatch(x) and ATOM.fullmatch(y):
            # A run of labels in prose is likely a list. Explicit math is masked.
            chain = (left[:a.start()].rstrip().endswith(tuple(DOTS))
                     or right[b.end():].lstrip().startswith(tuple(DOTS)))
            return (not chain or (x.islower() and y.islower())
                    or bool(re.search(r"[=+×÷^]", left[-20:] + right[:20])))
    if left.endswith(")"):
        return right.startswith("(") or bool(b and ATOM.fullmatch(b[0]))
    return right.startswith("(") and bool(a and ATOM.fullmatch(a[1]))


def findings(path, text):
    if path.suffix == ".ipynb":
        for index, cell in enumerate(json.loads(text)["cells"], 1):
            if cell["cell_type"] == "markdown":
                for line, problem, excerpt in findings(Path("cell.md"), "".join(cell["source"])):
                    yield f"cell {index}:{line}", problem, excerpt
        return

    if not MARK.search(text) and not any(s in text for s in ("--", "&", "\\u")):
        return
    original = text.split("\n")
    markdown = path.suffix in MARKDOWN
    if markdown:
        text = "\n".join(without_fences(text))
    if path.suffix in MARKDOWN | {".html", ".liquid", ".svg"}:
        text = PROTECTED.sub(lambda m: "\n" * m[0].count("\n") or " ", text)

    for number, raw in enumerate(text.split("\n"), 1):
        line = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), raw)
        line = html.unescape(line)
        if not MARK.search(line) and not (markdown and SMART.search(line)):
            continue
        if path.suffix in CODE:
            if line.lstrip().startswith(("//", "#", "/*", "*")):
                continue
            # A single dot is used as an empty cell or as a legend symbol.
            if not re.search(r"""\.join\(\s*['"`]·""", line):
                line = re.sub(r"""(['"`])·(?=\1|:| \()|\. ·(?=는| means)""", " ", line)
        if path.suffix in {".json", ".yaml", ".yml"} | CODE:
            # Template substitutions in a JavaScript label are not TeX delimiters.
            line = re.sub(r"\\+\[.*?\\+\]|\\+\(.*?\\+\)|\$\$.*?\$\$|\$(?!\{)[^$]+\$(?!\{)", " ", line)
            line = re.sub(r"""https?://[^\s<>"'`]+""", " ", line)

        if markdown and SMART.search(line):
            yield number, "긴 줄표로 변환되는 하이픈", original[number - 1].strip()
            continue
        for match in MARK.finditer(line):
            if match[0] in DOTS:
                if math_dot(line[:match.start()], line[match.end():]):
                    continue
                reason = "나열용 가운뎃점"
            else:
                reason = "긴 줄표"
            yield number, reason, original[number - 1].strip()
            break


def staged_files():
    # --raw gives blob IDs from the actual commit index (including git commit -p).
    changes = subprocess.check_output([
        "git", "diff", "--cached", "--raw", "-z", "--no-abbrev", "--no-renames",
        "--diff-filter=AMT", "--no-ext-diff", "--",
    ]).split(b"\0")
    for header, filename in zip(changes[::2], changes[1::2]):
        _, mode, old, new, _ = header.split()
        path = Path(os.fsdecode(filename))
        if mode.startswith(b"100") and selected(path):
            yield path, old, new


def staged_problems():
    changes = list(staged_files())
    if not changes:
        return
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as git:
        def read(oid):
            git.stdin.write(oid + b"\n")
            git.stdin.flush()
            header = git.stdout.readline().split()
            if len(header) != 3 or header[1] != b"blob":
                raise ValueError(f"Git blob 조회 실패 ({oid.decode()})")
            data = git.stdout.read(int(header[2]))
            if git.stdout.read(1) != b"\n":
                raise ValueError("Git blob 읽기 실패")
            return data.decode("utf-8")

        try:
            for path, old, new in changes:
                current = list(findings(path, read(new)))
                if not current:
                    continue
                # Retain unchanged source quotations even if line numbers move.
                prior = collections.Counter()
                if old.strip(b"0"):
                    prior.update((k, s) for _, k, s in findings(path, read(old)))
                for number, kind, source in current:
                    key = (kind, source)
                    if prior[key]:
                        prior[key] -= 1
                    else:
                        yield path, number, kind, source
        finally:
            git.stdin.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staged", action="store_true", help="검사할 파일을 Git index에서 읽습니다 (기본값).")
    parser.add_argument("paths", nargs="*", type=Path, help="지정한 파일은 현재 작업본 전체를 검사합니다.")
    args = parser.parse_args()
    if args.staged and args.paths:
        parser.error("--staged와 파일 경로 중 하나만 지정하세요.")
    if args.paths:
        problems = ((path, *item) for path in args.paths
                    for item in findings(path, path.read_text(encoding="utf-8")))
    else:
        problems = staged_problems()
    failed = False
    for path, line, reason, excerpt in problems:
        print(f"{path}:{line}: {reason} | {excerpt[:160]}", file=sys.stderr)
        failed = True
    if failed:
        print("나열에는 쉼표, 조사 또는 /를 쓰고 긴 줄표는 괄호나 -로 바꾸세요. "
              "수식은 $...$로 표시할 수 있습니다. docs/writing.md 참고", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
