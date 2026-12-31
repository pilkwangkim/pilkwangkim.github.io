#!/usr/bin/env python3
"""Run with python3 tools/test_blog_punctuation.py. Commits use a temporary repo."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from check_blog_punctuation import findings


ROOT = Path(__file__).resolve().parents[1]


class PunctuationTests(unittest.TestCase):
    def check_lines(self, text, expected, name="post.md"):
        problems = list(findings(Path(name), text))
        self.assertEqual([n for n, _, _ in problems], expected, problems)

    def test_lists_titles_captions_and_entities(self):
        self.check_lines(
            "---\ntitle: 입력·처리·출력\ndescription: CPU &middot; GPU\n---\n"
            "## Input — Output\n그림 1&#183;그림 2\n"
            "가ㆍ나\n[A](url) · [B](url)\n`train`·`test`\n"
            "| 27·29일 | 1·2편 |\n<figcaption>측정&ndash;계산</figcaption>\n"
            "0.68--0.75\n<img alt='read · write'>\nA·B·C\n"
            "{: #table style=\"--label1: '제출·역할'\"}\nW = 10 nm · H = 8 nm\n",
            [2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])

    def test_preserve_math_and_units(self):
        self.check_lines(
            "x · y, 2·3, a·b, k·p, min(·), y₀·2^n, cos(2π·3t), O(n·n!)\n"
            "1 + 2·0 + 4·1 = 5, −2, 1-3\n"
            "kΩ·V입니다. 2 N·m, kg·m², 30 mW·ps, joule·second, µA · ps / fF\n"
            "1.5kΩ·V, 10kg·m, 30mW·ps, kg·m^2·s⁻², a·b·c\n"
            r"$a·b·c$ and \(alpha · beta\) and $$ab—cd$$" "\n"
            "$$\nX_{ab} · Y_{cd}\n$$\n"
            "\\[\nA — B\n\\]\n\\begin{aligned}\nlongname · other\n\\end{aligned}\n"
            "<math>abc · xyz</math>\n", [])

    def test_mixed_prose_and_protected_spans(self):
        self.check_lines("`A — B` 주제·목록\n$x · y$ 뒤 — 설명\n"
                         "수식 $a·b$ 뒤의 학습·평가\n[CPU·GPU](https://a.b/c—d)\n"
                         r"\[alpha·beta\] and A &mdash; B" "\n", [1, 2, 3, 4, 5])

    def test_markdown_syntax_and_code(self):
        self.check_lines(
            "---\ntitle: 한글/영문\n---\n| A | B |\n| --- | --- |\n"
            "https://example.org/3--5\n[ref]: /a—b\n[링크](/a·b)\n{: id=\"a--b\"}\n"
            "```python\nprint('안·밖 — 예시')\n```\n~~~text\na — b\n~~~\n"
            "`raw·code`, ``one—two``, <code>CMD — option</code>\n"
            "<!-- input·output -->\nRun git --help\n", [])

    def test_ui_and_figure_labels(self):
        self.check_lines("en: 'A &mdash; B'\nko: 입력·출력\n", [1, 2], "_data/ui.yml")
        self.check_lines('{"title":"compute · memory"}', [1], "_data/sidebar.json")
        self.check_lines("<text>A – B</text>", [1], "diagram.svg")
        self.check_lines("label = 'kg·m²'\nlabel = 'tests—results'", [2], "plot.py")
        self.check_lines("labels.join('·')", [1], "template.js")
        self.check_lines("join(' · ')\nconst marker = '·';\njoin(' – ')\n"
                         "const note = 'cos(2π·3t)';\n"
                         r"label = 'read\u00b7write';" "\n"
                         "msg = `${title} · ${author}`;\nmsg = `${a} — ${b}`;",
                         [1, 3, 5, 6, 7], "lab.js")

    def test_notebook_skips_code_and_outputs(self):
        notebook = {"cells": [
            {"cell_type": "code", "source": ["X·Y"], "outputs": ["A — B"]},
            {"cell_type": "markdown", "source": ["N·m\n", "학습·검증\n"]},
        ]}
        self.check_lines(json.dumps(notebook), ["cell 2:2"], "example.ipynb")


class HookTests(unittest.TestCase):
    def git(self, *args, success=True):
        result = subprocess.run(["git", *args], cwd=self.repo, env=self.env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stderr)
        return result.stderr if not success else result.stdout

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.repo = Path(temp.name)
        self.env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        self.env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        self.git("init", "-q")
        self.git("config", "user.name", "Test")
        self.git("config", "user.email", "test@example.invalid")
        for name in [".githooks/pre-commit", "tools/check_blog_punctuation.py"]:
            (self.repo / name).parent.mkdir()
            shutil.copy2(ROOT / name, self.repo / name)
        self.git("config", "core.hooksPath", ".githooks")
        self.name = "_posts/한글 시험.md"
        self.path = self.repo / self.name
        self.path.parent.mkdir()

    def stage(self, text):
        self.path.write_text(text, encoding="utf-8")
        self.git("add", "--", self.name)

    def test_staged_content_only_and_no_rewrites(self):
        self.stage("제목\n학습·검증\n")
        self.path.write_text("수정한 작업본\n", encoding="utf-8")
        previous = self.git("write-tree")
        error = self.git("commit", "-qm", "bad staged text", success=False)
        self.assertIn(self.name + ":2", error)
        self.assertEqual(self.git("write-tree"), previous)
        self.assertEqual(self.path.read_text(encoding="utf-8"), "수정한 작업본\n")
        self.stage("수식 $a·b$와 단위 N·m\n")
        self.path.write_text("아직 추가하지 않은 — 문구", encoding="utf-8")
        self.git("commit", "-qm", "clean index")
        self.assertEqual(self.git("show", "HEAD:" + self.name), "수식 $a·b$와 단위 N·m\n")

    def test_multiline_context_partial_commit_and_deletion(self):
        self.stage("$$\na=b\n$$\n")
        self.git("commit", "-qm", "base")
        self.stage("$$\nforce · distance\n$$\n")
        self.git("commit", "-qm", "formula")
        self.path.write_text("$$\nforce · distance\n$$\n제목 — 부제\n", encoding="utf-8")
        self.assertIn(self.name + ":4", self.git("commit", "-qm", "bad", "--", self.name, success=False))
        self.git("rm", "-qf", self.name)
        self.git("commit", "-qm", "delete")

    def test_unchanged_quotation_and_duplicate(self):
        self.stage("exact quote — verbatim\n")
        self.git("-c", "core.hooksPath=.unused", "commit", "-qm", "existing source")
        self.stage("intro\nexact quote — verbatim\n")
        self.git("commit", "-qm", "move unchanged quote")
        self.stage("intro\nexact quote — verbatim\nexact quote — verbatim\n")
        self.assertIn(self.name + ":3", self.git("commit", "-qm", "duplicate", success=False))


if __name__ == "__main__":
    unittest.main()
