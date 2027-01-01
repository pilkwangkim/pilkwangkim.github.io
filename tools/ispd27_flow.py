"""Files and decision paths in the ISPD 2027 tutorial."""

from ispd27_art import AMBER, BLUE, GRID, INK, MINT, MUTED, PALE, SAND, SKY, TEAL, WHITE, Fig


def _mid(f, x, y, t, c=INK, size=18, w=560):
    f.text(x, y, t, size, c, "middle", w)


def _file(f, x, y, c=BLUE):
    """A folded page, 20 by 26."""
    f.path(f"M{x} {y}h13l7 7v19h-20Z M{x + 13} {y}v7h7", c, 1.6, WHITE)
    f.path(f"M{x + 5} {y + 13}h10m-10 5h8", c, 1.5)


def _folder(f, x, y, c=BLUE, bg=SKY):
    f.path(f"M{x} {y}h10l4 4h15v17h-29Z", c, 1.65, bg)
    f.line(x, y + 7, x + 29, y + 7, c, 1.6)


def _check(f, x, y, c=TEAL):
    f.circle(x, y, 11, MINT, c, 1.5)
    f.path(f"M{x - 5} {y}l3.5 3.5 7-8", c, 2.15)


def _clock(f, x, y):
    f.circle(x, y, 11, WHITE, BLUE, 1.8)
    f.path(f"M{x} {y - 6}v6l5 3", BLUE, 2)


def toolchain():
    f = Fig("toolchain", 470, "OPENROAD", "Who chooses the edit?")
    f.rect(16, 86, 508, 368)
    _folder(f, 36, 106)
    f.text(82, 123, "Placed circuit, libraries and constraints", 18, INK, weight=560)
    f.arrow(50, 136, 50, 161, TEAL)
    f.rect(32, 165, 186, 128, MINT, r=4)
    f.rect(319, 165, 189, 128, SKY, r=4)
    f.text(46, 192, "Your optimizer", 19, TEAL, weight=680)
    f.text(333, 192, "OpenROAD", 19, BLUE, weight=680)
    for i, (edit, tool) in enumerate(
        [("Try a change", "OpenDB"), ("Check timing", "Routing and RC"), ("Keep or undo", "OpenSTA")]
    ):
        y = 222 + i * 27
        f.text(46, y, edit, 17, INK)
        f.text(333, y, tool, 17, INK)
    f.arrow(221, 208, 316, 208, BLUE, 2.25)
    f.arrow(316, 250, 221, 250, TEAL, 2.25)
    _mid(f, 268, 197, "Query", BLUE, 16)
    _mid(f, 268, 273, "Result", TEAL, 16)
    f.arrow(50, 295, 50, 317, TEAL)
    _file(f, 40, 327, TEAL)
    f.text(75, 347, "DEF", 18, TEAL, weight=650)
    _file(f, 151, 327, TEAL)
    f.text(186, 347, "Verilog", 18, TEAL, weight=650)
    f.text(499, 347, "One saved design", 17, MUTED, "end")
    f.arrow(50, 361, 50, 388, TEAL)
    f.line(76, 375, 503, 375, GRID, 1)
    _check(f, 50, 413)
    f.text(75, 419, "Contest scripts", 19, INK, weight=650)
    f.text(499, 419, "Validate, measure, score", 17, MUTED, "end")
    f.save()


def local_flow():
    f = Fig("local-flow", 439, "WORKSPACE", "One directory, two views")
    f.rect(16, 86, 508, 337)
    f.text(35, 117, "Host", 17, MUTED)
    f.text(356, 117, "Container", 17, MUTED)
    f.text(35, 150, "ispd27-work/", 21, TEAL, weight=650)
    f.text(356, 150, "/work/", 21, BLUE, weight=650)
    f.arrow(191, 142, 332, 142, BLUE, 2.25)
    _mid(f, 262, 133, "mount", MUTED, 16)
    f.path("M49 167V348", GRID, 2)
    for i, (name, contents) in enumerate(
        [
            ("inspect_reference.py", ("Optional CSV check",)),
            ("ISPD27-Contest/", ("Inputs + evaluator",)),
            ("solution/", ("Empty at first", "Later: optimizer + run.sh")),
            ("runs/session.*/", ("New results",)),
        ]
    ):
        y = 192 + 52 * i
        f.path(f"M49 {y - 11}q0 11 11 11h11", GRID, 2)
        if not i:
            _file(f, 82, y - 13, TEAL)
        else:
            _folder(f, 77, y - 10)
        f.text(117, y + 6, name, 17, INK, weight=570)
        for j, line in enumerate(contents):
            f.text(304, y + 6 + 20 * j - 10 * (len(contents) - 1), line, 17, MUTED)
        if i < 3:
            f.line(117, y + 26, 503, y + 26, GRID, 1)
    f.path("M92 363v20q0 8 8 8h9", GRID, 1.8)
    f.text(117, 397, "input/summary.csv, input/final_timing/", 17, BLUE)
    f.save()


def timing_report():
    f = Fig("timing-report", 434, "PUBLIC AES  /  CROSS-CHECK", "From endpoints.tsv to WNS and TNS")
    f.rect(16, 86, 508, 332)
    for x, field, expr in [
        (110, "$1   Scene", "BC"),
        (270, "$2   Check", "hold"),
        (430, "$5   Slack", "< 0 ps"),
    ]:
        _mid(f, x, 116, field, MUTED, 17)
        _mid(f, x, 149, expr, BLUE, 21, 650)
    for x in (190, 350):
        f.line(x, 103, x, 151, GRID, 1)
    f.path("M110 164v12H430v-12 M270 164V176", BLUE, 1.8)
    f.arrow(270, 176, 270, 197, BLUE)
    _mid(f, 270, 223, "195 violating endpoints", INK, 21, 660)
    f.path("M270 236V248M144 248H396", TEAL, 1.8)
    for x, op, val, total in [
        (144, "Minimum", "−18.568 ps", "WNS   −0.018568 ns"),
        (396, "Sum", "−1,379.746 ps", "TNS   −1.379746 ns"),
    ]:
        f.arrow(x, 248, x, 268, TEAL)
        _mid(f, x, 290, op, TEAL, 18, 620)
        _mid(f, x, 319, val, INK, 20)
        _mid(f, x, 349, "÷ 1,000", MUTED, 17)
        f.rect(x - 114, 362, 228, 41, MINT, r=3)
        _mid(f, x, 388, total, TEAL, 18, 670)
    f.save()


def checkpoint():
    f = Fig("checkpoint", 407, "VERIFICATION", "Which files survive a trial?")
    f.rect(16, 86, 508, 305)
    for x, tag, pair, c, bg in [(37, "Parent", "A", BLUE, SKY), (321, "Trial copy", "B", AMBER, SAND)]:
        _folder(f, x, 105, c, bg)
        f.text(x + 43, 122, tag, 18, c, weight=670)
        f.path(f"M{x + 14} 132v47q0 6 6 6h13M{x + 14} 150h19", GRID, 1.8)
        for j, ext in enumerate(["def", "v"]):
            _file(f, x + 40, 137 + 35 * j, c)
            f.text(x + 72, 156 + 35 * j, f"{pair}.{ext}", 18, INK)
        f.text(x + 39, 222, "Hashes for " + pair, 16, MUTED)
    f.arrow(209, 164, 306, 164, AMBER)
    _mid(f, 258, 152, "Edit", AMBER, 17)
    f.arrow(409, 230, 409, 252, AMBER)
    f.rect(37, 253, 466, 44, PALE, GRID, 4, 1.1)
    _mid(f, 270, 281, "Reload, route and verify B", INK, 19, 620)
    for x, name, desc, c in [
        (150, "Reject", "Keep A.def + A.v", BLUE),
        (390, "Accept", "Use B.def + B.v", TEAL),
    ]:
        f.arrow(x, 298, x, 321, c)
        _mid(f, x, 342, name, MUTED, 17)
        _mid(f, x, 371, desc, c, 19, 650)
    f.save()


def launcher():
    f = Fig("launcher", 422, "EVALUATION", "Two timers for one submission")
    f.rect(16, 86, 508, 320)
    _clock(f, 48, 114)
    f.text(70, 120, "run_submission.py", 18, INK, weight=620)
    f.text(502, 120, "Flow time", 18, BLUE, "end", 620)
    f.path("M37 151v-10H503v10", BLUE, 1.8)
    for x, w, head, desc, bg, c in [
        (37, 157, "run.sh", "Tool time", MINT, TEAL),
        (197, 306, "Evaluate DEF + Verilog", "Legality, routing, STA", SKY, BLUE),
    ]:
        f.rect(x, 162, w, 68, bg, r=3)
        _mid(f, x + w / 2, 189, head, c, 18, 650)
        _mid(f, x + w / 2, 214, desc, INK, 17)
    f.arrow(350, 231, 350, 253, BLUE)
    for x, files, c in [
        (126, ("baseline.csv", "resizer.csv"), MUTED),
        (350, ("summary.csv", "runtimes.json"), BLUE),
    ]:
        for j, t in enumerate(files):
            _mid(f, x, 276 + j * 25, t, c, 17)
    f.path("M126 313v15H350v-15", INK, 1.8)
    f.arrow(126, 328, 126, 350)
    _mid(f, 126, 378, "score.py", INK, 19, 650)
    f.arrow(184, 372, 260, 372, TEAL, 2.25)
    _file(f, 283, 358, TEAL)
    f.text(320, 378, "score.json", 19, TEAL, weight=650)
    f.save()


def policy():
    f = Fig("policy", 475, "CONTROLLED EXPERIMENT", "Which edit gets a timing check?")
    f.rect(16, 86, 508, 373)
    _mid(f, 270, 118, "Same circuit and candidate edits", INK, 19, 610)
    for x, t in [(221, "A"), (270, "B"), (319, "C")]:
        f.circle(x, 151, 16, SKY, BLUE, 1.4)
        _mid(f, x, 157, t, BLUE, 17, 635)
        f.line(x, 167, x, 184, BLUE, 1.8)
    f.line(110, 184, 430, 184, BLUE, 1.8)
    for i, (rule, detail) in enumerate(
        [("Fixed", "Static rule"), ("Adaptive", "Use feedback"), ("Learned", "Model score")]
    ):
        x = 110 + 160 * i
        if i:
            f.line(x - 80, 216, x - 80, 339, GRID, 1)
        f.arrow(x, 184, x, 206, BLUE)
        _mid(f, x, 233, rule, BLUE, 19, 650)
        _mid(f, x, 259, detail, MUTED, 17)
        f.arrow(x, 274, x, 294, TEAL)
        _check(f, x - 44, 319)
        _mid(f, x + 16, 325, "Verify", TEAL, 18, 620)
        f.line(x, 345, x, 362, TEAL, 1.8)
    f.line(110, 362, 430, 362, TEAL, 1.8)
    f.arrow(270, 362, 270, 383, TEAL)
    _mid(f, 270, 409, "Compare at equal verification budgets", TEAL, 19, 650)
    _mid(f, 270, 437, "Score change, rejections, elapsed time", MUTED, 17)
    f.save()


def delivery():
    f = Fig("delivery", 462, "SUBMISSION", "Test and submit the same SIF")
    f.rect(16, 86, 508, 360)
    _file(f, 114, 104)
    _mid(f, 287, 125, "One SIF image (≤ 64 GiB)", BLUE, 21, 660)
    # The evaluation outputs do not feed either submission step.
    f.path("M270 139V152 M147 152H393", BLUE, 2)
    for x in (147, 393):
        f.arrow(x, 152, x, 174, BLUE, 2)
    f.line(270, 180, 270, 427, GRID, 1.1)
    _mid(f, 147, 200, "Run offline", INK, 20, 660)
    _mid(f, 147, 231, "/opt/run.sh", BLUE, 19, 650)
    for i, flag in enumerate(("--design", "--platform", "--output")):
        y = 261 + 25 * i
        f.path(f"M92 {y - 20}V{y - 5}H104", GRID, 1.9)
        f.text(114, y, flag, 18, INK, weight=550)
    f.arrow(147, 323, 147, 349, BLUE, 2)
    for y, name in ((379, "output.def"), (416, "output.v")):
        _file(f, 78, y - 20)
        f.text(115, y, name, 18, INK, weight=600)
    _mid(f, 393, 200, "Submit", INK, 20, 660)
    f.arrow(393, 244, 393, 216, TEAL, 2.3)
    f.path("M377 239v10h32v-10", TEAL, 2)
    _mid(f, 393, 277, "Upload the SIF", TEAL, 19, 660)
    _mid(f, 393, 302, "Team HTTPS link", MUTED, 17)
    f.line(305, 319, 481, 319, GRID, 1.1)
    f.rect(377, 336, 32, 23, MINT, TEAL, 2, 1.8)
    f.path("M377 337l16 12 16-12", TEAL, 1.8)
    _mid(f, 393, 389, "Email its SHA-512", TEAL, 19, 660)
    _mid(f, 393, 415, "Hash the same file", MUTED, 17)
    f.save()


def draw():
    for render in (toolchain, local_flow, timing_report, checkpoint, launcher, policy, delivery):
        render()
