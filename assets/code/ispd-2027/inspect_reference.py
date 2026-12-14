"""Analyze the organizer's public CSVs from the ISPD27-Contest checkout root.

This reads trusted Python code from the checkout. No launch, edits, or certification.
Verified against d8c5a39b0ca15f7b7cd516db3e1ab536946695d0 file versions.
"""
from pathlib import Path
import json
import math
import sys

evaluator = Path("evaluator").resolve()
if not (evaluator / "score.py").is_file():
    raise SystemExit("Run from the root of the trusted public ISPD27-Contest checkout.")
sys.path.insert(0, str(evaluator))
from score import calculate, read_summary

cases = ("aes", "aes/scan", "jpeg", "jpeg/scan", "nyuzi", "coralnpu")
config = json.loads((evaluator / "config/scoring_config.json").read_text())
print("Public data only |", config["status"], "| runtime held at reference | no certification")
print("case         input-H    ref-H    setup    power      ERC   ref-Q0   sec-cost")
for case in cases:
    directory = evaluator / "reference_results" / case
    identity, base = read_summary(directory / "baseline.csv")
    ref_id, ref = read_summary(directory / "resizer.csv")
    if identity != ref_id:
        raise ValueError(f"Different scenarios in {case}")
    times = json.loads((directory / "runtimes.json").read_text())
    # Eliminate the time component in a private in-memory calculation only.
    times.update(tool_s=times["reference_tool_s"], flow_s=times["reference_flow_s"])
    initial = calculate(base, base, ref, config, times)
    result = calculate(base, ref, ref, config, times)
    parts = result["components"]
    setup = math.fsum(
        scene["weight"] * scene["weighted_terms"][k]
        for scene in result["scenarios"].values()
        for k in ("setup_wns", "setup_tns")
    )
    power = parts["ppa"] - setup
    # Marginal penalty if both measured times increase by one second.
    cost = sum(config["weights"][k + "_runtime"] / times[k + "_s"] for k in ("tool", "flow"))
    vals = (initial["components"]["hold_penalty"], parts["hold_penalty"], setup,
            power, parts["erc_penalty"], result["score"])
    print(f"{case:11}", " ".join(f"{v:8.4f}" for v in vals), f"{cost:10.7f}")
    if "--details" in sys.argv:
        print(f"  Q0(B) {initial['score']:.6f}  Q0(R) {result['score']:.6f}  "
              f"Q0(R) - Q0(B) {result['score'] - initial['score']:+.6f}")
        for name, row in initial["scenarios"].items():
            terms = row["weighted_terms"]
            hold = row["hold_weight"] * (terms["hold_wns"] + terms["hold_tns"])
            print(f"  {name:8}  input hold cost {hold:.7f}  "
                  f"reference setup WNS {ref[name]['setup_wns_ns']:.6f} ns")
        print("  reference components", parts)
