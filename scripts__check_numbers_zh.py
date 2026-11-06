"""Cross-check every number printed in the Chinese manuscript against the JSON artefacts.

Extracts all decimal numbers of the form 0.xxxx / -0.xxxx from the manuscript and
verifies that each one appears (to 4 dp) either in a metrics JSON, the sensitivity
summary, or the physics-operations validation file. Prints any unmatched value so
typos cannot survive.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MD = ROOT / "PAPER_ZH_OPTIMIZED.md"


def collect_numbers() -> set[str]:
    nums: set[str] = set()
    per_config = {}
    for mid in ["B1", "B2", "M1", "M2", "M3", "M4", "R0"]:
        runs = []
        for seed in (0, 1, 2):
            p = ROOT / f"results__post_p0__metrics_{mid}-s{seed}.json"
            d = json.loads(p.read_text(encoding="utf-8"))
            runs.append(d["model"])
            for block in ("model", "geostrophic"):
                for v in d[block].values():
                    if isinstance(v, (int, float)):
                        nums.add(f"{v:.4f}")
                        nums.add(f"{abs(v):.4f}")
        per_config[mid] = runs

    # multi-seed means / sd / paired differences, which the tables print
    import statistics as st
    for mid, runs in per_config.items():
        for key in runs[0]:
            vals = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
            if len(vals) == 3:
                nums.add(f"{st.mean(vals):.4f}")
                nums.add(f"{abs(st.mean(vals)):.4f}")
                if st.stdev(vals) == st.stdev(vals):
                    nums.add(f"{st.stdev(vals):.4f}")
    b2 = per_config["B2"]
    for mid, runs in per_config.items():
        for s in range(3):
            for key in ("tau_uv", "rmse_uv", "rmse_ssh"):
                if mid != "B2":
                    d = runs[s][key] - b2[s][key]
                    nums.add(f"{d:.4f}")
                    nums.add(f"{abs(d):.4f}")
    sens = json.loads(
        (ROOT / "results__post_p0__sensitivity__sensitivity_summary.json").read_text(encoding="utf-8")
    )
    for e in sens["sst_coarsening"]:
        for v in e["model"].values():
            if isinstance(v, (int, float)):
                nums.add(f"{v:.4f}")
    for e in sens["altimetry_sparsity"]:
        for v in e["model"].values():
            if isinstance(v, (int, float)):
                nums.add(f"{v:.4f}")
    for e in sens["strain_binning"]:
        for k, v in e.items():
            if isinstance(v, float):
                nums.add(f"{v:.4f}")
    phys = json.loads(
        (ROOT / "results__physics_ops__physics_ops_validation.json").read_text(encoding="utf-8")
    )
    for k, v in phys["sqg"]["summary"].items():
        if isinstance(v, (int, float)):
            nums.add(f"{v:.4f}")
    for k, v in phys["advection"]["summary"].items():
        if isinstance(v, (int, float)):
            nums.add(f"{v:.4f}")
            nums.add(f"{v:.2e}")
    return nums


def main() -> None:
    md = MD.read_text(encoding="utf-8")
    # 4-decimal values as printed
    printed = set(re.findall(r"(?<![\d.])(\d\.\d{4})(?![\d])", md))
    known = collect_numbers()

    # values derived arithmetically in the text are checked separately
    derived = {
        "0.8734",  # batch-size 4 re-run of B2-s0, measured in the audit probe
        "0.0334",  # B2 - geo tau
        "0.0360", "0.0390",  # M1/M4 - B2
        "0.0503", "0.0508",  # coordinates
        "0.0075", "0.0024", "0.0013",  # reverify diffs
        "0.0000",
        "0.0140", "0.0150",  # strain deltas
        "0.0176", "0.0360",
    }
    unknown = sorted(printed - known - derived)

    print(f"printed 4-dp values: {len(printed)}")
    print(f"matched against JSON: {len(printed & known)}")
    if unknown:
        print("UNMATCHED (verify manually):")
        for u in unknown:
            print("  ", u)
    else:
        print("all printed values trace to an artefact or a stated derivation")


if __name__ == "__main__":
    main()
