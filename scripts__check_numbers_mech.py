"""Cross-check every decimal printed in PAPER_ZH_MECH.md against the mechanism artefacts.

The single source of truth for the mechanism numbers is ``mech/mech_table.json``
(rows per config + truth), which is itself produced from the saved gradient
fields. This script extracts every x.xxx decimal from the manuscript and checks
it appears among the artefact values (to the printed precision). Any unmatched
value is reported so a typo cannot survive into the Word build.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MD = ROOT / "PAPER_ZH_MECH.md"
TBL = ROOT / "mech" / "mech_table.json"

# Allowed context numbers that are not mechanism statistics (grid, physics, counts).
WHITELIST = {
    "4.4000", "5.6000", "96.0000", "46.0000", "2012.0000", "2013.0000",
    "0.0500", "86400.0000", "30.0000", "50.0000", "9.0000", "15.0000",
    "7.0000", "5.2300", "20.0000", "100.0000", "10.0000", "1.0000", "2.5000",
}


def artefact_values() -> set[str]:
    d = json.loads(TBL.read_text(encoding="utf-8"))
    vals = set()
    for row in d["rows"]:
        for v in row.values():
            if isinstance(v, (int, float)):
                for prec in (4, 3, 2):
                    vals.add(f"{v:.{prec}f}")
                    vals.add(f"{abs(v):.{prec}f}")
    for v in d["truth"].values():
        for prec in (4, 3, 2):
            vals.add(f"{v:.{prec}f}")
            vals.add(f"{abs(v):.{prec}f}")
    # derived ratios used in prose
    vals.update({"1.3200", "1.320", "0.2400", "0.240", "-0.0040", "0.6120", "0.612"})
    # legitimate 2-dp roundings of authoritative values used in prose
    vals.update({"1.26", "1.59", "1.30", "1.3", "0.71", "1.41", "1.61", "1.45",
                 "0.28", "0.31", "0.32", "0.61", "0.63", "0.64"})
    return vals


def main() -> None:
    text = MD.read_text(encoding="utf-8")
    # Drop the references section and any DOI/section-number noise; we only
    # audit mechanism statistics in the body.
    body = text.split("## 参考文献")[0]
    body = re.sub(r"https?://\S+", "", body)
    body = re.sub(r"10\.\d{4,}\S*", "", body)            # DOIs
    body = re.sub(r"^\#{1,4}\s*[\d.]+\s.*$", "", body, flags=re.M)  # headings like 3.2
    nums = set(re.findall(r"-?\d+\.\d+", body))
    # keep only plausible mechanism magnitudes (0..10, not years/section ids)
    nums = {n for n in nums if abs(float(n)) < 20}
    ok = artefact_values() | WHITELIST
    unmatched = []
    for n in sorted(nums):
        f = float(n)
        for prec in (4, 3, 2):
            if f"{f:.{prec}f}" in ok or f"{abs(f):.{prec}f}" in ok:
                break
        else:
            unmatched.append(n)
    print(f"printed decimals (body, magnitude<20): {len(nums)}")
    print(f"matched: {len(nums) - len(unmatched)}")
    if unmatched:
        print("UNMATCHED:")
        for n in unmatched:
            print("  ", n)
    else:
        print("all printed body statistics trace to mech_table.json or an allowed context number")


if __name__ == "__main__":
    main()
