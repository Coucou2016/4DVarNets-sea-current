"""Sequential re-evaluation of post_p0 seed-0 checkpoints, then compare to archived JSON.

Writes fresh metrics to E:/Projects/_verify/reverify/<ID>-s0.json and a comparison
table to E:/Projects/_verify/reverify/comparison.json so the audit document can
quote an independent reproduction instead of the archived numbers alone.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

TREE = Path(r"E:\Projects\_verify_tree")
CKPT_DIR = Path(r"E:\Projects\20260522-4DVarNets-sea-current\checkpoints")
ARCHIVE = Path(r"E:\Projects\20260522-4DVarNets-sea-current")
OUT = Path(r"E:\Projects\_verify\reverify")
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["B1", "B2", "M1", "M2", "M3", "M4", "R0"]
KEYS = ["tau_uv", "rmse_uv", "rmse_ssh", "tau_vort", "tau_strain", "tau_div"]


def run_one(mid: str) -> dict:
    ckpt = CKPT_DIR / f"4dvarnet-{mid}-s0-best.pt"
    dst = OUT / f"{mid}-s0.json"
    if dst.exists() and dst.stat().st_size > 500:
        return {"status": "cached", "path": str(dst)}
    if not ckpt.exists():
        return {"status": "missing_ckpt", "ckpt": str(ckpt)}
    cmd = [
        sys.executable, "-u", "scripts/evaluate.py",
        "--config", "config/default.yaml",
        "--ckpt", str(ckpt),
        "--source", "natl60",
        "--crop-size", "96",
        "--device", "cuda",
        "--out", str(dst),
    ]
    log = OUT / f"{mid}-s0.log"
    t0 = time.time()
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(TREE), stdout=fh, stderr=subprocess.STDOUT)
    return {
        "status": "ok" if proc.returncode == 0 else f"exit_{proc.returncode}",
        "seconds": round(time.time() - t0, 1),
        "path": str(dst) if dst.exists() else None,
        "log": str(log),
    }


def main() -> None:
    results = {}
    for mid in MODELS:
        print(f"[{time.strftime('%H:%M:%S')}] {mid} ...", flush=True)
        results[mid] = run_one(mid)
        print(f"    -> {results[mid]['status']}", flush=True)

    comparison = {"runs": results, "metrics": {}}
    for mid in MODELS:
        fresh_p = OUT / f"{mid}-s0.json"
        arch_p = ARCHIVE / f"results__post_p0__metrics_{mid}-s0.json"
        if not (fresh_p.exists() and arch_p.exists()):
            continue
        fresh = json.loads(fresh_p.read_text(encoding="utf-8"))
        arch = json.loads(arch_p.read_text(encoding="utf-8"))
        row = {"archived": {}, "reverified": {}, "abs_diff": {}}
        for k in KEYS:
            a = arch.get("model", {}).get(k)
            b = fresh.get("model", {}).get(k)
            row["archived"][k] = a
            row["reverified"][k] = b
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                row["abs_diff"][k] = round(abs(a - b), 6)
        row["flags_match"] = arch.get("flags") == fresh.get("flags")
        row["ckpt_epoch"] = {"archived": arch.get("ckpt_epoch"), "reverified": fresh.get("ckpt_epoch")}
        comparison["metrics"][mid] = row

    (OUT / "comparison.json").write_text(
        json.dumps(comparison, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== comparison (tau_uv) ===")
    for mid, row in comparison["metrics"].items():
        a = row["archived"]["tau_uv"]
        b = row["reverified"]["tau_uv"]
        print(f"{mid}: archived={a:.4f} reverified={b:.4f} diff={row['abs_diff']['tau_uv']:.4f}")
    print("\nWrote", OUT / "comparison.json")


if __name__ == "__main__":
    main()
