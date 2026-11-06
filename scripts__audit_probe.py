"""Audit probe 1: determinism (same ckpt twice) and OOM mitigation for physics models.

Answers two questions the audit document must answer:
  (a) Is evaluation deterministic on this machine, i.e. does the same checkpoint
      reproduce the same numbers twice?
  (b) Why did M1/M3/M4/R0 exit early in the first re-run, and can they be recovered
      under a tighter memory setting?
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

TREE = Path(r"E:\Projects\_verify_tree")
CKPT = Path(r"E:\Projects\20260522-4DVarNets-sea-current\checkpoints")
OUT = Path(r"E:\Projects\_verify\audit")
OUT.mkdir(parents=True, exist_ok=True)


def evaluate(mid: str, tag: str, env_extra: dict | None = None) -> dict:
    dst = OUT / f"{mid}-{tag}.json"
    log = OUT / f"{mid}-{tag}.log"
    if dst.exists() and dst.stat().st_size > 500:
        return {"status": "cached", "path": str(dst)}
    env = os.environ.copy()
    env["PYTHONPATH"] = str(TREE)
    if env_extra:
        env.update(env_extra)
    cmd = [
        sys.executable, "-u", "scripts/evaluate.py",
        "--config", "config/default.yaml",
        "--ckpt", str(CKPT / f"4dvarnet-{mid}-s0-best.pt"),
        "--source", "natl60",
        "--crop-size", "96",
        "--batch-size", "1",
        "--device", "cuda",
        "--out", str(dst),
    ]
    t0 = time.time()
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, cwd=str(TREE), env=env, stdout=fh, stderr=subprocess.STDOUT)
    return {
        "status": "ok" if proc.returncode == 0 else f"exit_{proc.returncode}",
        "seconds": round(time.time() - t0, 1),
        "path": str(dst) if dst.exists() else None,
        "log": str(log),
    }


MEM_ENV = {
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:64",
}


def main() -> None:
    report: dict = {"determinism": {}, "memory_recovery": {}}

    print("[1] determinism: B2 twice", flush=True)
    a = evaluate("B2", "det_a")
    b = evaluate("B2", "det_b")
    report["determinism"] = {"run_a": a, "run_b": b}
    if a.get("path") and b.get("path"):
        ja = json.loads(Path(a["path"]).read_text(encoding="utf-8"))
        jb = json.loads(Path(b["path"]).read_text(encoding="utf-8"))
        report["determinism"]["tau_uv_a"] = ja["model"]["tau_uv"]
        report["determinism"]["tau_uv_b"] = jb["model"]["tau_uv"]
        report["determinism"]["identical"] = ja["model"] == jb["model"]
        print(f"    a={ja['model']['tau_uv']:.6f} b={jb['model']['tau_uv']:.6f} "
              f"identical={report['determinism']['identical']}", flush=True)

    for mid in ["M1", "M3", "M4", "R0"]:
        print(f"[2] memory recovery: {mid}", flush=True)
        r = evaluate(mid, "memfix", MEM_ENV)
        report["memory_recovery"][mid] = r
        print(f"    -> {r['status']}", flush=True)

    (OUT / "audit_probe.json").write_text(
        json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    print("\nWrote", OUT / "audit_probe.json")


if __name__ == "__main__":
    main()
