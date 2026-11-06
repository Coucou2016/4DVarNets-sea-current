"""Regenerate the Chinese manuscript figures from post_p0 artefacts only.

Writes flat PNG/PDF files at the repository root so the intentionally flat
layout stays intact:
  fig_zh_tau.png        tau_uv per config, seed points + geostrophic line
  fig_zh_rmse_uv.png    rmse_uv per config
  fig_zh_rmse_ssh.png   rmse_ssh per config
  fig_zh_sens.png       SST coarsening sensitivity, B2 vs M3
  fig_zh_strain.png     strain-binned rmse_uv, B2 vs M3
  fig_zh_curves.png     training/validation curves, seed 0
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    import scienceplots  # noqa: F401
    plt.style.use(["science", "no-latex"])
except Exception:
    pass

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.linewidth": 0.7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ROOT = Path(__file__).resolve().parent
IDS = ["B1", "B2", "M1", "M2", "M3", "M4", "R0"]

C_BASE = "#4C6EF5"
C_SQG = "#E8590C"
C_GEO = "#868E96"
COLOURS = {
    "B1": C_BASE, "B2": C_BASE, "M2": "#2F9E44",
    "M1": C_SQG, "M3": "#7048E8", "M4": "#C2255C",
    "R0": C_GEO,
}


def load_metrics(mid: str, seed: int) -> dict:
    p = ROOT / f"results__post_p0__metrics_{mid}-s{seed}.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _series(key: str) -> tuple[list, list, dict]:
    means, sds, per_seed = [], [], {}
    for mid in IDS:
        vals = [load_metrics(mid, s)["model"][key] for s in (0, 1, 2)]
        means.append(float(np.mean(vals)))
        sds.append(float(np.std(vals, ddof=1)))
        per_seed[mid] = vals
    return means, sds, per_seed


def fig_metric(key: str, ylabel: str, fname: str, ylim: tuple[float, float],
               geo_key: str | None = None, fmt: str = "{:.4f}") -> None:
    means, sds, per_seed = _series(key)
    fig, ax = plt.subplots(figsize=(5.2, 2.9))
    x = np.arange(len(IDS))
    ax.bar(x, means, yerr=sds, capsize=3,
           color=[COLOURS[m] for m in IDS], alpha=0.85,
           edgecolor="black", linewidth=0.6, error_kw={"lw": 0.8})
    for i, mid in enumerate(IDS):
        ax.plot(np.full(3, x[i]), per_seed[mid], "o", ms=2.4,
                color="black", alpha=0.55, zorder=3)
    if geo_key is not None:
        geo = load_metrics("B2", 0)["geostrophic"][geo_key]
        ax.axhline(geo, ls="--", lw=1.0, color=C_GEO)
        ax.text(len(IDS) - 0.45, geo + (ylim[1] - ylim[0]) * 0.02,
                "geostrophic " + fmt.format(geo), ha="right", va="bottom",
                fontsize=7.5, color=C_GEO)
    ax.set_xticks(x)
    ax.set_xticklabels(IDS)
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    fig.savefig(ROOT / fname)
    fig.savefig(ROOT / fname.replace(".png", ".pdf"))
    plt.close(fig)


def fig_sens() -> None:
    d = json.loads(
        (ROOT / "results__post_p0__sensitivity__sensitivity_summary.json").read_text(encoding="utf-8")
    )
    factors = [1, 4, 8]
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    for mid, marker in [("B2", "o"), ("M3", "s")]:
        ys = []
        for f in factors:
            for e in d["sst_coarsening"]:
                if mid in e["ckpt"] and e["sst_factor"] == f and e["mask_keep_every"] == 1:
                    ys.append(e["model"]["tau_uv"])
        ax.plot(factors, ys, marker=marker, ms=4, lw=1.3, color=COLOURS[mid], label=mid)
        for f, y in zip(factors, ys):
            ax.annotate(f"{y:.3f}", (f, y), textcoords="offset points", xytext=(0, 5),
                        ha="center", fontsize=7)
    ax.set_xlabel("SST coarsening factor")
    ax.set_ylabel(r"Explained variance $\tau_{uv}$")
    ax.set_xticks(factors)
    ax.set_xticklabels(["1\n(native)", "4\n($\\sim$0.2$^\\circ$)", "8\n($\\sim$0.4$^\\circ$)"],
                       fontsize=8)
    ax.grid(alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "fig_zh_sens.png")
    fig.savefig(ROOT / "fig_zh_sens.pdf")
    plt.close(fig)


def fig_strain() -> None:
    d = json.loads(
        (ROOT / "results__post_p0__sensitivity__sensitivity_summary.json").read_text(encoding="utf-8")
    )
    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    w = 0.36
    for i, e in enumerate(d["strain_binning"]):
        vals = [e["rmse_uv_low_strain"], e["rmse_uv_high_strain"]]
        ax.bar(np.arange(2) + (i - 0.5) * w, vals, width=w,
               color=COLOURS[e["model"]], alpha=0.85, edgecolor="black",
               linewidth=0.6, label=e["model"])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Low strain", "High strain"])
    ax.set_ylabel(r"$\mathrm{rmse}_{uv}$")
    ax.grid(axis="y", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "fig_zh_strain.png")
    fig.savefig(ROOT / "fig_zh_strain.pdf")
    plt.close(fig)


def fig_curves() -> None:
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for mid in ["B2", "M1", "M3", "M4"]:
        hist = json.loads((ROOT / f"checkpoints__history-{mid}-s0.json").read_text(encoding="utf-8"))
        ep = [h["epoch"] for h in hist]
        ax[0].plot(ep, [h["train"] for h in hist], "-o", ms=2.6, lw=1.1,
                   color=COLOURS[mid], label=mid)
        ax[1].plot(ep, [h["val"] for h in hist], "-s", ms=2.6, lw=1.1,
                   color=COLOURS[mid], label=mid)
    ax[0].set_xlabel("Epoch")
    ax[1].set_xlabel("Epoch")
    ax[0].set_ylabel("Training loss")
    ax[1].set_ylabel("Validation loss")
    for a in ax:
        a.grid(alpha=0.25, lw=0.5)
        a.legend(frameon=False, fontsize=8)
    ax[0].set_title("(a) Training", fontsize=9)
    ax[1].set_title("(b) Validation", fontsize=9)
    fig.savefig(ROOT / "fig_zh_curves.png")
    fig.savefig(ROOT / "fig_zh_curves.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_metric("tau_uv", r"Explained variance $\tau_{uv}$", "fig_zh_tau.png",
               (0.82, 0.935), geo_key="tau_uv")
    fig_metric("rmse_uv", r"$\mathrm{rmse}_{uv}$", "fig_zh_rmse_uv.png",
               (0.12, 0.20), geo_key="rmse_uv")
    fig_metric("rmse_ssh", r"$\mathrm{rmse}_{\mathrm{ssh}}$ (m)", "fig_zh_rmse_ssh.png",
               (0.04, 0.065), geo_key="rmse_ssh", fmt="{:.4f}")
    fig_sens()
    fig_strain()
    fig_curves()
    print("figures written to", ROOT)
