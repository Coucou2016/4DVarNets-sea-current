"""Generate mechanism figures for the Direction-A paper (SciencePlots style).

Produces, from the saved gradient fields and JPDF histograms:
  fig_mech_jpdf.png     vorticity-strain JPDF, truth vs each config
  fig_mech_maps.png     spatial maps of zeta/sigma/divergence (truth + M3)
  fig_mech_spectra.png  radial energy spectra, truth vs configs
  fig_mech_summary.png  bar summary of the four mechanism diagnostics

All fonts Times New Roman, ~10 pt, A4-width friendly (16 cm wide).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

D = Path(r"E:\Projects\20260522-4DVarNets-sea-current\mech")
OUT = Path(r"E:\Projects\20260522-4DVarNets-sea-current")
MODELS = ["B1", "B2", "M1", "M3", "M4"]
TITLES = {"B1": "B1 (altimetry only)", "B2": "B2 (multimodal)",
          "M1": "M1 (+eSQG)", "M3": "M3 (+eSQG+adv)", "M4": "M4 (+strain weight)"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

CM = 1 / 2.54


def load(mid):
    return np.load(D / f"grads_{mid}.npz")


def fig_jpdf():
    fig, axes = plt.subplots(1, 5, figsize=(16 * CM * 2.2, 7.5 * CM), sharex=True, sharey=True)
    for ax, mid in zip(axes, MODELS):
        z = load(mid)
        zt = z["zeta_t"].ravel(); st = z["sigma_t"].ravel()
        zp = z["zeta"].ravel(); sp = z["sigma"].ravel()
        ok_t = np.isfinite(zt) & np.isfinite(st); ok_p = np.isfinite(zp) & np.isfinite(sp)
        bins = [np.linspace(0, 3, 80), np.linspace(-3, 3, 120)]
        Ht, xe, ye = np.histogram2d(st[ok_t], zt[ok_t], bins=bins, density=True)
        Hp, _, _ = np.histogram2d(sp[ok_p], zp[ok_p], bins=bins, density=True)
        # overlay truth contours (black) and pred filled (colormap)
        ax.contourf(0.5 * (ye[:-1] + ye[1:]), 0.5 * (xe[:-1] + xe[1:]), np.log10(Hp + 1e-6),
                    levels=12, cmap="viridis", alpha=0.85)
        ax.contour(0.5 * (ye[:-1] + ye[1:]), 0.5 * (xe[:-1] + xe[1:]), np.log10(Ht + 1e-6),
                   levels=8, colors="k", linewidths=0.5, alpha=0.6)
        lim = np.linspace(-3, 3, 50)
        ax.plot(lim, np.abs(lim), "r--", lw=0.8)
        ax.axvline(0, color="gray", lw=0.4)
        ax.set_title(TITLES[mid])
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(0, 2.5)
        ax.set_xlabel(r"$\zeta/|f|$")
    axes[0].set_ylabel(r"$\sigma/|f|$")
    fig.suptitle("Vorticity-strain joint PDF: reconstructed (filled) vs truth (contours)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mech_jpdf.png")
    plt.close(fig)
    print("wrote fig_mech_jpdf.png")


def fig_maps():
    z = load("M3")
    keys = [("zeta", "zeta_t", r"$\zeta/|f|$", "RdBu_r"),
            ("sigma", "sigma_t", r"$\sigma/|f|$", "viridis"),
            ("delta", "delta_t", r"$\delta/|f|$", "RdBu_r")]
    fig, axes = plt.subplots(3, 2, figsize=(16 * CM, 16 * CM))
    for r, (kp, kt, lab, cmap) in enumerate(keys):
        for c, (kk, name) in enumerate([(kt, "Truth"), (kp, "M3")]):
            a = axes[r, c]
            fld = z[kk][0] if z[kk].ndim == 3 else z[kk]
            if cmap == "RdBu_r":
                norm = TwoSlopeNorm(vmin=np.nanpercentile(fld, 2), vcenter=0,
                                    vmax=np.nanpercentile(fld, 98))
                im = a.imshow(fld, cmap=cmap, norm=norm, origin="lower")
            else:
                im = a.imshow(fld, cmap=cmap, origin="lower",
                              vmin=0, vmax=np.nanpercentile(fld, 98))
            a.set_title(f"{lab}  {name}")
            a.set_xticks([]); a.set_yticks([])
            fig.colorbar(im, ax=a, fraction=0.046, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mech_maps.png")
    plt.close(fig)
    print("wrote fig_mech_maps.png")


def _psd(field, dx):
    a = np.asarray(field, dtype=np.float64)
    a = a - a.mean()
    h, w = a.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    F = np.fft.fftshift(np.fft.fft2(a * win))
    P = np.abs(F) ** 2
    ky = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(h, d=dx))
    kx = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(w, d=dx))
    KX, KY = np.meshgrid(kx, ky)
    K = np.sqrt(KX ** 2 + KY ** 2)
    kmax = np.max(np.abs(kx))
    edges = np.linspace(0, kmax, 25)
    c = 0.5 * (edges[:-1] + edges[1:])
    psd = np.array([P[(K >= edges[i]) & (K < edges[i + 1])].mean()
                    if np.any((K >= edges[i]) & (K < edges[i + 1])) else np.nan for i in range(24)])
    return c, psd


def fig_spectra():
    fig, ax = plt.subplots(figsize=(12 * CM, 9 * CM))
    z0 = load("M3")
    dx = float(z0["dx"]) / 1000.0  # km
    # use vorticity field energy as the diagnostic spectrum
    done_truth = False
    for mid in MODELS:
        z = load(mid)
        zp = z["zeta"]
        if zp.ndim == 3:
            zp = zp.mean(axis=0)
        k, p = _psd(zp, dx)
        ax.loglog(k, p, lw=1.4, label=mid, alpha=0.9)
        if not done_truth:
            zt = z["zeta_t"]
            if zt.ndim == 3:
                zt = zt.mean(axis=0)
            kt, pt = _psd(zt, dx)
            ax.loglog(kt, pt, "k-", lw=2.2, label="Truth")
            done_truth = True
    # reference slopes
    kk = np.array([k[3], k[12]])
    for s, lab in [(-3, r"$k^{-3}$"), (-5, r"$k^{-5}$")]:
        ref = p[8] * (kk / k[8]) ** s
        ax.loglog(kk, ref, ":", color="gray", lw=1)
        ax.text(kk[-1] * 1.05, ref[-1], lab, color="gray")
    ax.set_xlabel(r"Wavenumber $k$ (rad km$^{-1}$)")
    ax.set_ylabel("Vorticity power spectral density")
    ax.legend()
    ax.set_title("Vorticity energy spectrum: truth vs reconstructed")
    fig.tight_layout()
    fig.savefig(OUT / "fig_mech_spectra.png")
    plt.close(fig)
    print("wrote fig_mech_spectra.png")


def fig_summary():
    s2 = json.loads((D / "mech_stats2.json").read_text(encoding="utf-8"))
    s1 = json.loads((D / "mech_stats.json").read_text(encoding="utf-8")) if (D / "mech_stats.json").stat().st_size > 10 else None
    metr = [
        ("Vorticity skewness\n(cyclonic skew)", "skew_zeta", "pred", "truth", None),
        ("Front-branch area\n(σ>|ζ|)", "frac_front_branch", None, None, "ow"),
        ("Convergence in\nstrain-dom (δ/f)", "delta_in_strain_dom", None, None, "conv"),
        ("Cyc/Ant RMS\nratio", "cyc_ant_rms_ratio", None, None, "asym"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16 * CM, 7 * CM))
    truth_vals = {}
    # gather truth once
    for ax, (title, key, *_rest) in zip(axes, metr):
        src = _rest[2]
        vals_p, vals_t = [], []
        for mid in MODELS:
            if key == "skew_zeta":
                # use mech_stats.json if available else from asym
                pass
        # simple: plot the three non-skew metrics from mech_stats2
        if src in ("ow", "conv", "asym"):
            block = f"{src}_pred" if src != "ow" else "ow_pred"
            blockt = f"{src}_truth" if src != "ow" else "ow_truth"
            for mid in MODELS:
                e = s2["models"][mid]
                vals_p.append(e[block][key])
                vals_t.append(e[blockt][key])
            x = np.arange(len(MODELS))
            ax.bar(x - 0.2, vals_p, width=0.4, label="Recon", color="steelblue")
            ax.bar(x + 0.2, vals_t, width=0.4, label="Truth", color="tomato")
            ax.set_xticks(x); ax.set_xticklabels(MODELS)
            ax.axhline(vals_t[0], color="tomato", ls="--", lw=0.8)
            ax.set_title(title)
    axes[0].set_ylabel("value")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Mechanism diagnostics: reconstructed vs truth", y=1.03)
    fig.tight_layout()
    fig.savefig(OUT / "fig_mech_summary.png")
    plt.close(fig)
    print("wrote fig_mech_summary.png")


if __name__ == "__main__":
    fig_jpdf()
    fig_maps()
    fig_spectra()
    fig_summary()
