"""Mechanism diagnostics for Direction A (memory-efficient streaming version).

For each trained configuration, stream over the test windows, run the model,
compute vorticity / strain / divergence (normalised by |f|) on the predicted
currents and on the NATL60 truth currents, and accumulate only:
  - running skewness / RMS statistics (via per-window moments)
  - a shared 2D vorticity-strain JPDF histogram (pred vs truth)
  - one representative snapshot field for maps

This avoids keeping 46 full gradient fields or 46 inference graphs in memory
at once, which is what made the first version crawl on a 4 GB GPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

TREE = Path(r"E:\Projects\_verify_tree")
sys.path.insert(0, str(TREE))

from data.dataset import make_datasets, scales_from_dataset  # noqa: E402
from fourdvarnet.model import build_fourdvarnet  # noqa: E402
from fourdvarnet.physics import central_diff_x, central_diff_y, strain, vorticity  # noqa: E402

CKPT_DIR = Path(r"E:\Projects\20260522-4DVarNets-sea-current\checkpoints")
OUT_DIR = Path(r"E:\Projects\20260522-4DVarNets-sea-current\mech")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUT_DIR / "progress.log"

MODELS = ["B1", "B2", "M1", "M3", "M4"]
# JPDF binning in units of |f|
Z_BINS = np.linspace(-3.0, 3.0, 121)
S_BINS = np.linspace(0.0, 3.0, 61)


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def divergence(u, v, dx, dy):
    return central_diff_x(u, dx) + central_diff_y(v, dy)


def load_test_data():
    with open(TREE / "config" / "default.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("data", {})["source"] = "natl60"
    cfg.setdefault("data", {})["crop_size"] = 96
    with open(TREE / "config" / "paths.yaml", encoding="utf-8") as f:
        paths_all = yaml.safe_load(f) or {}
    natl_paths = paths_all.get("natl60") if isinstance(paths_all.get("natl60"), dict) else paths_all
    _, _, test_ds = make_datasets(cfg, TREE, paths=natl_paths)
    return cfg, test_ds


def build_model(ckpt_path, cfg, test_ds):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    ckpt_cfg = ckpt.get("config") or cfg
    mcfg = ckpt_cfg.get("model") or cfg["model"]
    scales = scales_from_dataset(test_ds, ckpt_cfg)
    model = build_fourdvarnet(
        ckpt_cfg,
        use_sst=ckpt.get("use_sst", mcfg.get("use_sst", True)),
        use_sqg=ckpt.get("use_sqg", mcfg.get("use_sqg", False)),
        use_adv=ckpt.get("use_adv", mcfg.get("use_adv", False)),
        use_uncert=ckpt.get("use_uncert", mcfg.get("use_uncert", False)),
        dx=scales["dx"], dy=scales["dy"], f0=scales["f0"],
    )
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


class Accum:
    """Streaming moments + JPDF accumulator for one current field family."""

    def __init__(self):
        self.z = []   # per-window zeta ravel (subsampled) for skew
        self.d = []
        self.z2 = 0.0; self.zn = 0; self.s2 = 0.0; self.d2 = 0.0
        self.jpdf = np.zeros((len(S_BINS) - 1, len(Z_BINS) - 1), dtype=np.float64)
        self.count = 0

    def update(self, zeta_f, sigma_f, delta_f):
        z = zeta_f.detach().cpu().numpy().ravel()
        s = sigma_f.detach().cpu().numpy().ravel()
        d = delta_f.detach().cpu().numpy().ravel()
        z = z[np.isfinite(z)]; s = s[np.isfinite(s)]; d = d[np.isfinite(d)]
        self.z.append(z); self.d.append(d)
        self.z2 += float((z ** 2).sum()); self.zn += z.size
        self.s2 += float((s ** 2).sum())
        self.d2 += float((d ** 2).sum())
        self.count += 1
        # JPDF needs paired zeta/sigma; recompute paired from full arrays
        zf = zeta_f.detach().cpu().numpy().ravel()
        sf = sigma_f.detach().cpu().numpy().ravel()
        ok = np.isfinite(zf) & np.isfinite(sf)
        H, _, _ = np.histogram2d(sf[ok], zf[ok], bins=[S_BINS, Z_BINS])
        self.jpdf += H

    def skew(self, arr_list):
        x = np.concatenate(arr_list)
        x = x[np.isfinite(x)]
        m = x.mean(); s = x.std()
        return float(np.mean((x - m) ** 3) / (s ** 3 + 1e-30))

    def summary(self):
        n = max(self.zn, 1)
        return {
            "skew_zeta": self.skew(self.z),
            "skew_delta": self.skew(self.d),
            "rms_zeta": float(np.sqrt(self.z2 / n)),
            "rms_sigma": float(np.sqrt(self.s2 / n)),
            "rms_delta": float(np.sqrt(self.d2 / n)),
            "n_windows": self.count,
        }


def run_model(mid, cfg, test_ds, device, f):
    ckpt = CKPT_DIR / f"4dvarnet-{mid}-s0-best.pt"
    if not ckpt.exists():
        log(f"[skip] {mid}: missing checkpoint")
        return None
    model = build_model(ckpt, cfg, test_ds).to(device)
    loader = DataLoader(test_ds, batch_size=1)
    pred_acc, truth_acc = Accum(), Accum()
    snap = None
    n = len(loader)
    for i, batch in enumerate(loader):
        batch = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        dx = float(batch["dx"].mean().item()); dy = float(batch["dy"].mean().item())
        pred = model(batch["y_ssh"], batch["z_sst"], batch["mask_ssh"],
                     batch["mask_sst"], batch["u_geo"], batch["v_geo"], dx=dx, dy=dy)
        truth = batch["truth"]
        up, vp = pred[0, 1], pred[0, 2]
        ut, vt = truth[0, 1], truth[0, 2]
        zf_p = vorticity(up, vp, dx, dy) / f
        sf_p = strain(up, vp, dx, dy) / f
        df_p = divergence(up, vp, dx, dy) / f
        zf_t = vorticity(ut, vt, dx, dy) / f
        sf_t = strain(ut, vt, dx, dy) / f
        df_t = divergence(ut, vt, dx, dy) / f
        pred_acc.update(zf_p, sf_p, df_p)
        truth_acc.update(zf_t, sf_t, df_t)
        if snap is None:
            snap = {
                "zeta_pred": zf_p.detach().cpu().numpy(),
                "sigma_pred": sf_p.detach().cpu().numpy(),
                "delta_pred": df_p.detach().cpu().numpy(),
                "zeta_truth": zf_t.detach().cpu().numpy(),
                "sigma_truth": sf_t.detach().cpu().numpy(),
                "delta_truth": df_t.detach().cpu().numpy(),
            }
        del pred
        if (i + 1) % 10 == 0 or i == 0:
            log(f"  [{mid}] {i + 1}/{n} windows")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    result = {
        "pred": pred_acc.summary(),
        "truth": truth_acc.summary(),
    }
    np.savez_compressed(
        OUT_DIR / f"jpdf_{mid}.npz",
        jpdf_pred=pred_acc.jpdf, jpdf_truth=truth_acc.jpdf,
        z_bins=Z_BINS, s_bins=S_BINS, **{k: v for k, v in snap.items()},
    )
    log(f"  [{mid}] skew zeta pred/truth = "
        f"{result['pred']['skew_zeta']:.3f}/{result['truth']['skew_zeta']:.3f} | "
        f"rms sigma pred/truth = {result['pred']['rms_sigma']:.3f}/{result['truth']['rms_sigma']:.3f}")
    return result


def main():
    if LOG.exists():
        LOG.unlink()
    cfg, test_ds = load_test_data()
    scales = scales_from_dataset(test_ds, cfg)
    f = float(scales["f0"])
    log(f"f0 = {f:.3e}  dx = {scales['dx']:.1f} m  dy = {scales['dy']:.1f} m  test windows = {len(test_ds)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"device: {device}")
    out = {"f0": f, "dx": scales["dx"], "dy": scales["dy"], "models": {}}
    for mid in MODELS:
        log(f"[{mid}] start")
        r = run_model(mid, cfg, test_ds, device, f)
        if r is not None:
            out["models"][mid] = r
    (OUT_DIR / "mech_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log(f"wrote {OUT_DIR / 'mech_stats.json'}")


if __name__ == "__main__":
    main()
