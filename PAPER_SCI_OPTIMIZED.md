# Soft differentiable physics residuals in a compact 4DVarNet for SST–SSH sea-surface current inversion

**Manuscript type.** Methods / numerical OSSE study (JAMES–GMD style)

**Code and metrics.** https://github.com/Coucou2016/4DVarNets-sea-current

**Primary evidence tag.** `post_p0` — NATL60 Gulf Stream crop, spatial size 96, 15 training epochs, three random seeds {0,1,2}

**Authors.** Contributors to the open 4DVarNets-sea-current research package

---

## Key Points

- Soft eSQG-style and SST-advection residuals can be placed inside a compact 4DVarNet-inspired unrolled cost and switched by ablation flags.
- Under the measured post_p0 crop96 protocol, soft SQG-containing models (M1, M3, M4) raise mean explained variance of surface currents relative to SSH+SST alone (B2), while a standalone SQG velocity map shows near-zero explained variance on the same crop.
- Scores are protocol-dependent. Legacy pre-P0 crop96 ranks are quarantined. Full-domain multi-hundred-epoch NATL60 tables lie outside the compute budget of this study.

## Plain Language Summary

Satellites measure sea level and sea-surface temperature more readily than ocean currents. Neural variational solvers that combine those fields can estimate currents better than the classical geostrophic formula. We ask whether soft physics checks based on surface quasi-geostrophy and temperature advection help further when they sit inside such a solver. In cropped NATL60 simulation experiments, those soft checks can improve current skill relative to sea level and temperature alone. A stand-alone physics map of currents performs poorly on the same crop. We treat the result as evidence under a stated protocol, and we keep full-domain long training outside the claims of this paper.

## Abstract

Estimating sea-surface currents from satellite sea-surface height remains limited by altimeter sampling and by the geostrophic approximation. Multimodal 4DVarNet solvers that combine sea-surface height with sea-surface temperature improve current reconstruction in NATL60 observing-system simulation experiments. This study uses a compact 4DVarNet-inspired ConvLSTM unrolled solver and extends the variational cost with soft, differentiable residuals. The residuals follow an effective surface-quasi-geostrophic mixing of temperature and height, a sea-surface temperature advection residual, and an optional strain-aware spatial reweighting of the current loss. A controlled ablation under a fixed post-P0 protocol (NATL60 crop size 96, 15 epochs, three seeds) shows that soft SQG-containing configurations reach higher mean explained variance of surface currents than SSH+SST alone. On the same crop, a standalone SQG velocity map has near-zero explained variance against truth currents. Physics residuals are therefore useful as soft terms inside a learned solver. Cropped short-epoch scores are directional evidence and are kept separate from full-domain long-training table claims. All numbers reported here are computed in this repository.

**Keywords.** sea-surface currents; 4DVarNet; SST–SSH synergy; surface quasi-geostrophy; observing-system simulation experiment; NATL60

**中文摘要.** 卫星更容易观测海表高度与海表温度，而直接观测海流相对困难。多模态 4DVarNet 可在 NATL60 观测系统模拟试验中利用 SST 与 SSH 协同改进海表流反演。本文在紧凑型 4DVarNet 风格的展开变分求解器中引入可微的软物理残差，包括有效 eSQG 型速度残差、SST 平流残差，以及可选的应变加权 UV 损失。在固定的 post_p0 协议（crop_size=96、15 个 epoch、三随机种子）下，含软 SQG 残差的配置相对纯 SSH+SST 基线提高了平均 τ_uv；同一裁剪域上独立 SQG 速度图的 τ_uv 接近零。本文主张将物理项作为学习求解器内的软约束来解释，并将裁剪短训结果与全域长训表得分严格区分。文中数值均来自本仓库实测产物。

---

## 1. Introduction

Sea-surface current estimation from satellite altimetry is limited by the effective resolution of sea-surface height and by the geostrophic formula, which under-represents ageostrophic and small-scale contributions in energetic western-boundary regimes. A long-standing strategy is to combine sea-surface temperature with sea-surface height through surface quasi-geostrophy, heat-budget inversions, and multimodal learning (Lapeyre and Klein, 2006; Rio et al., 2016; Martin et al., 2023; Fablet et al., 2024).

Fablet et al. (2024) established a multimodal 4DVarNet solver for SST–SSH to sea-surface current inversion in NATL60 Gulf Stream observing-system simulation experiments, with trainable observation and prior operators inside an unrolled variational scheme. That baseline already shows strong SST–SSH synergy relative to geostrophy. Soft physics residuals motivated by effective surface quasi-geostrophy and SST advection are less explicit in that variational cost, and controlled ablations of those terms remain scarce. A complementary line, VarDyn, jointly maps SSH and SST with reduced dynamical models in a variational scheme (Le Guillou et al., 2025). We cite VarDyn as a dynamical counterpart for tracer mapping.

Without ablatable physics residuals, gains from dynamical constraints are hard to separate from learned multimodal synergy. Adding physics terms can also degrade skill when operators are poorly scaled or when SST is a weak proxy for surface density (Miracca-Lage et al., 2022; Yassin and Griffies, 2023).

This work uses a compact 4DVarNet-inspired ConvLSTM unrolled solver. It is a research implementation inspired by Beauchamp et al. (2023) and Fablet et al. (2024), and it is not a byte-faithful reproduction of the CIA-Oceanix code. We extend the variational cost and supervised loss with an effective eSQG-style residual, an SST advection residual, and optional strain-aware spatial UV reweighting (configuration M4). We evaluate a controlled ablation matrix under one post-P0 training protocol on cropped NATL60 OSSEs, and we validate the physics operators against NATL60 truth before interpreting soft weights.

The contributions are fourfold. Soft differentiable SQG and advection residuals are embedded in an unrolled 4DVarNet-inspired cost with code-mapped operators and a co-reported geostrophic baseline. A fair ablation isolates SSH-only (B1), SST synergy (B2), SQG (M1), advection (M2), both (M3), and strain reweighting (M4). Measured post-P0 evidence shows that soft SQG-containing configurations can improve mean τ_uv relative to B2 on this protocol, while a standalone SQG map has near-zero τ_uv skill. The framing contrasts learned SSC with soft residuals against VarDyn-style dynamical joint SSH–SST mapping.

All primary numerical claims use metrics JSON produced in this repository. Cropped short-epoch scores are directional. Full-domain multi-hundred-epoch NATL60 table scores are outside the compute budget of this workstation study. Historical pre-P0 crop96 ranks are quarantined under `legacy_pre_review2`.

## 2. Methods

### 2.1 State and unrolled variational solver

The state at each analysis time is \(x = (\eta, u, v)\), namely SSH and surface currents. Observations provide gappy SSH \(y\) and an SST window \(z\) of length \(dT\) (default 7 days). The solver performs \(K\) unrolled gradient steps on a variational cost \(U(x)\), with ConvLSTM-parameterized updates, in the spirit of 4DVarNet (Beauchamp et al., 2023; Fablet et al., 2024).

Core modules map to repository files as follows. `FourDVarNetUV` wraps the model (`fourdvarnet/model.py` or flat `fourdvarnet__model.py`). `Solver4DVarNet` implements the unrolled solver (`fourdvarnet/solver.py`). `PhiPrior` is the prior operator (`fourdvarnet/prior.py`). `ObservationOperator` provides observation operators \(G\) and \(H\) (`fourdvarnet/observation.py`).

The initial state uses observed or optimally interpolated SSH plus geostrophic \((u_g, v_g)\). The geostrophic baseline for metrics uses pure OI SSH. Grid spacings \(dx\) and \(dy\) for SQG, advection, and divergence come from dataset meter metrics when NATL60 provides latitude-aware scales.

### 2.2 Variational cost with soft physics residuals

Following the multimodal 4DVarNet cost and extending it with soft residuals,

\begin{equation}
\begin{aligned}
U(x)
&= \lambda_{\mathrm{obs}}\,\| \eta - y \|^2_{\Omega}
+ \lambda_{\mathrm{sst}}\,\| G(\eta) - H(z) \|^2 \\
&+ \lambda_{\Phi}\,\| x - \Phi(x) \|^2 \\
&+ \mathbf{1}_{\mathrm{SQG}}\,\lambda_{\mathrm{sqg}}\,\| (u,v) - A_{\mathrm{SQG}}(z,\eta) \|^2 \\
&+ \mathbf{1}_{\mathrm{adv}}\,\lambda_{\mathrm{adv}}\,\| \partial_t T + \mathbf{u}\cdot\nabla T - \kappa\nabla^2 T \|^2 .
\end{aligned}
\tag{1}
\end{equation}

Implementation sits in `VariationalCost` within `fourdvarnet/solver.py`. Ablation flags (`use_sst`, `use_sqg`, `use_adv`) and default λ weights live in `config/default.yaml` (flat `config__default.yaml`). Default soft weights used in post_p0 training are \(\lambda_{\mathrm{sqg}}=\lambda_{\mathrm{adv}}=0.1\), with \(\lambda_{\mathrm{obs}}=\lambda_{\mathrm{sst}}=1.0\) and \(\lambda_{\Phi}=0.1\).

VarDyn (Le Guillou et al., 2025) jointly maps SSH and SST with quasi-geostrophic and advection–diffusion constraints inside a classical variational scheme. Our formulation targets surface currents through a learned unrolled solver and treats SQG and advection as soft residuals that can be switched off.

### 2.3 Effective eSQG-style operator

We use an effective surface-QG-style mixing of SST and SSH anomalies to predict a velocity field. The operator is implemented as `physics.sqg_velocity` in `fourdvarnet/physics.py`, with deformation radius \(L_d\), Coriolis \(f_0\), gravity \(g\), and grid spacings from the dataset. Default \(L_d = 30\,\mathrm{km}\).

SST is treated as a usable surface-density proxy. Phase and amplitude relations may fail when mixed-layer or unbalanced motions dominate, or when interior potential vorticity contributes strongly to surface velocity. Stage E therefore reports standalone SQG skill against NATL60 truth before interpreting \(\lambda_{\mathrm{sqg}}\) as a hard constraint.

### 2.4 SST advection residual

The heat-budget style residual at final time uses a backward difference for a single-time state,

\begin{equation}
r_{\mathrm{adv}} = \partial_t T + u\,\partial_x T + v\,\partial_y T - \kappa \nabla^2 T,
\tag{2}
\end{equation}

with \(\partial_t T = (T_t - T_{t-1})/\Delta t\) from consecutive SST frames in the \(dT\) window (`physics.sst_advection_residual`). This requires \(dT \ge 2\). Default diffusivity is \(\kappa = 50\,\mathrm{m}^2\mathrm{s}^{-1}\) and \(\Delta t = 86400\,\mathrm{s}\).

### 2.5 Supervised training loss and strain reweighting

Outside the inner cost, training minimizes a weighted supervised loss on SSH, \(\nabla\)SSH, UV, divergence, and prior consistency (`fourdvarnet/losses.py`, class `TrainingLoss`). Default supervised weights include SSH 50, \(\nabla\)SSH 100, UV 50, divergence 100, and prior 10.

Configuration M4 adds strain-aware spatial UV reweighting. Let \(\sigma = \sigma_0 (1 + \alpha\,\mathrm{strain}(u,v))\), clamped to \(\sigma \le \sigma_0 \cdot m_{\max}\). By default \(\sigma\) is computed from truth UV (`uncert_from_truth`) to avoid a collapse mode in which predicted strain is inflated to shrink a heteroscedastic term. There is no learned \(\sigma\) head.

The normalized UV reweight term keeps MSE units when \(\sigma\) is near \(\sigma_0\):

\begin{equation}
L_{\mathrm{uv}}^{\sigma}
= \mathbb{E}\Big[ \|e_{uv}\|^2 \big(\sigma_0/\sigma\big)^2 \Big]
+ \sigma_0^2\,\mathbb{E}\big[\log(\sigma/\sigma_0)^2\big],
\tag{3}
\end{equation}

mixed with MSE as \(L_{uv} = m\,L_{\mathrm{MSE}} + (1-m)\,L_{\mathrm{uv}}^{\sigma}\) with \(m=0.5\). Raw heteroscedastic NLL with small \(\sigma_0\) can dominate SSH terms. The normalized form keeps UV and SSH on a comparable scale.

### 2.6 Ablation identifiers

| ID | Meaning | Flags |
|----|---------|-------|
| B1 | SSH-only | sst=0, sqg=0, adv=0, uncert=0 |
| B2 | SSH+SST synergy | sst=1, sqg=0, adv=0, uncert=0 |
| M1 | + SQG residual | sst=1, sqg=1, adv=0, uncert=0 |
| M2 | + advection residual | sst=1, sqg=0, adv=1, uncert=0 |
| M3 | + SQG + advection | sst=1, sqg=1, adv=1, uncert=0 |
| M4 | + strain UV reweighting | sst=1, sqg=1, adv=1, uncert=1 |
| R0 | Larger compact SSH+SST capacity | compact capacity probe |
| geo | OI-only geostrophy | evaluation baseline |

### 2.7 Metrics

Primary scores are \(\tau_{uv}\) (explained variance of surface currents), \(\mathrm{rmse}_{uv}\), and \(\mathrm{rmse}_{\mathrm{ssh}}\). Diagnostics from the same evaluation JSON include \(\tau_{\mathrm{div}}\), \(\tau_{\mathrm{vort}}\), \(\tau_{\mathrm{strain}}\), and resolved scales \(\lambda_x\) for SSH and UV. Every model score is co-reported with the OI-only geostrophic baseline on the same split (`fourdvarnet/metrics.py`, `scripts/evaluate.py`).

## 3. Experiments and results

Primary NATL60 numbers use crop size 96, 15 epochs, and seeds {0,1,2} under tag `post_p0`. They are directional evidence on limited VRAM. They are kept separate from full-domain multi-hundred-epoch table rows. Canonical sources are `results/physics_ops/physics_ops_validation.json` (Stage E) and `results/post_p0/` (Stages F–H), with flat names `results__physics_ops__physics_ops_validation.json` and `results__post_p0__*.json` on the published master layout. Legacy crop96 scores under `results/legacy_pre_review2/` are quarantined and are not used for scientific ranking.

### 3.1 Stage E — physics operators on NATL60 truth

Operators are evaluated against truth SST, SSH, and UV on paper-mode NATL60 (obs+oi), crop96, and 23 test days (`scripts/validate_physics_operators.py`).

**Table 1.** Stage E operator diagnostics on NATL60 crop96 truth (23 samples). Source: `results__physics_ops__physics_ops_validation.json`.

| Quantity | Measured value |
|----------|---------------:|
| SQG \(\tau_{uv}\) mean | −0.011 |
| SQG corr\(_u\) / corr\(_v\) | 0.876 / 0.915 |
| SQG \(\mathrm{rmse}_{uv}\) | 0.478 |
| Adv RMS truth / scrambled / zero | \(6.06\times10^{-6}\) / \(2.22\times10^{-5}\) / \(4.97\times10^{-6}\) |

Standalone SQG recovers correlated structure but near-zero explained variance of UV on this crop. Truth advection residuals beat scrambled fields. Zero-flow residuals can be smaller than truth residuals when \(\partial_t - \kappa\nabla^2\) dominates the daily heat budget. Soft \(\lambda_{\mathrm{sqg}}\) inside a learned solver should therefore be interpreted with care.

### 3.2 Stages F–G — learned ablations (post_p0)

Training uses NATL60 paper mode on a Gulf Stream box with paper date splits, crop size 96, batch size 1, 15 epochs, seeds {0,1,2}, and CUDA on a 4 GB GPU. Multi-seed means are aggregated in `results__post_p0__ablation_summary.json` and recomputed from `results__post_p0__metrics_{ID}-s{0,1,2}.json`.

**Table 2.** Measured post_p0 scores (mean ± std over three seeds). Higher \(\tau_{uv}\) is better. Lower RMSE is better. Geostrophic baseline is OI-only from B2 seed 0.

| ID | \(\tau_{uv}\) | \(\mathrm{rmse}_{uv}\) | \(\mathrm{rmse}_{\mathrm{ssh}}\) | \(\Delta\tau_{uv}\) vs B2 |
|----|-------------:|-----------------------:|-------------------------------:|-------------------------:|
| B1 | 0.861 ± 0.004 | 0.178 ± 0.003 | 0.059 ± 0.001 | −0.018 |
| B2 | 0.878 ± 0.027 | 0.166 ± 0.019 | 0.059 ± 0.006 | 0.000 |
| M1 | 0.916 ± 0.005 | 0.139 ± 0.004 | 0.049 ± 0.002 | +0.037 |
| M2 | 0.880 ± 0.025 | 0.165 ± 0.018 | 0.056 ± 0.003 | +0.001 |
| M3 | 0.914 ± 0.005 | 0.140 ± 0.004 | 0.050 ± 0.001 | +0.036 |
| M4 | 0.917 ± 0.003 | 0.137 ± 0.003 | 0.051 ± 0.002 | +0.039 |
| R0 | 0.850 ± 0.013 | 0.185 ± 0.008 | 0.059 ± 0.000 | −0.029 |
| geo | 0.846 | 0.188 | 0.060 | −0.033 |

Acceptance checks in the same JSON show that geostrophic \(\tau_{uv}\) is sane near 0.85, and that B2 mean \(\tau_{uv}\) exceeds B1. Under this post_p0 protocol, soft SQG-containing configurations (M1, M3, M4) outperform multimodal B2 on mean \(\tau_{uv}\). B2 still beats B1 and geostrophy. Advection alone (M2) stays close to B2. Compact larger-capacity R0 does not beat B2 here. These ranks reverse the quarantined pre-P0 crop96 historical order, which underscores protocol dependence.

### 3.3 Stage H — sensitivity on frozen checkpoints

Source: `results__post_p0__sensitivity__sensitivity_summary.json` (B2-s0 versus M3-s0, crop96).

**Table 3.** SST coarsening sensitivity (average-pool then upsample). Factor 1 is native resolution on this crop. Factor 4 and 8 approximate coarser SST bands.

| Model | SST factor | \(\tau_{uv}\) | \(\mathrm{rmse}_{uv}\) |
|-------|-----------:|-------------:|-----------------------:|
| B2-s0 | 1 | 0.871 | 0.172 |
| B2-s0 | 4 | 0.876 | 0.168 |
| B2-s0 | 8 | 0.876 | 0.168 |
| M3-s0 | 1 | 0.909 | 0.144 |
| M3-s0 | 4 | 0.905 | 0.147 |
| M3-s0 | 8 | 0.876 | 0.168 |

**Table 4.** Altimetry thinning and strain binning (seed-0 checkpoints).

| Probe | Setting | Result |
|-------|---------|--------|
| B2-s0 sparsity | keep every 3rd valid pixel | \(\tau_{uv}=0.871\) |
| M3-s0 sparsity | keep every 3rd valid pixel | \(\tau_{uv}=0.909\) |
| B2-s0 strain bins | high / low \(\mathrm{rmse}_{uv}\) | 0.201 / 0.136 |
| M3-s0 strain bins | high / low \(\mathrm{rmse}_{uv}\) | 0.168 / 0.116 |

SST coarsening and altimetry thinning change scores only mildly for B2 on this crop. M3 loses more under strong SST coarsening (factor 8). High-strain bins show larger UV RMSE than low-strain bins for both models. These probes are diagnostic.

### 3.4 Quarantined historical context

Legacy NATL60 crop96 scores with 20 epochs under `results/legacy_pre_review2/` ranked B2 above M3 and M4. Those files remain for engineering history only. Synthetic 8-epoch OSSE metrics are directional code-path checks only.

### 3.5 Scope of claims

This paper does not claim full-grid NATL60 multi-hundred-epoch table scores from the present workstation. It does not copy Fablet 2024 JAMES table numbers. It does not claim that SQG alone recovers currents. It does not claim that M4 estimates uncertainty. Strain reweighting is the M4 mechanism. Compact R0 is not a byte-faithful official R0 comparison.

## 4. Discussion

### 4.1 Soft physics inside a learned solver

Stage E and Stages F–G tell related but different stories. The standalone eSQG-style map has near-zero \(\tau_{uv}\) against truth UV on the same crop. Enabling a soft SQG residual inside the unrolled cost (M1, M3, M4) improves mean post_p0 \(\tau_{uv}\) relative to B2. The residual therefore acts as a regularizer that works together with multimodal observations and the learned prior. It is a soft term in a neural variational scheme, and it is a different object from a hard current estimate by itself.

Advection alone (M2) yields scores close to B2, consistent with Stage E evidence that the heat-budget residual can be dominated by \(\partial_t - \kappa\nabla^2\) on daily frames. Combining SQG and advection (M3) behaves similarly to SQG alone (M1) under this protocol. Strain reweighting (M4) yields a further small mean \(\tau_{uv}\) gain with reduced seed scatter.

### 4.2 When physics helps or is fragile

Under the post_p0 crop96 protocol, soft SQG-containing losses improve UV skill and SSH RMSE relative to B2, and all learned models beat OI-only geostrophy. Hard SQG as a current map fails on \(\tau_{uv}\) in Stage E. Pre-P0 historical crop96 runs ranked B2 above M3 and M4, showing that short protocols and earlier correctness bugs can reverse rankings. Raw heteroscedastic UV weighting previously starved SSH, and scale normalization was required before M4 was interpretable. Larger compact R0 capacity did not automatically beat B2.

Physics residuals are implementable and ablatable. Their benefit is regime- and hyperparameter-dependent. Formal generalization to full-domain long training remains outside the measured evidence of this package.

### 4.3 Relation to Fablet et al. and VarDyn

Fablet et al. (2024) demonstrate learned SST–SSH synergy for sea-surface currents with 4DVarNets. We keep their table scores out of our result tables. Our contribution is the soft residual ablation and operator diagnostics under a transparent protocol. VarDyn (Le Guillou et al., 2025) jointly reconstructs SSH and SST with dynamical constraints. It is a natural dynamical counterpart for tracer mapping. Our solver targets surface currents with optional soft SQG and advection residuals. Cross-code benchmarking against VarDyn is out of scope here.

### 4.4 Limitations

Hardware with 4 GB GPU memory precludes uncropped roughly 200 by 200 grids with multi-hundred-epoch multi-seed tables. Compact R0 is not byte-faithful to CIA-Oceanix. Formal observing-system experiment and drifter score tables are absent from the measured artefact set. Sensitivity probes use seed-0 checkpoints only. Divergence explained variance remains poorly constrained in the present evaluation JSON and should not be over-interpreted.

## 5. Conclusions

Soft eSQG-style SQG and SST-advection residuals, with optional strain-aware UV reweighting, can be embedded in a compact 4DVarNet-inspired unrolled cost.

Measured post_p0 crop96 multi-seed NATL60 scores show soft SQG-containing configurations improving mean \(\tau_{uv}\) relative to B2. Stage E shows standalone SQG \(\tau_{uv}\) near zero on the same crop. Soft physics inside a learned solver and hard SQG inversion are different operations.

Rankings are protocol-dependent. Legacy pre-P0 crop96 results are quarantined. Full-domain multi-hundred-epoch NATL60 tables were outside the compute budget of this study.

Relative to VarDyn, the contribution is soft SSC-facing residuals inside a learned unrolled solver. The contribution is not dynamical joint tracer mapping.

## Open Research

Code, metrics JSON, and figures are available at https://github.com/Coucou2016/4DVarNets-sea-current (large NetCDF fields and checkpoint weights are excluded). NATL60 source data follow the OSSE distribution cited in Fablet et al. (2024). Evidence audit: `docs/AUDIT_EVIDENCE.md` (flat `docs__AUDIT_EVIDENCE.md`). Writing-architecture OA references used during manuscript preparation are archived under `F:\paper_build_4dvar\refs_oa\` (Fablet 2024 Archimer PDF, Beauchamp 2023 GMD PDF, Le Guillou 2025 VarDyn Archimer PDF).

## References

Beauchamp, M., Febvre, Q., Georgenthum, H., and Fablet, R. (2023). 4DVarNet-SSH: end-to-end learning of variational interpolation schemes for nadir and wide-swath satellite altimetry. *Geoscientific Model Development*, 16, 2119–2147. https://doi.org/10.5194/gmd-16-2119-2023

Fablet, R., Chapron, B., Le Sommer, J., and Sévellec, F. (2024). Inversion of sea surface currents from satellite-derived SST-SSH synergies with 4DVarNets. *Journal of Advances in Modeling Earth Systems*, 16, e2023MS003609. https://doi.org/10.1029/2023MS003609

González-Haro, C., Isern-Fontanet, J., Tandeo, P., and Garello, R. (related transfer-function study). https://doi.org/10.1029/2019JC015958

Lapeyre, G., and Klein, P. (2006). Dynamics of the upper oceanic layers in terms of surface quasigeostrophy theory. *Journal of Physical Oceanography*, 36, 165–176. https://doi.org/10.1175/JPO2840.1

Le Guillou, F., Chapron, B., and Rio, M.-H. (2025). VarDyn: Dynamical joint-reconstructions of sea surface height and temperature from multi-sensor satellite observations. *Journal of Advances in Modeling Earth Systems*, 17, e2024MS004689. https://doi.org/10.1029/2024MS004689

Martin, M. J., et al. (2023). Synergistic use of satellite sea surface temperature and altimeter observations for ocean analysis and forecasting. *Journal of Advances in Modeling Earth Systems*. https://doi.org/10.1029/2022MS003589

Miracca-Lage, M., et al. (2022). Can the surface quasi-geostrophic (SQG) theory explain upper ocean dynamics? *Journal of Geophysical Research: Oceans*. https://doi.org/10.1029/2021JC018001

Rio, M.-H., Santoleri, R., Bourdalle-Badie, R., et al. (2016). Improving the altimeter-derived surface currents using high-resolution sea surface temperature data: A feasibility study based on model outputs. *Journal of Atmospheric and Oceanic Technology*. https://doi.org/10.1175/JTECH-D-16-0017.1

Yassin, H., and Griffies, S. M. (2023). *Journal of Physical Oceanography*. https://doi.org/10.1175/JPO-D-22-0040.1
