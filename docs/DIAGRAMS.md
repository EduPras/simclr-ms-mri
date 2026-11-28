# Architecture Diagrams: Longitudinal MS Brain MRI Pipeline

This document presents the visual architecture of `simclr-ms-mri` at two levels:
1. **Publication-Grade LaTeX TikZ Figures** (compiled from standalone TikZ sources [`docs/figures/tikz/`](figures/tikz/) with real cropped ISBI 2015 MRI slices to vector PDF/SVG and 300-DPI PNG via [`scripts/generate_diagrams.py`](../scripts/generate_diagrams.py))
2. **Interactive Colored Mermaid Diagrams** (text-based fallbacks for quick reading in any Markdown viewer)

---

## Figure 1: Multi-Sequence 3D MRI Preprocessing, Pairing & Zero-Leakage LOPO Slicing

![Multi-Sequence 3D MRI Preprocessing, Pairing & Zero-Leakage LOPO Slicing](figures/fig1_data_slicing_lopo.png)

* **4-Modality Input Stack:** Co-registered `FLAIR`, `MPRAGE (T1)`, `T2-w`, and `PD-w` 3D scans ($181 \times 217 \times 181$, $1\text{ mm}^3$ MNI space) normalized per visit and per modality strictly over the non-zero brain mask $\Omega$.
* **Zero-Leakage LOPO-CV:** All forward visit pairs $(t_i, t_j)$ ($t_i < t_j$) are isolated strictly at the **patient level** (`18` patients / `133` pairs for Phase B SimCLR; `4` patients / `28` pairs for Supervised Decoder; `1` held-out patient `training01` / `6` pairs with `0%` exposure).
* **Aligned $64^3$ 3D Patch Slicing:** Synchronous $64 \times 64 \times 64$ crops centered at identical MNI coordinates $(x,y,z)$ feed either the SimCLR hard-negative sampler or the $3:1$ lesion-enriched segmentation sampler.

<details>
<summary>Mermaid Fallback — Data Pipeline &amp; Zero-Leakage LOPO Split</summary>

```mermaid
flowchart LR
    classDef data fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef ssl fill:#F0FDFA,stroke:#0D9488,stroke-width:2px,color:#134E4A
    classDef eval fill:#FEF2F2,stroke:#DC2626,stroke-width:2px,color:#7F1D1D
    classDef slice fill:#FFFBEB,stroke:#D97706,stroke-width:2px,color:#78350F

    RAW["4-Modality 3D MRI<br/>FLAIR, MPRAGE, T2, PD<br/>(181x217x181 MNI)"]:::data
    ZNORM["Foreground Z-Score (Omega)<br/>Zero air, align visit gain"]:::data
    PAIRS["Forward Visit Pairs (t_i &lt; t_j)<br/>139 pairs total · Δt_norm = (t_j - t_i)/4"]:::slice

    RAW --> ZNORM --> PAIRS

    PAIRS -->|"14 Unlabeled + 4 Train = 18 Patients"| SIMCLR_POOL["SimCLR Pool (133 Pairs)<br/>Aligned 64³ Patch Sampler<br/>(4 MNI Anchors, ±6 mm Jitter)"]:::ssl
    PAIRS -->|"4 Labeled Train Patients"| SEG_POOL["Seg Train Pool (28 Pairs)<br/>Lesion-Enriched 64³ Sampler<br/>(75% Lesion / 25% Brain)"]:::data
    PAIRS -->|"1 Held-Out Val Patient"| VAL_POOL["Strict Held-Out Eval (6 Pairs)<br/>0% Exposure in SimCLR or Seg<br/>Human Ceiling = 0.7342 Dice"]:::eval
```

</details>

---

## Figure 2: Phase B — Hybrid Longitudinal SimCLR + Auxiliary $\Delta t$ Domain Adaptation

![Phase B Hybrid Longitudinal SimCLR + Auxiliary Δt Domain Adaptation](figures/fig2_phase_b_simclr.png)

* **Defeating Coordinate Shortcuts:** Stronger 3D augmentations (`3D Cutout + Gamma + Rot90 + Noise`) paired with cross-patient canonical white-matter anchors prevent SimCLR from matching brain coordinates trivially.
* **Selective Unfreezing & Frozen-BN Protection:** Early edge layers (`conv1–layer2` or `down_layers.0–1`) remain frozen with BatchNorm stats locked, while deeper semantic stages (`layer3+layer4` or `down_layers.2–3`) adapt to MS pathology.
* **Dual Anti-Collapse Objectives:** `Patient-Masked NT-Xent` masks same-patient false negatives in the denominator, while the auxiliary $\Delta t$ head on $[z_{t_2} - z_{t_1}, |z_{t_2} - z_{t_1}|]$ prevents longitudinal lesion differences from collapsing to zero.

<details>
<summary>Mermaid Fallback — Phase B Longitudinal SimCLR + Auxiliary Δt</summary>

```mermaid
flowchart LR
    classDef inp fill:#F8FAFC,stroke:#334155,stroke-width:2px,color:#0F172A
    classDef frz fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef unfrz fill:#F0FDFA,stroke:#0D9488,stroke-width:2px,color:#134E4A
    classDef dt fill:#FFFBEB,stroke:#D97706,stroke-width:2px,color:#78350F

    P1["Aligned Patch p_t1<br/>3D Cutout + Gamma + Rot90"]:::inp
    P2["Aligned Patch p_t2<br/>3D Cutout + Gamma + Rot90"]:::inp

    FRZ["FROZEN Early Stages<br/>conv1–L2 / down_layers 0–1<br/>(BN running stats locked)"]:::frz
    UNF["UNFROZEN Deep Stages<br/>L3+L4 / down_layers 2–3<br/>+ GAP3D → z_t1, z_t2"]:::unfrz

    P1 --> FRZ
    P2 --> FRZ
    FRZ --> UNF

    UNF -->|"g_φ MLP + L2 Norm"| NTX["Patient-Masked NT-Xent (τ=0.15)<br/>Pull (u_i, v_i), Mask Same-Patient Negs"]:::unfrz
    UNF -->|"[z_t2 - z_t1, |z_t2 - z_t1|]"| AUX["Auxiliary MLP h_ψ → SmoothL1(Δt̂, Δt)<br/>Prevents z_t2 - z_t1 → 0 Collapse"]:::dt
```

</details>

---

## Figure 3: Downstream `SiameseLongitudinalUNet3D` & 3-State MS Lesion Evolution

![Downstream SiameseLongitudinalUNet3D & 3-State MS Lesion Evolution](figures/fig3_siamese_unet_evolution.png)

* **Pluggable Siamese Encoders:** Supports both **Track A (MedicalNet 3D ResNet-18, 5 stages `64→512`, 1→4ch weight inflation)** and **Track B (MONAI BraTS `SegResNet`, 4 stages `16→128`, full-resolution `1×` stem, `[PD, T1, T2, FLAIR]` channel mapping)**.
* **Multi-Scale Differencing & FiLM($\Delta t$):** Fuses `[F_t2, F_t2 − F_t1, |F_t2 − F_t1|]` at every pyramid scale, modulates the bottleneck with scalar $\Delta t$, and decodes with `Dropout3d` + raw full-res skip `[x_t2, x_t2 − x_t1]`.
* **Post-Hoc Clinical Decomposition:** Full-volume 3D Gaussian sliding-window inference produces $\hat{M}_{t_2}$, which is compared against $M_{t_1}$ to map **Stable (`Blue`)**, **New / Enlarging (`Red`)**, and **Shrinking / Resolved (`Green`)** lesions.

<details>
<summary>Mermaid Fallback — SiameseLongitudinalUNet3D &amp; Evolution Output</summary>

```mermaid
flowchart LR
    classDef enc fill:#EFF6FF,stroke:#2563EB,stroke-width:2px,color:#1E3A8A
    classDef diff fill:#F0FDFA,stroke:#0D9488,stroke-width:2px,color:#134E4A
    classDef film fill:#FFFBEB,stroke:#D97706,stroke-width:2px,color:#78350F
    classDef out fill:#FEF2F2,stroke:#DC2626,stroke-width:2px,color:#7F1D1D

    X1["Visit t1 Scan x_t1<br/>(No M_t1 Input)"]:::enc
    X2["Visit t2 Scan x_t2<br/>[4, 64, 64, 64]"]:::enc
    SIAM["Siamese Frozen Backbone f_θ<br/>MedicalNet ResNet-18 or BraTS SegResNet"]:::enc

    X1 --> SIAM
    X2 --> SIAM

    SIAM -->|"Multi-Scale Maps"| FUSE["Diff Fusion D^(l)<br/>Concat[F_t2, F_t2 - F_t1, |F_t2 - F_t1|]"]:::diff
    DT["Normalized Δt"]:::film --> FILM["Time-Interval FiLM(Δt)<br/>(1 + γ(Δt))·D + β(Δt)"]:::film
    FUSE --> FILM

    FILM --> DEC["3D U-Net Up-Decoder + Dropout3d<br/>+ Raw Skip [x_t2, x_t2 - x_t1]"]:::enc
    DEC --> SW["Gaussian 3D Sliding Window<br/>Predicted Mask M̂_t2"]:::out
    SW --> EVOL["3-State Lesion Evolution Map<br/>Blue=Stable · Red=New · Green=Shrinking"]:::out
```

</details>
