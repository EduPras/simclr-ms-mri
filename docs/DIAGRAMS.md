# Architecture Diagrams: Longitudinal MS Brain MRI Pipeline

All diagrams below are compiled from standalone **LaTeX TikZ** sources ([`docs/figures/tikz/`](figures/tikz/)) embedding real ISBI 2015 3D brain MRI slices into vector PDFs and 300-DPI PNGs via [`scripts/generate_diagrams.py`](../scripts/generate_diagrams.py).

---

## Figure 1: 4-Modality 3D MRI, Zero-Leakage LOPO Split & Aligned $64^3$ Slicing

![4-Modality 3D MRI, Zero-Leakage LOPO Split & Aligned 64³ Slicing](figures/fig1_data_slicing_lopo.png)

> Sources: [TikZ source](figures/tikz/fig1_data_slicing_lopo.tex) | [Vector PDF](figures/fig1_data_slicing_lopo.pdf)

* **4-Modality Input & Normalization:** Stacks co-registered `PD-w`, `T2-w`, `MPRAGE (T1)`, and `FLAIR` volumes ($181 \times 217 \times 181$) and applies per-visit, per-modality brain foreground Z-score normalization ($\Omega$).
* **Zero-Leakage LOPO-CV:** Builds all ordered forward pairs $(t_i < t_j)$ and isolates `training01` (`6` pairs, `0%` exposure) from both **SimCLR Pool** (`18` subjects, `133` pairs) and **Seg Train** (`4` labeled subjects, `28` pairs).
* **Aligned $64^3$ Slicing:** Extracts synchronous $64^3$ patches across $(t_1, t_2)$ for either SSL (`MNI anchors + Cutout`) or downstream segmentation (`3:1 lesion-enriched`).

---

## Figure 2: Phase B — Hybrid Longitudinal SimCLR + Auxiliary $\Delta t$

![Phase B Hybrid Longitudinal SimCLR + Auxiliary Δt](figures/fig2_phase_b_simclr.png)

> Sources: [TikZ source](figures/tikz/fig2_phase_b_simclr.tex) | [Vector PDF](figures/fig2_phase_b_simclr.pdf)

* **Selective Deep Unfreezing:** Freezes early spatial layers (`Frozen early`, eval norm stats locked) while adapting deeper semantic stages (`Unfrozen deep`: `layer3+layer4` or `down_layers.2+3`).
* **Anti-Shortcut Contrastive Branch:** `3D Cutout + Aug` and canonical MNI anchors feed `MLP g_φ` onto the unit hypersphere optimized with **Patient-Masked NT-Xent** ($\tau = 0.15$).
* **Anti-Collapse Temporal Branch:** Predicts normalized visit gap $\widehat{\Delta t}$ from representation difference $\Delta z = z_{t_2} - z_{t_1}$ via `MLP h_ψ` + `SmoothL1` loss ($\mathcal{L}_{\text{SSL}}$).

---

## Figure 3: `SiameseLongitudinalUNet3D` & 3-State MS Lesion Evolution

![SiameseLongitudinalUNet3D & 3-State MS Lesion Evolution](figures/fig3_siamese_unet_evolution.png)

> Sources: [TikZ source](figures/tikz/fig3_siamese_unet_evolution.tex) | [Vector PDF](figures/fig3_siamese_unet_evolution.pdf)

* **Siamese Encoder & Temporal Differencing:** Encodes $(x_{t_1}, x_{t_2})$ without $M_{t_1}$ at input using either **MedicalNet ResNet-18** or **MONAI BraTS SegResNet**, then computes multi-scale $[F_{t_2}, \Delta F, |\Delta F|]$ maps ($D^{(l)}$).
* **$\Delta t$ Conditioning & 3D U-Net Decoding:** Modulates the bottleneck with `FiLM(Δt)` and decodes with `skip` connections plus a full-resolution `Raw 1× skip` to predict $\hat{M}_{t_2}$.
* **Clinical Evolution Map:** Full-volume `3D Sliding Window` prediction $\hat{M}_{t_2}$ is compared post-hoc against $M_{t_1}$ to reveal **Stable (`Blue`)**, **New / Enlarging (`Red`)**, and **Shrinking (`Green`)** lesions.
