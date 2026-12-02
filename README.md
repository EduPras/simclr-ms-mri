# Longitudinal MS Brain MRI Analysis with Pretrained 3D Backbones & Contrastive Learning

A modular PyTorch + MONAI deep learning pipeline for **longitudinal Multiple Sclerosis (MS) white matter lesion evolution analysis** on the **ISBI 2015 Longitudinal MS Lesion Dataset**, comparing **MedicalNet 3D ResNet-18** and **MONAI BraTS `SegResNet`** with **Hybrid Longitudinal SimCLR**.

Given a pair of co-registered longitudinal brain MRI scans ($`x_{t_1}, x_{t_2}`$) across 4 sequences (`FLAIR`, `MPRAGE/T1-w`, `T2-w`, `PD-w`) separated by visit interval $`\Delta t = t_2 - t_1`$, this pipeline predicts the **evolved $`t_2`$ 3D lesion segmentation mask** ($`\hat{M}_{t_2}`$) without receiving $`M_{t_1}`$ at input, and derives a 3-state **Longitudinal Lesion Evolution Map**:
- **Stable Lesion:** $`M_{t_1} \cap \hat{M}_{t_2}`$
- **New / Enlarging Lesion (Disease Progression):** $`\hat{M}_{t_2} \setminus M_{t_1}`$
- **Shrinking / Resolving Lesion:** $`M_{t_1} \setminus \hat{M}_{t_2}`$

---

## Visual Architecture Overview

> See [docs/THEORY_AND_RESULTS.md](docs/THEORY_AND_RESULTS.md) for mathematical derivations and full experimental analysis. Diagrams are compiled from standalone LaTeX TikZ sources (`docs/figures/tikz/`) via `python3 scripts/generate_diagrams.py`.

### 1. 4-Modality 3D MRI, Zero-Leakage LOPO Split & Aligned 64³ Slicing
![4-Modality 3D MRI, Zero-Leakage LOPO Split & Aligned 64³ Slicing](docs/figures/fig1_data_slicing_lopo.png)

> Sources: [TikZ source](docs/figures/tikz/fig1_data_slicing_lopo.tex) | [Vector PDF](docs/figures/fig1_data_slicing_lopo.pdf)

* **4-Modality Input & Normalization:** Stacks co-registered `PD-w`, `T2-w`, `MPRAGE (T1)`, and `FLAIR` volumes ($`181 \times 217 \times 181`$) and applies per-visit, per-modality brain foreground Z-score normalization ($`\Omega`$).
* **Zero-Leakage LOPO-CV:** Builds all ordered forward pairs ($`t_i < t_j`$) and isolates `training01` (`6` pairs, `0%` exposure) from both **SimCLR Pool** (`18` subjects, `133` pairs) and **Seg Train** (`4` labeled subjects, `28` pairs).
* **Aligned 64³ Slicing:** Extracts synchronous $`64^3`$ patches across ($`t_1, t_2`$) for either SSL (`MNI anchors + Cutout`) or downstream segmentation (`3:1 lesion-enriched`).

### 2. Phase B: Hybrid Longitudinal SimCLR + Auxiliary Δt
![Phase B Hybrid Longitudinal SimCLR + Auxiliary Δt](docs/figures/fig2_phase_b_simclr.png)

> Sources: [TikZ source](docs/figures/tikz/fig2_phase_b_simclr.tex) | [Vector PDF](docs/figures/fig2_phase_b_simclr.pdf)

* **Selective Deep Unfreezing:** Freezes early spatial layers (`Frozen early`, eval norm stats locked) while adapting deeper semantic stages (`Unfrozen deep`: `layer3+layer4` or `down_layers.2+3`).
* **Anti-Shortcut Contrastive Branch:** `3D Cutout + Aug` and canonical MNI anchors feed `MLP g_φ` onto the unit hypersphere optimized with **Patient-Masked NT-Xent** ($`\tau = 0.15`$).
* **Anti-Collapse Temporal Branch:** Predicts normalized visit gap $`\widehat{\Delta t}`$ from representation difference $`\Delta z = z_{t_2} - z_{t_1}`$ via `MLP h_ψ` + `SmoothL1` loss ($`\mathcal{L}_{\text{SSL}}`$).

### 3. Downstream `SiameseLongitudinalUNet3D` & 3-State Lesion Evolution
![SiameseLongitudinalUNet3D & 3-State MS Lesion Evolution](docs/figures/fig3_siamese_unet_evolution.png)

> Sources: [TikZ source](docs/figures/tikz/fig3_siamese_unet_evolution.tex) | [Vector PDF](docs/figures/fig3_siamese_unet_evolution.pdf)

* **Siamese Encoder & Temporal Differencing:** Encodes ($`x_{t_1}, x_{t_2}`$) without $`M_{t_1}`$ at input using either **MedicalNet ResNet-18** or **MONAI BraTS SegResNet**, then computes multi-scale $`[F_{t_2}, \Delta F, \lvert \Delta F \rvert]`$ maps ($`D^{(l)}`$).
* **Δt Conditioning & 3D U-Net Decoding:** Modulates the bottleneck with `FiLM(Δt)` and decodes with `skip` connections plus a full-resolution `Raw 1× skip` to predict $`\hat{M}_{t_2}`$.
* **Clinical Evolution Map:** Full-volume `3D Sliding Window` prediction $`\hat{M}_{t_2}`$ is compared post-hoc against $`M_{t_1}`$ to reveal **Stable (`Blue`)**, **New / Enlarging (`Red`)**, and **Shrinking (`Green`)** lesions.

---

## Fold 0 Experimental Results (Held-Out Patient `training01`, 0% Leakage)

Evaluated across all `6` forward visit pairs of `training01` using full-volume 3D Gaussian sliding-window inference (`Human Inter-Rater Ceiling = 0.7342` Dice across `mask1` vs. `mask2`):

| Backbone & Training Phase | Overall $`t_2`$ Dice (↑) | New / Enlarging Dice (↑) | Stable Plaque Dice (↑) | ΔVol MAE (↓, mL) |
| :--- | :---: | :---: | :---: | :---: |
| **MedicalNet ResNet-18 — Phase A (Frozen)** | `0.6310` | `0.3075` | `0.7235` | `7.143` |
| **MedicalNet ResNet-18 — Phase B (+ SimCLR)** | `0.6668` (`+0.0358`) | `0.3770` (`+0.0695`) | `0.7510` (`+0.0275`) | `6.137` |
| **BraTS SegResNet — Phase A (Frozen)** | `0.6532` | `0.3608` | `0.7841` | **`2.569`** |
| **BraTS SegResNet — Phase B (+ SimCLR)** | **`0.7032` (`+0.0499`)** | **`0.4236` (`+0.0628`)** | **`0.7868` (`+0.0027`)** | `4.977` |

**Key Findings:**
- **Longitudinal SimCLR consistently improves MS lesion segmentation** across both encoders (`+0.036` to `+0.050` overall $`t_2`$ Dice) using only **4 labeled training subjects** plus **14 unlabeled test subjects**, with the biggest gains on subtle **New / Enlarging plaques** (`+0.063` to `+0.070` Dice).
- **BraTS `SegResNet` outperforms MedicalNet ResNet-18** across all overlap metrics (`0.7032` vs. `0.6668` Dice) thanks to native 4-channel brain MRI priors (`[3, 1, 2, 0]` mapping), `GroupNorm` stability, and a full-resolution `1×` stem (`convInit`) that preserves small MS plaques.
- **Approaching Human Expert Agreement:** Reaching **`0.7032` Dice** with only 4 labeled training patients attains **95.8%** of the **`0.7342`** human inter-rater agreement ceiling.

---

## Key Architectural Highlights

1. **Modular 3D Volumetric Backbones (`src/models/backbones/`)**
   - **MedicalNet 3D ResNet-18 (`medicalnet_resnet.py`):** Med3D pretrained on 23 3D medical datasets (`bias_downsample=True`), adapted from 1 channel to 4 MRI sequences (`[FLAIR, MPRAGE, T2, PD]`) via **Weight Inflation** ($`W_{4\text{ch}} = \frac{1}{4}\text{repeat}(W_{1\text{ch}}, 4)`$).
   - **BraTS SegResNet (`brats_segresnet.py`):** MONAI Model Zoo `brats_mri_segmentation` bundle natively pretrained on 4-channel 3D brain MRI (`[T1c, T1, T2, FLAIR]`) with `GroupNorm` and full-resolution `convInit` (reordered from ISBI via `channel_permutation: [3, 1, 2, 0]`).

2. **Two-Phase Longitudinal Representation Learning**
   - **Phase A (Frozen Pretrained Baseline):** Freezes 100% of the backbone and trains the **Siamese Multi-Scale Temporal-Difference 3D U-Net Decoder** (`SiameseLongitudinalUNet3D`) using $`[F^{(l)}_{t_2},\; F^{(l)}_{t_2} - F^{(l)}_{t_1},\; \lvert F^{(l)}_{t_2} - F^{(l)}_{t_1}\rvert]`$ and **FiLM ($`\Delta t`$) time-interval conditioning**.
   - **Phase B (Hybrid Longitudinal SimCLR + Auxiliary Δt Head):** Fine-tunes deeper stages (`layer3`+`layer4` for ResNet-18, `down_layers.2`+`down_layers.3` for BraTS SegResNet) on anatomically aligned $`64^3`$ foreground brain patch pairs across visits using **Patient-Masked NT-Xent Contrastive Loss** + **Cross-Patient Hard Negatives + 3D Cutout** + an **Auxiliary Temporal Interval ($`\Delta t`$) Head** $`h_\psi([z_{t_2} - z_{t_1}, \lvert z_{t_2} - z_{t_1}\rvert]) \rightarrow \widehat{\Delta t}`$.

3. **Strict Zero-Leakage Patient-Level Validation (`src/data/isbi_dataset.py`)**
   - Implements **5-Fold Leave-One-Patient-Out Cross-Validation (LOPO-CV)** across the 5 labeled ISBI 2015 subjects (`training01`–`training05`).
   - In every fold, the held-out validation patient is excluded from **both** Longitudinal SimCLR pretraining and supervised segmentation training.
   - Leverages the 14 unlabeled ISBI 2015 test subjects (`test01`–`test14`, 61 scans) + 4 active training patients (18 patients total, 133 forward visit pairs) for self-supervised Phase B SimCLR adaptation.

4. **GPU & Colab Pro / L4 Performance Optimizations**
   - Whole-dataset in-RAM caching (`InMemoryVolumeCache`) to eliminate Google Drive I/O stalls during training.
   - Vectorized GPU-batched 3D SimCLR augmentations (`apply_simclr_3d_augmentation_batch`) + `persistent_workers`, cutting 40-epoch BraTS SimCLR on an NVIDIA L4 from `>40 min` to `16.8 min`.
   - Native `bfloat16` mixed-precision training (`torch.amp.autocast`) and Gaussian-blended 3D `sliding_window_inference` over full $`181 \times 217 \times 181`$ volumes.

---

## Project Structure

```text
simclr-ms-mri/
├── configs/
│   ├── default.yaml                 # Hyperparameters for MedicalNet 3D ResNet-18 pipeline
│   └── brats_segresnet.yaml         # Hyperparameters for MONAI BraTS SegResNet pipeline
├── docs/
│   ├── THEORY_AND_RESULTS.md        # Mathematical theory, notebook walkthrough & Fold 0 benchmarks
│   └── figures/                     # LaTeX TikZ sources (tikz/), vector PDFs, 300-DPI PNGs & slice assets
├── scripts/
│   └── generate_diagrams.py         # Compiles LaTeX TikZ diagrams (pdflatex -> PDF & 300-DPI PNG)
├── src/
│   ├── data/
│   │   ├── isbi_dataset.py          # Flexible ISBI 2015 NIfTI scanner, visit-pair builder, zero-leakage LOPO splits
│   │   └── transforms.py            # Foreground Z-score norm, GPU/CPU 3D SimCLR & lesion-aware patch samplers
│   ├── models/
│   │   ├── backbones/
│   │   │   ├── base.py              # BaseLongitudinalBackbone interface
│   │   │   ├── medicalnet_resnet.py # 3D MedicalNet ResNet-18 with 4-channel weight inflation
│   │   │   └── brats_segresnet.py   # MONAI Model Zoo brats_mri_segmentation (SegResNet) wrapper
│   │   ├── simclr.py                # LongitudinalSimCLR3D (MLP projection head + auxiliary Δt difference head)
│   │   └── segmentation_decoder.py  # Dynamic multi-scale SiameseLongitudinalUNet3D with FiLM(Δt) modulation
│   ├── losses/
│   │   ├── contrastive_loss.py      # PatientMaskedNTXentLoss & HybridLongitudinalSSLLoss
│   │   └── segmentation_loss.py     # EvolutionWeightedDiceFocalLoss emphasizing dynamic lesion voxels
│   ├── engine/
│   │   ├── trainer.py               # BF16/FP16 AMP training loops for Phase B SimCLR and Downstream Segmentation
│   │   └── evaluator.py             # Paired 3D sliding-window full-volume inference & longitudinal evolution metrics
│   └── utils/
│       ├── config.py                # YAML configuration loader & deterministic seeding
│       └── visualization.py         # Portfolio figures: 3D evolution maps, feature difference heatmaps, trajectories
├── notebooks/
│   ├── 01_data_exploration.ipynb                 # EDA, 4-modality orthoslices, trajectories, inter-rater Dice
│   ├── 02a_resnet18_phase_a_frozen.ipynb         # ResNet-18 Phase A: Frozen MedicalNet + Siamese Decoder
│   ├── 02b_resnet18_phase_b_simclr.ipynb         # ResNet-18 Phase B: Longitudinal SimCLR + Benchmark
│   ├── 03a_brats_segresnet_phase_a_frozen.ipynb  # BraTS SegResNet Phase A: Frozen BraTS + Siamese Decoder
│   └── 03b_brats_segresnet_phase_b_simclr.ipynb  # BraTS SegResNet Phase B: Longitudinal SimCLR + Benchmark
└── tests/
    └── test_pipeline.py             # Automated unit & integration tests on synthetic 3D volumes
```

---

## Quickstart (Local & Google Colab Pro)

### 1. Local Installation & Unit Testing
```bash
pip install -r requirements.txt
pip install -e .
pytest tests/test_pipeline.py -v
```

### 2. Running in Google Colab Pro
1. Place the ISBI 2015 dataset under `/content/drive/MyDrive/masters/data` on Google Drive.
2. Upload or clone this repository to `/content/drive/MyDrive/masters/simclr-ms-mri`.
3. Open and run the milestone notebooks in order:
   - `notebooks/01_data_exploration.ipynb`
   - `notebooks/02a_resnet18_phase_a_frozen.ipynb` & `02b_resnet18_phase_b_simclr.ipynb` (MedicalNet ResNet-18 track)
   - `notebooks/03a_brats_segresnet_phase_a_frozen.ipynb` & `03b_brats_segresnet_phase_b_simclr.ipynb` (BraTS SegResNet track)
