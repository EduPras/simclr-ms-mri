# Longitudinal MS Brain MRI Lesion Evolution (`SimCLR` + `3D Siamese U-Net`)

A PyTorch + MONAI pipeline that tracks **how Multiple Sclerosis (MS) white-matter plaques grow, shrink, or stay stable between MRI visits** on the **ISBI 2015 Longitudinal MS Lesion Dataset**.

The core challenge is **label scarcity**: out of **19 patients (`82` 3D scans)**, only **5 patients** have expert lesion masks, while **14 test patients** have no masks at all. We test whether self-supervised pretraining (**Phase B**) on all available unlabeled visit pairs improves longitudinal lesion segmentation over an off-the-shelf frozen pretrained backbone (**Phase A**).

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/figures/hero_modalities.png" width="100%" alt="Four Co-Registered 3D MRI Sequences" />
    </td>
    <td width="50%" align="center">
      <img src="docs/figures/hero_longitudinal_pair.png" width="100%" alt="Longitudinal Visit 1 vs Visit 2 and Expert Rater Borders" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="docs/figures/hero_segmentation_comparison.png" width="100%" alt="Ground Truth vs Phase A Frozen vs Phase B Longitudinal SimCLR on Unseen Patient training01" />
</p>

<p align="center">
  <img src="docs/figures/hero_z_sweep.gif" width="100%" alt="Animated 3D Axial Slice Sweep across Z=40..128 with Mid-Sagittal Locator and Z-Slider" />
</p>

> *Interactive-style 3D slice sweep (`z = 40 → 128`, pausing at peak evolution slice `z = 97`) across held-out patient `training01`, showing baseline Visit $`t_1`$, ground-truth evolution, frozen BraTS Phase A, and SimCLR-adapted Phase B predictions.*

> **What you are seeing above:** Given only two co-registered 3D MRI scans—baseline Visit $`t_1`$ and follow-up Visit $`t_2`$ (**no baseline mask is given as input**)—the model predicts the 3D Visit $`t_2`$ lesion mask ($`\hat{M}_{t_2}`$). Comparing that prediction post-hoc against Visit $`t_1`$ maps **Stable plaques** ($`M_{t_1} \cap \hat{M}_{t_2}`$), **New / Enlarging progression** ($`\hat{M}_{t_2} \setminus M_{t_1}`$), and **Shrinking / Resolved plaques** ($`M_{t_1} \setminus \hat{M}_{t_2}`$).

---

## What Are Phase A and Phase B?

Every segmentation model in this project has two parts:
1. **The Encoder (Feature Extractor):** A pretrained 3D network (`MedicalNet ResNet-18` or `MONAI BraTS SegResNet`) that reads raw 3D MRI scans and summarizes textures, anatomy, and bright white-matter plaques at multiple scales.
2. **The Decoder (`SiameseLongitudinalUNet3D`):** A lightweight 3D U-Net trained from scratch to compare Visit $`t_1`$ vs. Visit $`t_2`$ features and paint the Visit $`t_2`$ lesion mask.

To measure whether self-supervised pretraining genuinely helps when labeled patients are scarce, **Phase A** and **Phase B** run an apples-to-apples test on the exact same held-out validation patient (`training01`, `6` visit pairs, 0% exposure):

| Stage | What Gets Trained? | Data Used | What It Measures |
| :--- | :--- | :--- | :--- |
| **Phase A: Frozen Baseline** | **Encoder is 100% frozen.** Only the new decoder is trained. | **4 labeled patients** (`28` visit pairs) | How well off-the-shelf pretraining works out of the box on MS MRI. |
| **Phase B · Step 1: Unlabeled SimCLR** | **Deep encoder layers are unlocked** and adapted without lesion masks. Early edge layers stay frozen. | **18 patients** (`133` visit pairs: `14` unlabeled test + `4` train, **0 masks**) | Teaches the encoder subtle MS white-matter plaque structure instead of generic organs or brain tumors. |
| **Phase B · Step 2: Frozen Re-Test** | **Adapted encoder is frozen again.** An identical fresh decoder is trained from scratch. | **Same 4 labeled patients** (`28` visit pairs) | Isolates the exact downstream Dice gain caused purely by unlabeled longitudinal pretraining. |

---

## How the Pipeline Works (Step by Step)

### 1. Data Preprocessing, Zero-Leakage Split & Aligned 64³ Slicing
![4-Modality 3D MRI, Zero-Leakage LOPO Split & Aligned 64³ Slicing](docs/figures/fig1_data_slicing_lopo.png)

* **4 Co-Registered 3D MRI Sequences:** Each visit provides aligned `FLAIR`, `MPRAGE (T1)`, `T2-w`, and `PD-w` volumes ($`181 \times 217 \times 181`$, $`1\,\text{mm}^3`$ MNI atlas space). Each modality highlights different tissue properties (e.g., hyperintense lesions on `FLAIR`, chronic dark "T1 black holes" on `MPRAGE`).
* **Brain Foreground Z-Score Normalization ($`\Omega`$):** Unlike CT scans, MRI voxel values have no fixed physical unit—scanner brightness drifts between Visit 1 and Visit 2. We subtract the mean and divide by the standard deviation **strictly inside the brain mask ($`\Omega`$)** while keeping outside air at exact `0`, so voxel differences reflect tissue change rather than scanner gain shifts.
* **Zero-Leakage Leave-One-Patient-Out (`LOPO-CV`):** Splitting longitudinal MRI datasets by 2D slice or visit pair leaks patient brain geometry into validation. Instead, all ordered forward pairs ($`t_i < t_j`$) are grouped by patient: Fold 0 holds out `training01` (`6` pairs) from **both** Phase B SimCLR (`18` subjects, `133` pairs) and supervised decoder training (`4` subjects, `28` pairs).
* **Aligned 64³ 3D Patch Slicing:** Full 3D MRI volumes are too heavy for large-batch 3D training, so we extract matching $`64^3`$ cubes centered at the same brain coordinate in Visit $`t_1`$ and Visit $`t_2`$ (`MNI anchors + Cutout` for SimCLR; `3:1` lesion-to-brain sampling for segmentation).

---

### 2. Phase B: Longitudinal SimCLR + Auxiliary Δt Head
![Phase B Hybrid Longitudinal SimCLR + Auxiliary Δt](docs/figures/fig2_phase_b_simclr.png)

* **Contrastive Learning & `Patient-Masked NT-Xent`:** `SimCLR` learns without labels by pulling together embeddings of matching $`64^3`$ patches from Visit $`t_1`$ and Visit $`t_2`$ (`pull` $`u_i, v_i`$) while pushing apart unrelated patches in the batch (`NT-Xent` with temperature $`\tau = 0.15`$). Because `64` pairs come from only `18` patients, a batch contains multiple patches from the same person; **`Patient-Masked NT-Xent`** hides same-patient patches from the negative list so the model is not penalized for recognizing similar anatomy within the same brain.
* **Defeating the `MNI Coordinate Shortcut` (`MNI Anchors + 3D Cutout`):** Because all scans are aligned to the standard MNI brain template, naive SimCLR cheats in ~5 epochs by matching gross $`(x,y,z)`$ coordinates instead of reading lesion texture (which *hurt* downstream Dice in early prototypes). Sampling **hard negatives from the same white-matter region across different patients** (`4` canonical MNI anchors) and masking random 3D blocks (**`3D Cutout`** + gamma/noise/rotation jitter) blocks coordinate cheating.
* **Preventing Lesion Collapse (`Auxiliary Δt Head`):** Pulling Visit $`t_1`$ and Visit $`t_2`$ closer creates a paradox: if the encoder makes $`z_{t_1}`$ and $`z_{t_2}`$ *identical*, downstream subtraction ($`F_{t_2} - F_{t_1}`$) loses the plaque growth signal. An auxiliary MLP head ($`h_\psi`$) predicts the normalized visit gap $`\widehat{\Delta t}`$ from representation difference $`\Delta z = z_{t_2} - z_{t_1}`$ using `SmoothL1` loss, forcing the encoder to preserve real longitudinal change ($`\mathcal{L}_{\text{SSL}}`$).

---

### 3. Downstream `SiameseLongitudinalUNet3D` & Lesion Evolution
![SiameseLongitudinalUNet3D & 3-State MS Lesion Evolution](docs/figures/fig3_siamese_unet_evolution.png)

* **Siamese Encoder & Feature Differencing:** *"Siamese"* means Visit $`t_1`$ and Visit $`t_2`$ are processed by the exact same frozen encoder weights ($`f_\theta`$). At every resolution scale $`l`$, a fusion block combines current features ($`F^{(l)}_{t_2}`$), signed change ($`F^{(l)}_{t_2} - F^{(l)}_{t_1}`$, separating growing vs. shrinking plaques), and unsigned change magnitude ($`\lvert F^{(l)}_{t_2} - F^{(l)}_{t_1}\rvert`$). Baseline mask $`M_{t_1}`$ is **never** passed as input so the decoder cannot copy it.
* **Time-Gap Conditioning (`FiLM(Δt)`):** Two scans taken `3` visits apart evolve differently from scans `1` visit apart. **`FiLM`** (*Feature-wise Linear Modulation*) passes scalar $`\Delta t`$ through a tiny MLP to scale and shift deep bottleneck channels before the 3D U-Net decoder reconstructs the Visit $`t_2`$ mask (plus a `Raw 1× skip` from $`x_{t_2}`$ and $`x_{t_2} - x_{t_1}`$ for sharp boundaries).
* **Full-Volume `3D Sliding Window`:** During evaluation, a $`64^3`$ window slides across the full $`181 \times 217 \times 181`$ brain with 50% Gaussian-weighted overlap to predict $`\hat{M}_{t_2}`$, which is compared against ground-truth $`M_{t_1}`$ to output the 3-state clinical evolution map.

---

## Why We Compared Two 3D Backbones

| Property | MedicalNet 3D `ResNet-18` | MONAI BraTS `SegResNet` |
| :--- | :--- | :--- |
| **Original Pretraining** | `Med3D`: 23 mixed 3D CT/MRI organ datasets (**1 input channel**) | MONAI `brats_mri_segmentation`: 3D brain tumors (**4 MRI channels**) |
| **How 4 MS Sequences Fit** | **Weight Inflation:** Copies the 1-ch first filter across 4 channels ($`W_{4\text{ch}} = \frac{1}{4}\text{repeat}(W_{1\text{ch}}, 4)`$) to preserve activation scale | **Channel Permutation:** Reorders `[FLAIR, T1, T2, PD]` via `[3, 1, 2, 0]` to match BraTS `[T1c, T1, T2, FLAIR]` |
| **First-Layer Spatial Resolution** | **Stride-2 conv + maxpool** (`1/4×` spatial size early → blurs tiny $`2\text{–}4\,\text{mm}`$ MS plaques) | **Full-resolution `1×` `convInit` stem** (keeps crisp punctate plaque detail) |
| **Normalization** | `BatchNorm3d` (requires locking frozen running stats in Phase B) | `GroupNorm` (stable even with small 3D medical batch sizes) |

---

## Fold 0 Results (Held-Out Unseen Patient `training01`, 0% Leakage)

Evaluated across all `6` forward visit pairs of `training01` (`Human Inter-Rater Agreement = 0.7342` Dice between `mask1` and `mask2` across 21 scans):

| Backbone & Training Phase | Overall $`t_2`$ Dice (↑) | New / Enlarging Dice (↑) | Stable Plaque Dice (↑) | ΔVol MAE (↓, mL) |
| :--- | :---: | :---: | :---: | :---: |
| **MedicalNet ResNet-18 — Phase A (Frozen)** | `0.6310` | `0.3075` | `0.7235` | `7.143` |
| **MedicalNet ResNet-18 — Phase B (+ SimCLR)** | `0.6668` (`+0.0358`) | `0.3770` (`+0.0695`) | `0.7510` (`+0.0275`) | `6.137` |
| **BraTS SegResNet — Phase A (Frozen)** | `0.6532` | `0.3608` | `0.7841` | **`2.569`** |
| **BraTS SegResNet — Phase B (+ SimCLR)** | **`0.7032` (`+0.0499`)** | **`0.4236` (`+0.0628`)** | **`0.7868` (`+0.0027`)** | `4.977` |

**Takeaways:**
1. **Unlabeled Longitudinal SimCLR Works:** On **both** architectures trained with only `4` labeled subjects, adding Phase B unlabeled pretraining improved overall Dice by **`+0.036` to `+0.050`** and delivered the biggest jump on **New / Enlarging plaques** (`+0.063` to `+0.070`).
2. **Domain & `1×` Resolution Matter:** `BraTS SegResNet` beat `MedicalNet ResNet-18` across every overlap metric (`0.7032` vs. `0.6668` Dice) and reached **95.8% of the human inter-rater agreement ceiling (`0.7342`)**.
3. **Volume Calibration Trade-Off:** At a fixed `0.5` probability threshold, BraTS Phase B produced sharper, higher-precision masks (`0.703` Dice) that slightly under-estimated total lesion volume (`11.75 mL` vs. `16.65 mL` GT), increasing `ΔVol MAE` (`4.98` vs. `2.57 mL`).

---

## Project Structure & Further Reading

> See [docs/THEORY_AND_RESULTS.md](docs/THEORY_AND_RESULTS.md) for mathematical derivations and Fold 0 training logs. Diagrams and 300-DPI hero images are built reproducibly via `python3 scripts/generate_diagrams.py`.

```text
simclr-ms-mri/
├── configs/
│   ├── default.yaml                 # Hyperparameters for MedicalNet 3D ResNet-18
│   └── brats_segresnet.yaml         # Hyperparameters for MONAI BraTS SegResNet
├── docs/
│   ├── THEORY_AND_RESULTS.md        # Mathematical theory, derivations & Fold 0 logs
│   └── figures/                     # 300-DPI hero PNGs, LaTeX TikZ sources (tikz/), PDFs & MRI assets
├── scripts/
│   ├── generate_diagrams.py         # Builds 300-DPI hero PNGs & compiles TikZ figures (pdflatex -> PDF/PNG)
│   └── generate_z_sweep.py          # Renders the 3D axial Z-slice sweep GIF (with sagittal locator & slider)
├── src/
│   ├── data/
│   │   ├── isbi_dataset.py          # ISBI 2015 NIfTI discovery, visit-pair builder & zero-leakage LOPO splits
│   │   └── transforms.py            # Foreground Z-score norm, GPU-batched 3D SimCLR & lesion patch samplers
│   ├── models/
│   │   ├── backbones/
│   │   │   ├── base.py              # BaseLongitudinalBackbone shared interface
│   │   │   ├── medicalnet_resnet.py # 3D MedicalNet ResNet-18 with 4-channel weight inflation
│   │   │   └── brats_segresnet.py   # MONAI brats_mri_segmentation (SegResNet) backbone wrapper
│   │   ├── simclr.py                # LongitudinalSimCLR3D (projection head + auxiliary Δt head)
│   │   └── segmentation_decoder.py  # Dynamic multi-scale SiameseLongitudinalUNet3D + FiLM(Δt)
│   ├── losses/
│   │   ├── contrastive_loss.py      # PatientMaskedNTXentLoss & HybridLongitudinalSSLLoss
│   │   └── segmentation_loss.py     # EvolutionWeightedDiceFocalLoss (2× weight on evolving voxels)
│   ├── engine/
│   │   ├── trainer.py               # Mixed-precision (BF16/FP16) training loops
│   │   └── evaluator.py             # Paired 3D sliding-window inference & longitudinal evolution metrics
│   └── utils/
│       ├── config.py                # YAML loader & deterministic seeding
│       └── visualization.py         # 4-modality MRI, lesion evolution overlay & benchmark bar figures
├── notebooks/
│   ├── 01_data_exploration.ipynb                 # EDA, 4-modality MRI slices, trajectories & inter-rater Dice
│   ├── 02a_resnet18_phase_a_frozen.ipynb         # ResNet-18 Phase A: Frozen MedicalNet + Siamese Decoder
│   ├── 02b_resnet18_phase_b_simclr.ipynb         # ResNet-18 Phase B: Longitudinal SimCLR + Evaluation
│   ├── 03a_brats_segresnet_phase_a_frozen.ipynb  # BraTS SegResNet Phase A: Frozen BraTS + Siamese Decoder
│   └── 03b_brats_segresnet_phase_b_simclr.ipynb  # BraTS SegResNet Phase B: Longitudinal SimCLR + Evaluation
└── tests/
    └── test_pipeline.py             # End-to-end automated unit & integration tests
```

## Quickstart

```bash
pip install -r requirements.txt
pip install -e .
pytest tests/test_pipeline.py -v
```

To run the milestone notebooks on Google Colab Pro (L4/A100 GPU), place ISBI 2015 under `/content/drive/MyDrive/masters/data` and run `notebooks/01` → `02a`/`02b` (ResNet-18) or `03a`/`03b` (BraTS SegResNet).
