# Longitudinal MS Brain MRI Analysis: Concepts, Mathematical Theory & Experimental Results

This document explains the end-to-end concepts, mathematical formulations, dual-backbone design, and Fold 0 experimental results across the five milestone notebooks in `notebooks/`:

1. **`01_data_exploration.ipynb`** — MRI sequence physics, foreground Z-score normalization, combinatorial visit pairing, zero-leakage Leave-One-Patient-Out cross-validation (LOPO-CV), and human inter-rater baseline.
2. **`02a_resnet18_phase_a_frozen.ipynb` & `03a_brats_segresnet_phase_a_frozen.ipynb`** — Pretrained 3D encoders (MedicalNet ResNet-18 vs. MONAI BraTS `SegResNet`), Siamese multi-scale temporal differencing, Time-Interval FiLM($`\Delta t`$) conditioning, evolution-weighted Dice+Focal loss, synchronous 3D sliding-window inference, and Phase A baselines.
3. **`02b_resnet18_phase_b_simclr.ipynb` & `03b_brats_segresnet_phase_b_simclr.ipynb`** — Patient-Masked NT-Xent contrastive learning, overcoming the MNI coordinate shortcut, the Auxiliary $`\Delta t`$ difference head, and Phase A vs. Phase B Fold 0 benchmarks.

---

## Workflow Overview

Given two co-registered 4-modality 3D brain MRI volumes ($`x_{t_1}, x_{t_2}`$) from the same patient separated by normalized visit gap $`\Delta t = (t_2 - t_1)/4.0`$, the pipeline predicts the **evolved $`t_2`$ 3D white-matter lesion mask** ($`\hat{M}_{t_2}`$) without receiving $`M_{t_1}`$ as an input channel (preventing the decoder from lazily copying the baseline mask). Comparing $`\hat{M}_{t_2}`$ against $`M_{t_1}`$ post-hoc yields a 3-state **Longitudinal Lesion Evolution Map**:

- **Stable Plaque:** $`M_{t_1} \cap \hat{M}_{t_2}`$
- **New / Enlarging Plaque (Progression):** $`\hat{M}_{t_2} \setminus M_{t_1}`$
- **Shrinking / Resolving Plaque:** $`M_{t_1} \setminus \hat{M}_{t_2}`$

---

## 1. Data Exploration & Zero-Leakage LOPO (`01_data_exploration.ipynb`)

**Goal:** Understand the physics and structure of the ISBI 2015 Longitudinal MS Lesion Dataset, enforce a strict zero-leakage patient split, and measure the **human expert performance ceiling**.

### 1.1 Multi-Sequence 3D MRI Contrast Physics
Every patient session $`t`$ provides 4 co-registered 3D volumes of shape $`181 \times 217 \times 181`$ at $`1\,\text{mm}^3`$ isotropic resolution in MNI standard anatomical space:

| Sequence | Physical / Clinical Contrast | Role in MS Lesion Detection |
| :--- | :--- | :--- |
| **FLAIR** | Fluid-Attenuated Inversion Recovery (suppresses free CSF signal) | Primary sequence where periventricular and deep white-matter MS plaques appear bright (hyperintense). |
| **MPRAGE (T1-w)** | $`T_1`$-weighted high-resolution structural anatomy | Captures cortical/ventricular boundaries; chronic severe demyelination ("T1 black holes") appears hypointense. |
| **T2-w** | $`T_2`$-weighted water/edema sensitivity | High sensitivity to inflammation and edema, particularly in the posterior fossa/brainstem. |
| **PD-w** | Proton Density-weighted | Complementary tissue water contrast improving lesion-to-CSF separation. |

### 1.2 Foreground Z-Score Normalization (Math)
Unlike CT (where voxel values are calibrated in Hounsfield Units), MRI signal intensities have arbitrary scanner-dependent scales that drift across visits $`t_1 \to t_2`$. Feeding raw intensities directly into a difference operator ($`x_{t_2} - x_{t_1}`$) would highlight global scanner gain/offset shifts instead of focal lesion evolution.

In `src/data/transforms.py`, we compute the non-zero brain parenchyma mask $`\Omega = \{v \mid \exists c \in \{1,2,3,4\},\; \lvert I_c(v) \rvert > \epsilon\}`$ and apply per-visit, per-modality Z-score normalization **strictly inside $`\Omega`$**:

```math
\tilde{I}_c(v) = \begin{cases} \dfrac{I_c(v) - \mu_{c,\Omega}}{\sigma_{c,\Omega} + \epsilon} & \text{if } v \in \Omega \\ 0 & \text{if } v \notin \Omega \end{cases}
```

where $`\mu_{c,\Omega}`$ and $`\sigma_{c,\Omega}`$ are the mean and standard deviation of channel $`c`$ over voxels $`v \in \Omega`$. Restricting statistics to $`\Omega`$ is critical because $`>60\%`$ of the 3D MNI bounding box is zero-valued air.

### 1.3 Combinatorial Longitudinal Visit-Pair Construction & LOPO-CV
For any patient $`p`$ with $`T_p`$ chronological sessions $`\{1, \dots, T_p\}`$, we construct all ordered forward pairs ($`t_i, t_j`$) with $`1 \le i < j \le T_p`$:

```math
N_{\text{pairs}}(p) = \binom{T_p}{2} = \frac{T_p(T_p - 1)}{2}, \qquad \Delta t_{\text{norm}} = \frac{t_j - t_i}{4.0}
```

In `src/data/isbi_dataset.py`, `get_lopo_fold_splits` enforces strict **patient-level** isolation for each fold:
- **Cohort Discovered:** **19 patients**, **82 total MRI sessions**, **139 ordered longitudinal visit pairs** (34 labeled pairs across `training01`–`training05`; 105 unlabeled pairs across `test01`–`test14`).
- **Held-Out Validation Patient:** 1 labeled patient (Fold 0 = `training01`, 6 pairs) — **100% excluded from both Phase B SimCLR pretraining and supervised segmentation training**.
- **Supervised Training Pool:** Remaining 4 labeled patients (`training02`–`training05`, 28 pairs).
- **Phase B SimCLR Pool:** 4 active training patients + 14 unlabeled test patients = **18 patients (133 forward visit pairs)**.
- **Human Expert Inter-Rater Ceiling (`mask1` vs. `mask2` across 21 labeled scans):**

```math
\text{Dice}(M_{\text{rater1}}, M_{\text{rater2}}) = \frac{2 \lvert M_{\text{rater1}} \cap M_{\text{rater2}} \rvert}{\lvert M_{\text{rater1}} \rvert + \lvert M_{\text{rater2}} \rvert} = \mathbf{0.7342 \pm 0.0944}
```

---

## 2. Dual-Backbone Phase A Architecture (`02a` & `03a`)

**Goal:** Establish frozen-backbone baselines (**Phase A**) that predict $`\hat{M}_{t_2}`$ from ($`x_{t_1}, x_{t_2}, \Delta t`$) using a Siamese multi-scale 3D U-Net decoder. Both tracks implement `BaseLongitudinalBackbone` in `src/models/backbones/base.py`.

### 2.1 Track A: MedicalNet 3D ResNet-18 (`src/models/backbones/medicalnet_resnet.py`)
MONAI's Med3D MedicalNet `resnet18` accepts 1 input channel by default (`conv1` kernel $`W_{1\text{ch}} \in \mathbb{R}^{64 \times 1 \times 7 \times 7 \times 7}`$) and requires `shortcut_type="A", bias_downsample=True`. To preserve exact pre-activation scale into `bn1` and `layer1`, `inflate_conv3d_from_1ch` replicates and divides by $`C = 4`$:

```math
W_{4\text{ch}} = \frac{1}{4}\big[\,W_{1\text{ch}} \,\Vert\, W_{1\text{ch}} \,\Vert\, W_{1\text{ch}} \,\Vert\, W_{1\text{ch}}\,\big] \in \mathbb{R}^{64 \times 4 \times 7 \times 7 \times 7}
```

producing 5 feature scales (`64, 64, 128, 256, 512`) starting at $`1/2`$–$`1/4`$ input resolution due to the stride-2 `conv1` stem and maxpool.

### 2.2 Track B: MONAI BraTS SegResNet (`src/models/backbones/brats_segresnet.py`)
Loaded natively from MONAI Model Zoo's `brats_mri_segmentation` bundle:
- **Channel Alignment:** Reorders ISBI 2015 `[FLAIR, MPRAGE, T2, PD]` via `channel_permutation: [3, 1, 2, 0]` → `[PD, MPRAGE(T1), T2, FLAIR]` so T1, T2, and FLAIR map 1-to-1 to BraTS channels 1..3.
- **Full-Resolution 1× Stem & `GroupNorm`:** `convInit` processes $`64^3`$ patches without initial stride-2 downsampling, extracting 4 multi-scale maps (`16, 32, 64, 128`) with batch-size-invariant `GroupNorm`.

### 2.3 Siamese Multi-Scale Temporal Differencing & FiLM(Δt) (`src/models/segmentation_decoder.py`)
Both $`64^3`$ patches $`x_{t_1}, x_{t_2}`$ pass through the **same shared encoder** $`f_\theta`$, producing feature pyramids $`\{F^{(l)}_{t_1}, F^{(l)}_{t_2}\}`$. At every spatial scale $`l`$, `TemporalDifferenceFusionBlock3D` fuses:

```math
D^{(l)} = \Phi_l\!\left(\,\Big[\,F^{(l)}_{t_2}\;\Big\Vert\; F^{(l)}_{t_2} - F^{(l)}_{t_1}\;\Big\Vert\; \big\lvert F^{(l)}_{t_2} - F^{(l)}_{t_1} \big\rvert\,\Big]\,\right)
```

`TimeFiLM3D` maps $`\Delta t_{\text{norm}}`$ into channel-wise scale/shift ($`\gamma(\Delta t), \beta(\Delta t)`$) and modulates the deepest bottleneck tensor $`D^{(N)}`$ via $`\tilde{D}^{(N)} = (1 + \gamma(\Delta t)) \odot D^{(N)} + \beta(\Delta t)`$. At full $`64^3`$ resolution, `full_res_head` concatenates raw skip features $`[x_{t_2},\, x_{t_2} - x_{t_1}]`$.

### 2.4 Evolution-Weighted 3D Dice + Focal Loss & Sliding-Window Inference
- **`EvolutionWeightedDiceFocalLoss` (`src/losses/segmentation_loss.py`):** Combines Squared Soft 3D Dice loss with Binary Focal loss ($`\gamma = 2.0, \alpha = 0.75`$) applying a $`2\times`$ multiplier on dynamic voxels where $`M_{t_2}(v) \neq M_{t_1}(v)`$.
- **3D Sliding Window (`src/engine/evaluator.py`):** Stacks $`[X_{t_1} \Vert X_{t_2}] \in \mathbb{R}^{1 \times 8 \times 181 \times 217 \times 181}`$ and evaluates with `roi_size=(64,64,64)`, `overlap=0.5`, and `mode="gaussian"`.

---

## 3. Phase B: Hybrid Longitudinal SimCLR (`02b` & `03b`)

**Goal:** Adapt deeper encoder stages (`layer3`+`layer4` for ResNet-18; `down_layers.2`+`down_layers.3` for BraTS SegResNet) across 18 patients (133 pairs, no masks needed) before freezing $`f_\theta`$ and training a fresh decoder.

### 3.1 Patient-Masked NT-Xent Contrastive Loss (`src/losses/contrastive_loss.py`)
For a batch of $`B = 64`$ aligned $`64^3`$ patch pairs, projection head $`g_\phi`$ maps pooled embeddings onto the unit hypersphere. `PatientMaskedNTXentLoss` masks out off-diagonal negatives sharing the same `patient_label` to prevent false-negative repulsion across patches from the same patient:

```math
\mathcal{L}_{\text{NT-Xent}}(i) = -\log \frac{\exp\!\big(\operatorname{sim}(u_i, v_i)/\tau\big)}{\exp\!\big(\operatorname{sim}(u_i, v_i)/\tau\big) + \displaystyle\sum_{k \in \mathcal{N}(i)} \exp\!\big(\operatorname{sim}(u_i, w_k)/\tau\big)}, \qquad \tau = 0.15
```

where $`\mathcal{N}(i) = \{k \in \{1, \dots, 2B\} \mid \text{patient}(k) \neq \text{patient}(i)\}`$.

### 3.2 Auxiliary Δt Difference Head (`src/models/simclr.py`)
Pure contrastive alignment risks collapsing temporal differences ($`z_{t_2} - z_{t_1} \to \mathbf{0}`$). `LongitudinalSimCLR3D` attaches $`h_\psi([z_{t_2} - z_{t_1} \,\Vert\, \lvert z_{t_2} - z_{t_1} \rvert]) \to \widehat{\Delta t}`$ trained with $`\lambda_{\Delta t} = 0.5`$:

```math
\mathcal{L}_{\text{SSL}} = \mathcal{L}_{\text{NT-Xent}} + \lambda_{\Delta t}\,\mathcal{L}_{\text{SmoothL1}}(\widehat{\Delta t}, \Delta t_{\text{norm}})
```

### 3.3 Defeating Shortcuts & CPU Bottlenecks
- **Hard-Negative MNI Anchors + Strong 3D Aug:** Pairing canonical periventricular/white-matter anchor sampling (`±6` voxel jitter across different patients) with `3D Cutout + Gamma + Rot90 + Noise` eliminates the MNI coordinate memorization shortcut observed in early prototypes.
- **Vectorized GPU Batch Augmentation (`apply_simclr_3d_augmentation_batch`):** Moving 3D Gamma/Cutout/rot90/flips from CPU NumPy workers onto GPU tensors cut 40-epoch BraTS SimCLR on an NVIDIA L4 from `>40 min` (`1.84s/batch` CPU bottleneck) down to **`16.8 min`** (`25.2s/epoch`).

---

## 4. Historical v1 Diagnostic Lesson (ResNet-18 Prototype)

In the initial v1 ResNet-18 run, Phase B underperformed Phase A (`0.6942` vs. `0.7394` Dice) due to three bugs identified and resolved in v2:
1. `bias_downsample=False` prevented MONAI's pretrained MedicalNet `resnet18` weights from loading (`bias_downsample=True` fixed this).
2. Unfreezing `conv1` while leaving `layer1`–`layer3` frozen distorted intermediate skip features, while mild jitter allowed `Top-1` accuracy to hit `100%` by Epoch 5 via MNI coordinate memorization.
3. Missing decoder regularization caused early overfitting by Epoch 15 (`0.6942` → `0.6047` by Epoch 45), resolved by `Dropout3d`, higher `weight_decay`, and unfreezing `layer3+layer4`.

---

## 5. Final Fold 0 Experimental Results (`training01`, Zero Leakage)

Running both backbones cleanly with true pretrained weights (`pretrained_loaded=True`), anti-shortcut SimCLR (`Top-1` converging smoothly from `~20–61%` → `~98.0%` over 40 epochs), and regularized U-Net decoding on **NVIDIA L4** yields:

| Backbone & Training Phase | Overall $`t_2`$ Dice (↑) | New / Enlarging Dice (↑) | Stable Plaque Dice (↑) | ΔVol MAE (↓, mL) |
| :--- | :---: | :---: | :---: | :---: |
| *Human Inter-Rater Ceiling (`mask1` vs. `mask2`)* | *`0.7342`* | — | — | — |
| **MedicalNet ResNet-18 — Phase A (Frozen)** | `0.6310` | `0.3075` | `0.7235` | `7.143` |
| **MedicalNet ResNet-18 — Phase B (+ SimCLR)** | `0.6668` (`+0.0358`) | `0.3770` (`+0.0695`) | `0.7510` (`+0.0275`) | `6.137` |
| **BraTS SegResNet — Phase A (Frozen)** | `0.6532` | `0.3608` | `0.7841` | **`2.569`** |
| **BraTS SegResNet — Phase B (+ SimCLR)** | **`0.7032` (`+0.0499`)** | **`0.4236` (`+0.0628`)** | **`0.7868` (`+0.0027`)** | `4.977` |

### Key Conclusions
1. **Self-Supervised Domain Adaptation Works:** Across both encoders trained downstream on only **4 labeled patients**, Phase B SimCLR raised overall Dice by **`+0.036` to `+0.050`** and drove the largest gains on clinically critical **New / Enlarging lesions** (**`+0.063` to `+0.070` Dice**).
2. **Domain-Matched 1×-Resolution Backbones Excel at Punctate MS Lesions:** BraTS `SegResNet` outperformed MedicalNet ResNet-18 across every overlap metric (`0.7032` vs. `0.6668` Dice; `0.4236` vs. `0.3770` new/enlarging Dice) due to preserving 1× spatial resolution at `convInit`, native 4-sequence brain MRI priors, and `GroupNorm` stability.
3. **95.8% of Human Expert Agreement:** Reaching **`0.7032` Full-3D Dice** (with BraTS Phase B SimCLR, best checkpoint at Epoch 25) closes most of the gap to human neuroradiologist agreement (`0.7342`) without seeing baseline masks at input.
4. **Volume Calibration Trade-Off:** BraTS Phase B achieved sharper spatial overlap (`0.7032` vs. `0.6532` Dice) while slightly under-predicting total $`t_2`$ burden (`11.75 mL` vs. `16.65 mL` GT) at fixed `threshold=0.5`, raising `ΔVol MAE` relative to Phase A (`4.98` vs. `2.57 mL`). Validation-calibrated probability thresholding on the 4 training folds is a natural next refinement alongside full 5-fold LOPO evaluation.
