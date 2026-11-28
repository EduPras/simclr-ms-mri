# Longitudinal MS Brain MRI Analysis: Concepts, Mathematical Theory & Experimental Results

This document explains the end-to-end concepts, mathematical formulations, architectural design, and actual experimental results across the three milestone notebooks in `notebooks/`:

1. **`01_data_exploration.ipynb`** — MRI sequence physics, foreground Z-score normalization, combinatorial visit pairing, zero-leakage Leave-One-Patient-Out cross-validation (LOPO-CV), and human inter-rater baseline.
2. **`02_phase_a_frozen_baseline.ipynb`** — 4-channel weight inflation, Siamese multi-scale temporal feature differencing, Time-Interval FiLM($\Delta t$) conditioning, evolution-weighted Dice+Focal loss, synchronous 3D sliding-window inference, and Phase A baseline results.
3. **`03_phase_b_simclr_and_eval.ipynb`** — Patient-Masked NT-Xent contrastive learning, the Invariance vs. Sensitivity paradox, Auxiliary $\Delta t$ difference prediction, Phase B results, and a diagnostic engineering analysis of Fold 0.

---

## Workflow Overview

Given two co-registered 4-modality 3D brain MRI volumes $(x_{t_1}, x_{t_2})$ from the same patient separated by normalized visit gap $\Delta t = (t_2 - t_1)/4.0$, the pipeline predicts the evolved **$t_2$ 3D white-matter lesion mask ($\hat{M}_{t_2}$)** without receiving $M_{t_1}$ as an input channel (preventing the decoder from lazily copying the baseline mask). Comparing $\hat{M}_{t_2}$ against $M_{t_1}$ post-hoc yields a 3-state **Longitudinal Lesion Evolution Map**:

- **Stable Plaque:** $M_{t_1} \cap \hat{M}_{t_2}$
- **New / Enlarging Plaque (Progression):** $\hat{M}_{t_2} \setminus M_{t_1}$
- **Shrinking / Resolving Plaque:** $M_{t_1} \setminus \hat{M}_{t_2}$

---

## 1. Notebook 01: `notebooks/01_data_exploration.ipynb`

**Goal:** Understand the physics and structure of the ISBI 2015 Longitudinal MS Lesion Dataset, enforce a strict zero-leakage patient split, and measure the **human expert performance ceiling**.

### 1.1 Multi-Sequence 3D MRI Contrast Physics
Every patient session $t$ provides 4 co-registered 3D volumes of shape $181 \times 217 \times 181$ at $1\text{ mm}^3$ isotropic resolution in MNI standard anatomical space:

| Sequence | Physical / Clinical Contrast | Role in MS Lesion Detection |
| :--- | :--- | :--- |
| **FLAIR** | Fluid-Attenuated Inversion Recovery (suppresses free CSF signal) | Primary sequence where periventricular and deep white-matter MS plaques appear bright (hyperintense). |
| **MPRAGE (T1-w)** | $T_1$-weighted high-resolution structural anatomy | Captures cortical/ventricular boundaries; chronic severe demyelination ("T1 black holes") appears hypointense. |
| **T2-w** | $T_2$-weighted water/edema sensitivity | High sensitivity to inflammation and edema, particularly in the posterior fossa/brainstem. |
| **PD-w** | Proton Density-weighted | Complementary tissue water contrast improving lesion-to-CSF separation. |

### 1.2 Foreground Z-Score Normalization (Math)
Unlike CT (where voxel values are calibrated in Hounsfield Units), MRI signal intensities have arbitrary scanner-dependent scales that drift across visits $t_1 \to t_2$. Feeding raw intensities directly into a difference operator ($x_{t_2} - x_{t_1}$) would highlight global scanner gain/offset shifts instead of focal lesion evolution.

In `src/data/transforms.py`, we first compute the non-zero brain parenchyma mask $\Omega = \{v \mid \exists c \in \{1,2,3,4\},\, |I_c(v)| > \epsilon\}$ and apply per-visit, per-modality Z-score normalization **strictly inside $\Omega$**:

$$\tilde{I}_c(v) = \begin{cases} \dfrac{I_c(v) - \mu_{c,\Omega}}{\sigma_{c,\Omega} + \epsilon} & \text{if } v \in \Omega \\ 0 & \text{if } v \notin \Omega \end{cases}$$

where $\mu_{c,\Omega}$ and $\sigma_{c,\Omega}$ are the mean and standard deviation of channel $c$ over voxels $v \in \Omega$. Restricting statistics to $\Omega$ is critical because $>60\%$ of the 3D MNI bounding box is zero-valued air, which would otherwise heavily skew $\mu$ and $\sigma$.

### 1.3 Combinatorial Longitudinal Visit-Pair Construction
For any patient $p$ with $T_p$ chronological sessions $\{1, \dots, T_p\}$, we construct all ordered forward pairs $(t_i, t_j)$ with $1 \le i < j \le T_p$:

$$N_{\text{pairs}}(p) = \binom{T_p}{2} = \frac{T_p(T_p - 1)}{2}, \qquad \Delta t_{\text{norm}} = \frac{t_j - t_i}{4.0}$$

Using all forward pairs rather than only consecutive pairs ($j = i + 1$) roughly triples sample diversity and exposes the temporal conditioning layers to diverse time intervals ($\Delta t_{\text{steps}} \in \{1, 2, 3, 4, 5\}$).

### 1.4 Strict Zero-Leakage 5-Fold LOPO-CV
Splitting longitudinal MRI datasets by *slice*, *3D patch*, or *visit pair* leaks patient-specific cortical folding, ventricular geometry, and chronic background lesion patterns into validation. In `src/data/isbi_dataset.py`, `get_lopo_fold_splits` enforces strict patient-level isolation per fold:

- **Held-Out Validation Patient:** 1 labeled patient (e.g., Fold 0 = `training01`, 6 pairs) — **100% excluded from both Phase B SimCLR pretraining and supervised segmentation training**.
- **Supervised Training Pool:** The remaining 4 labeled patients (`training02`–`training05`, 28 pairs).
- **Phase B Unlabeled + Labeled SimCLR Pool:** The 4 active training patients + all 14 unlabeled test patients (`test01`–`test14`) = **18 patients (133 forward visit pairs)**.

### 1.5 Actual Notebook 01 Execution Outputs
- **Cohort Discovered:** **19 patients**, **82 total MRI sessions**, **139 ordered longitudinal visit pairs** (34 labeled pairs across `training01`–`training05`; 105 unlabeled pairs across `test01`–`test14`).
- **Zero-Leakage Verification:** All 5 LOPO folds passed `split.verify_zero_leakage()` with 18 patients in SimCLR, 4 patients in Seg Train, and 1 held-out patient in Seg Val.
- **Human Expert Inter-Rater Ceiling (`mask1` vs. `mask2` across 21 labeled scans):**
  $$\text{Dice}(M_{\text{rater1}}, M_{\text{rater2}}) = \frac{2 |M_{\text{rater1}} \cap M_{\text{rater2}}|}{|M_{\text{rater1}}| + |M_{\text{rater2}}|} = \mathbf{0.7342 \pm 0.0944}$$
- **Lesion Load Heterogeneity:** `training02` carries ~27–32 mL total lesion load, `training01` carries ~15–18 mL, while `training03`–`training05` carry ~2–6 mL, with ~2–5 mL inter-rater uncertainty bands between expert annotators.

---

## 2. Notebook 02: `notebooks/02_phase_a_frozen_baseline.ipynb`

**Goal:** Establish a frozen-backbone baseline (**Phase A**) that predicts $\hat{M}_{t_2}$ from $(x_{t_1}, x_{t_2}, \Delta t)$ using a Siamese 3D U-Net decoder.

### 2.1 4-Channel 3D Conv Weight Inflation (`src/models/backbone.py`)
MONAI's MedicalNet 3D ResNet-18 accepts 1 input channel by default (`conv1` kernel $W_{1\text{ch}} \in \mathbb{R}^{64 \times 1 \times 7 \times 7 \times 7}$). Simply replacing `conv1` with randomly initialized 4-channel weights would corrupt the activation distribution entering the frozen pretrained layers. Instead, `inflate_conv3d_from_1ch` replicates and normalizes the weights across $C = 4$ channels:

$$W_{4\text{ch}} = \frac{1}{4}\big[\,W_{1\text{ch}} \,\|\, W_{1\text{ch}} \,\|\, W_{1\text{ch}} \,\|\, W_{1\text{ch}}\,\big] \in \mathbb{R}^{64 \times 4 \times 7 \times 7 \times 7}$$

Mathematically, if a 1-channel volume $x$ is repeated 4 times as $[x, x, x, x]$:

$$W_{4\text{ch}} * [x, x, x, x] = \sum_{c=1}^{4} \left(\frac{1}{4} W_{1\text{ch}} * x\right) = W_{1\text{ch}} * x$$

preserving the exact pre-activation mean and variance entering `bn1` and `layer1`.

### 2.2 Siamese Multi-Scale Temporal Feature Differencing (`src/models/segmentation_decoder.py`)
Both $64^3$ patches $x_{t_1}, x_{t_2} \in \mathbb{R}^{B \times 4 \times 64 \times 64 \times 64}$ pass through the **same shared encoder** $f_\theta$ (Siamese weight sharing), producing 5 hierarchical feature maps $\{F^{(l)}_{t_1}, F^{(l)}_{t_2}\}_{l=0}^4$ (`f0`..`f4` with channels `64, 64, 128, 256, 512`). At every spatial scale $l$, `TemporalDifferenceFusionBlock3D` fuses:

$$D^{(l)} = \Phi_l\!\left(\,\Big[\,F^{(l)}_{t_2}\;\Big\|\; F^{(l)}_{t_2} - F^{(l)}_{t_1}\;\Big\|\; \big|F^{(l)}_{t_2} - F^{(l)}_{t_1}\big|\,\Big]\,\right)$$

- $F^{(l)}_{t_2}$ encodes current visit anatomy and lesion appearance.
- $F^{(l)}_{t_2} - F^{(l)}_{t_1}$ encodes **signed temporal change** (distinguishing new/enlarging hyperintensity from shrinking/resolving lesions).
- $|F^{(l)}_{t_2} - F^{(l)}_{t_1}|$ acts as an unsigned **change-magnitude attention signal** highlighting where structural changes occurred.

At full $64^3$ resolution, `full_res_head` also concatenates raw input skip features $[x_{t_2},\, x_{t_2} - x_{t_1}]$ (`8` channels) to preserve sub-millimeter lesion boundaries.

### 2.3 Time-Interval FiLM($\Delta t$) Bottleneck Conditioning
Because lesion evolution over $\Delta t = 3$ visits differs from $\Delta t = 1$, `TimeFiLM3D` maps the scalar $\Delta t_{\text{norm}}$ through a two-layer MLP (`Linear(1, 64) -> SiLU -> Linear(64, 2C)`) into channel-wise scale and shift vectors $(\gamma(\Delta t), \beta(\Delta t)) \in \mathbb{R}^{B \times 256}$ and modulates the deepest bottleneck tensor $D^{(4)}$ via **Feature-wise Linear Modulation (FiLM)**:

$$\tilde{D}^{(4)} = \big(1 + \gamma(\Delta t)\big) \odot D^{(4)} + \beta(\Delta t)$$

Using $1 + \gamma(\Delta t)$ centers the scaling factor near identity at initialization for stable optimization.

### 2.4 Evolution-Weighted 3D Dice + Focal Loss (`src/losses/segmentation_loss.py`)
MS lesions occupy $<1\%$ of total brain volume, and voxels that actively change between $t_1$ and $t_2$ are far sparser still. `EvolutionWeightedDiceFocalLoss` combines two complementary objectives:

1. **Squared Soft 3D Dice Loss** (optimizes global volumetric overlap directly under severe foreground-background imbalance):
   $$\mathcal{L}_{\text{Dice}} = 1 - \frac{2 \sum_v p_v y_v + \epsilon}{\sum_v p_v^2 + \sum_v y_v^2 + \epsilon}$$
2. **Evolution-Weighted Binary Focal Loss** (down-weights easy background voxels via $(1 - p_t)^\gamma$ with $\gamma = 2.0, \alpha = 0.75$, and applies a $2\times$ weight multiplier $w(v)$ on dynamic voxels where $M_{t_2}(v) \neq M_{t_1}(v)$):
   $$\mathcal{L}_{\text{EvolFocal}} = \frac{1}{|V|}\sum_{v \in V} w(v)\,\alpha_t(v)\,\big(1 - p_t(v)\big)^\gamma \operatorname{BCE}\!\big(p(v), y(v)\big), \qquad w(v) = 1 + (\lambda_{\text{chg}} - 1)\,\mathbb{1}\!\big[|M_{t_2}(v) - M_{t_1}(v)| > 0.5\big]$$
   with $\lambda_{\text{chg}} = 2.0$, and total loss $\mathcal{L}_{\text{seg}} = \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{EvolFocal}}$.

### 2.5 Synchronous 3D Sliding-Window Inference (`src/engine/evaluator.py`)
At validation time, we stack full brain volumes $[X_{t_1} \| X_{t_2}] \in \mathbb{R}^{1 \times 8 \times 181 \times 217 \times 181}$ along the channel axis and run MONAI's `sliding_window_inference` with `roi_size=(64, 64, 64)`, `overlap=0.5`, and `mode="gaussian"` (weighting overlapping patch predictions by a 3D Gaussian kernel so noisy patch edges are suppressed while window centers dominate).

### 2.6 Actual Notebook 02 Execution Outputs (Fold 0, Held-Out `training01`)
- **Runtime Hardware:** NVIDIA L4 GPU (`BF16` mixed precision); 21 labeled visits preloaded into RAM.
- **Parameter Counts:** Backbone `0 / 33,052,032` trainable (100% frozen); Decoder `7,834,977` trainable.
- **Validation Progression (Epoch 05 $\to$ 50):**
  - Epoch 05: `Train Loss = 0.7757` | `Val Full-3D t2 Dice = 0.4695` | `New/Enlarging Dice = 0.1602` | `ΔVol MAE = 21.219 mL`
  - Epoch 20: `Train Loss = 0.2423` | `Val Full-3D t2 Dice = 0.7302` | `New/Enlarging Dice = 0.4115` | `ΔVol MAE = 4.079 mL`
  - **Epoch 40 (Best Checkpoint):** `Train Loss = 0.1969` | **`Val Full-3D t2 Dice = 0.7394`** | **`New/Enlarging Dice = 0.4075`** | `Stable Dice = 0.8343` | `ΔVol MAE = 4.420 mL`
  - *(Note: An earlier Notebook 02 run recorded in `phase_b` benchmark output reached `t2_dice = 0.7457`, `new_enlarging_dice = 0.4420`, `stable_dice = 0.8440`, `delta_vol_mae_ml = 2.9212 mL`.)*

---

## 3. Notebook 03: `notebooks/03_phase_b_simclr_and_eval.ipynb`

**Goal:** Adapt the 3D backbone using **Hybrid Longitudinal SimCLR + Auxiliary $\Delta t$ Head** across 18 patients (133 visit pairs, leveraging all 14 unlabeled test subjects) before freezing it and training an identical segmentation decoder from scratch for an apples-to-apples Phase A vs. Phase B benchmark.

### 3.1 Patient-Masked NT-Xent Contrastive Loss (`src/losses/contrastive_loss.py`)
For a batch of $B = 64$ anatomically aligned foreground $64^3$ patch pairs $(p^{(i)}_{t_1}, p^{(i)}_{t_2})$ with mild $\pm 2$-voxel spatial jitter and independent inter-visit intensity/noise augmentations, the backbone produces 512-D embeddings $z^{(i)}_{t_1}, z^{(i)}_{t_2}$. A nonlinear MLP projection head $g_\phi$ (`Linear(512, 256) -> BN1d -> ReLU -> Linear(256, 128)`) maps them onto the unit hypersphere:

$$u_i = \frac{g_\phi(z^{(i)}_{t_1})}{\|g_\phi(z^{(i)}_{t_1})\|_2}, \qquad v_i = \frac{g_\phi(z^{(i)}_{t_2})}{\|g_\phi(z^{(i)}_{t_2})\|_2} \in \mathbb{S}^{127}$$

In standard SimCLR, all $2B - 2$ other patches in the batch act as negatives. Because $B = 64$ pairs are sampled from only 18 patients, multiple patches in a batch belong to the **same patient**. Treating same-patient patches as negatives causes **false-negative repulsion**. `PatientMaskedNTXentLoss` masks out off-diagonal entries sharing the same `patient_label`:

$$\mathcal{L}_{\text{NT-Xent}}(i) = -\log \frac{\exp\!\big(\operatorname{sim}(u_i, v_i)/\tau\big)}{\exp\!\big(\operatorname{sim}(u_i, v_i)/\tau\big) + \displaystyle\sum_{k \in \mathcal{N}(i)} \exp\!\big(\operatorname{sim}(u_i, w_k)/\tau\big)}$$

where $\operatorname{sim}(a, b) = a^\top b$, temperature $\tau = 0.1$, and $\mathcal{N}(i) = \{k \in \{1, \dots, 2B\} \mid \text{patient}(k) \neq \text{patient}(i)\}$.

### 3.2 Avoiding Lesion Collapse: The Auxiliary $\Delta t$ Difference Head (`src/models/simclr.py`)
Pure longitudinal contrastive learning faces a fundamental **Invariance vs. Sensitivity Paradox**: pulling $u_i$ and $v_i$ together encourages the encoder to ignore changes between $t_1$ and $t_2$—which risks erasing the lesion growth signal $F_{t_2} - F_{t_1}$ needed downstream!

To counteract collapse ($z_{t_2} - z_{t_1} \to \mathbf{0}$), `LongitudinalSimCLR3D` attaches an auxiliary temporal head $h_\psi$ that predicts $\widehat{\Delta t}$ from $[z_{t_2} - z_{t_1} \,\|\, |z_{t_2} - z_{t_1}|] \in \mathbb{R}^{1024}$:

$$\mathcal{L}_{\text{SSL}} = \mathcal{L}_{\text{NT-Xent}} + \lambda_{\Delta t}\,\mathcal{L}_{\text{SmoothL1}}\!\left(h_\psi\big([z_{t_2} - z_{t_1} \,\|\, |z_{t_2} - z_{t_1}|]\big),\; \Delta t_{\text{norm}}\right), \qquad \lambda_{\Delta t} = 0.25$$

Only `conv1`, `bn1`, and `layer4` (`24,864,640 / 33,052,032` parameters) are unfrozen during Phase B, keeping `layer1`–`layer3` fixed.

### 3.3 Actual Notebook 03 Execution Outputs (Fold 0, Held-Out `training01`)
- **SimCLR Pretraining Pool:** 18 patients, 133 longitudinal visit pairs; all 82 3D volumes cached in RAM (~9.2 GB).
- **SimCLR Training Dynamics (40 epochs):**
  - `NT-Xent Loss` dropped rapidly from ~`0.69` (Epoch 1) to ~`0.03` by Epoch 10–40.
  - `Auxiliary Δt Loss` decreased from ~`0.22` to ~`0.13`.
  - `Longitudinal Patch Retrieval Top-1 Accuracy` jumped from **96.1%** (Epoch 1) to **99.9–100.0%** (Epoch 5–40).
- **Phase B Downstream Segmentation Progression (Epoch 05 $\to$ 50):**
  - Epoch 05: `Train Loss = 0.7693` | `Val Full-3D t2 Dice = 0.5473` | `New/Enlarging Dice = 0.2126` | `ΔVol MAE = 3.324 mL`
  - **Epoch 15 (Best Checkpoint):** `Train Loss = 0.2634` | **`Val Full-3D t2 Dice = 0.6942`** | **`New/Enlarging Dice = 0.3734`** | `Stable Dice = 0.8170` | `ΔVol MAE = 3.137 mL`
  - Epoch 45: `Train Loss = 0.1512` | `Val Full-3D t2 Dice = 0.6047` | `New/Enlarging Dice = 0.3077` | `ΔVol MAE = 7.849 mL`

---

## 4. Diagnostic Analysis: Phase A vs. Phase B Results

Comparing the saved Fold 0 JSON metrics on held-out validation patient `training01`:

| Metric (Held-Out `training01`) | Phase A (Latest Fold 0 JSON) | Phase A (NB03 Inline Comparison) | Phase B (Longitudinal SimCLR) | Observation |
| :--- | :---: | :---: | :---: | :--- |
| **Overall $t_2$ Lesion Dice** ($\uparrow$) | `0.7394` | **`0.7457`** | `0.6942` | Phase A matched the `0.7342` human expert ceiling; Phase B was lower by `0.045`–`0.052`. |
| **New / Enlarging Lesion Dice** ($\uparrow$) | `0.4075` | **`0.4420`** | `0.3734` | Detecting subtle new lesion rims remains the hardest sub-task. |
| **Stable Plaque Dice** ($\uparrow$) | `0.8343` | **`0.8440`** | `0.8170` | Both recover chronic stable plaques reliably. |
| **Predicted $t_2$ Vol vs. GT (`16.65 mL`)** | `12.23 mL` | — | **`14.67 mL`** | Phase B cut under-segmentation bias in half (`-4.42 mL` $\to$ `-1.99 mL`). |
| **$\Delta$ Volume MAE** ($\downarrow$) | `4.420 mL` | **`2.921 mL`** | `3.137 mL` | Phase B reduced volume-change error by **29%** relative to latest Phase A (`4.420` $\to$ `3.137 mL`). |

### Why Did Phase B Underperform Phase A on Dice? (3 Root Causes Found in Logs & Plots)

1. **Bug in Colab Logs — MedicalNet Pretrained Weights Fell Back to Random Init**
   Both Notebook 02 and Notebook 03 logged:
   ```text
   WARNING:src.models.backbone:Could not download MedicalNet pretrained weights
   (Please set shortcut_type to A and bias_downsample to True when using pretrained MedicalNet resnet18);
   falling back to random init.
   ```
   MONAI's pretrained MedicalNet `resnet18` requires `bias_downsample=True`, whereas `src/models/backbone.py` passed `bias_downsample=False`. Consequently:
   - **In Phase A**, the frozen backbone acted as a **fixed random 3D multi-scale projector** while the 7.83M-parameter decoder + full-res raw skip (`[x_t2, x_t2 - x_t1]`) learned the segmentation task cleanly.
   - **In Phase B**, `layer1`–`layer3` remained **frozen random matrices**, while SimCLR updated `conv1` (input stem) and `layer4` (final stage). Adapting `conv1` *in front of* three frozen random layers distorted intermediate skip features `f0`–`f3` that the U-Net decoder depended on.

2. **SimCLR "MNI Coordinate Shortcut" (Visible in Notebook 03 Curves)**
   In Notebook 03 Cell 4, `Top-1 Retrieval Accuracy` hit **96.1% at Epoch 1** and **99.9–100.0% by Epoch 5**, with `NT-Xent Loss` saturating at `0.03`. Because every volume is co-registered in MNI space and patches only used $\pm 2$-voxel jitter and mild $\pm 8\%$ intensity jitter, $(p_{t_1}, p_{t_2})$ at coordinate $(x,y,z)$ share nearly identical gross brain anatomy compared to patches from other MNI coordinates. The encoder solved the contrastive objective in ~3 epochs via global anatomical location rather than learning fine white-matter lesion textures.

3. **Accelerated Downstream Overfitting in Phase B (Epoch 15 vs. Epoch 45)**
   Phase B peaked early at **Epoch 15** (`Val Dice = 0.6942`, `Train Loss = 0.2634`) and degraded by **-9.0% Dice** by **Epoch 45** (`Val Dice = 0.6047`, `Train Loss = 0.1512`). By contrast, Phase A's training loss remained higher (`0.1862`–`0.1969`) and generalized smoothly through Epoch 40 (`0.7394`). Unfreezing `conv1` + `layer4` without regularization made the 4-patient supervised decoder overfit `training02`–`training05` much faster.

---

## 5. Recommended Next Upgrades (v2 Roadmap)

1. **Load True MedicalNet Weights:** Set `bias_downsample=True` in `src/models/backbone.py` (and fail loudly if pretrained download fails when `pretrained=True`).
2. **Eliminate the SimCLR Coordinate Shortcut:** Add stronger 3D augmentations (random 3D Cutout/coarse dropout, gamma contrast jitter, small 3D affine rotations) and **hard-negative coordinate mining** (ensuring negatives in each batch include patches from the *same* MNI region across *different* patients).
3. **Prevent Decoder Overfitting:** Unfreeze `layer3 + layer4` (keeping pretrained `conv1` frozen or at $0.1\times$ LR), add `Dropout3d(0.15)` in the decoder, and select checkpoints strictly via early stopping on validation `t2_dice`.
