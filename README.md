# EfficientPIE — Pedestrian Intent Prediction for Autonomous Vehicles

**CS766 Computer Vision Final Project** · University of Wisconsin–Madison  
Aditya Kumar · Amogh Sudhir Dixit · Jahnavi Sunchu

[Project Website](https://amoghdixit.github.io/EfficientPIE/) · [EfficientPIE Paper (IJCAI 2025)](https://www.ijcai.org/proceedings/2025/0200.pdf) · [GitHub Code](https://github.com/bejuzb0/EfficientPIE)

---

## Motivation

A pedestrian stepping off a curb at 30 mph is already inside a vehicle's stopping distance — the reaction window is **≈ 0.89 seconds**. A reactive system that waits until the pedestrian *enters* the road has already missed its chance.

Autonomous vehicles need to **predict** crossing intent before it happens, from a single camera frame, in real time, at the edge of the sensor pipeline.

**Task:** Given a single 300×300 RGB crop centered on a pedestrian, predict *will cross* / *won't cross* — with no video, no LIDAR, and no temporal context.

We reproduced **EfficientPIE** (Qu et al., IJCAI 2025), one of the fastest intent classifiers at **0.21 ms/frame** (7.4× faster than the previous fastest single-frame intent model), on the JAAD benchmark (40,046 samples, 346 clips), then asked three questions about it:

- Does it fail fairly across **demographic groups**?
- Does it behave differently at different pedestrian **scales**?
- Is it actually looking at the **pedestrian**, or just reading the scene?

---

## Architecture

EfficientPIE is a purely convolutional, single-frame classifier with no recurrent components (Qu et al., IJCAI 2025):

```
Input 300×300 RGB
  → CommonConv       (3→32, stride 2)
  → FusedMBConv      (32→32, stride 1)
  → FusedMBConv      (32→64, stride 2)
  → MBConv + SE      (64→128, stride 2, se_ratio=0.25)
  → MBConv + SE      (128→256, stride 2, se_ratio=0.25)
  → CommonConv       (256→1280, kernel 1)
  → GlobalAvgPool → Dropout(0.2) → Linear(1280→2)
```

**Design choices:**
- **Depthwise separable convolutions** throughout, reducing compute to ~1/9 of standard convolutions.
- **Squeeze-and-Excitation** channel attention in MBConv blocks for improved representational capacity.
- No recurrent components — single-frame only, no temporal context required.

The original paper also trains with two techniques on top of standard cross-entropy: **Intention Domain Incremental Learning (IDIL)**, which trains progressively across temporal subsets with an adaptive loss to prevent catastrophic forgetting, and **Progressive Perturbation**, which adds linearly increasing noise to output logits during backpropagation to exploit label uncertainty. Together these account for a ~5–6% accuracy improvement over the base model.

**Our training setup:**

| Setting | Value |
|---------|-------|
| Dataset | JAAD (40,046 samples, 0.5 overlap ratio) |
| Optimizer | RMSProp, lr=1e-5, weight decay=1e-4 |
| Schedule | Cosine annealing with warm restarts |
| Batch / Epochs | 32 / 40 (paper: 50) |
| Augmentation | Random H-flip, color jitter (brightness/contrast/saturation/hue) |
| Normalization | mean = std = 0.5 per channel |
| Hardware | Google Colab Pro GPU |

---

## Results

| Model | Accuracy | Precision | Recall | F1 | AUC |
|-------|----------|-----------|--------|----|-----|
| EfficientPIE (reported, JAAD) | 0.890 | 0.630 | — | 0.620 | 0.860 |
| **Ours (JAAD reproduction)** | **0.874** | **0.592** | **0.620** | **0.605** | **0.856** |
| Gap | −1.6% | −3.8% | — | −1.5% | −0.4% |

---

## Analysis

Rather than simply verifying reported accuracy, we ran a structured robustness study: first reproducing the baseline, then probing *how* and *where* it fails.

### Step 01 — Baseline Reproduction: Accuracy Can Mislead

We reproduced EfficientPIE on the JAAD test split (1,876 samples: 1,584 non-crossing, 292 crossing). The headline accuracy of 88.3% looks strong, but what's hiding behind it tells a different story.

A model that ignores every crossing pedestrian still achieves ~84% accuracy on this split due to the 5.4:1 class imbalance. Our model scores 88.3%, but achieves only **64% recall on the crossing class** — it misses 1 in 3 pedestrians about to cross.

```
Confusion Matrix (n=1876, acc=0.883)
                  Predicted
                  Not Crossing   Crossing
Actual  Not Cross    1470          114
        Crossing      105          187
```

> **In a safety-critical system, 64% recall on the dangerous class is the number that matters, not 88.3% overall accuracy.**

---

### Step 02 — Demographic Bias Analysis: Failure Is Environmental

We stratified errors across pedestrian attributes: age group (adult / young / senior / child), gender, and group size. None of the inter-group performance gaps were statistically significant.

| Attribute | Groups tested | Significant gaps? |
|-----------|---------------|-------------------|
| Age | Adult, Young, Senior, Child | None found |
| Gender | Male, Female | None found |
| Group size | Alone, Pair, Group | None found |

> **The failure mode is environmental, not demographic.** The model doesn't fail based on *who* the pedestrian is — it fails based on *where* they are relative to the camera and what surrounds them. Ruling out demographic bias pointed us directly at scale and context as the culprits.

![Accuracy and F1 by age group and gender](results/bias/bias_attributes.png)
![Accuracy and F1 by group size](results/bias/bias_group.png)

---

### Step 03 — Scale Paradox: Closest Pedestrians Fail Most

We used bounding-box area as a proxy for pedestrian distance and split the test set into five equal quintiles (Q1 = farthest, Q5 = closest):

| Quintile | Bbox area (px²) | n | Accuracy | F1 | Mean Confidence |
|----------|-----------------|---|----------|----|-----------------|
| Q1 (farthest) | 243 – 1,536 | 376 | 0.894 | 0.286 | 0.931 |
| Q2 | 1,537 – 2,475 | 375 | 0.912 | 0.476 | 0.940 |
| Q3 | 2,480 – 4,982 | 375 | 0.901 | 0.584 | 0.938 |
| Q4 | 4,988 – 8,100 | 375 | 0.944 | 0.696 | 0.943 |
| **Q5 (closest)** | 8,109 – 103,104 | 375 | **0.765** | **0.722** | 0.895 |

> **Accuracy collapses exactly when the pedestrian is closest — the most safety-critical case — and the model makes those errors with high confidence.** When the pedestrian fills the frame, surrounding scene context is cropped out and the model has no signal to fall back on.

![Scale accuracy curve by quintile](results/scale_analysis/analysis_repo_protocol/plots/06_scale_accuracy_curve.png)
![Scale stratified failure grid](results/scale_analysis/scale_failure_viz/01_scale_stratified_failure_grid.png)

---

### Step 04 — Spatial Ablation: The Pedestrian Body Is Irrelevant

We systematically masked different regions of every test image under **11 conditions** to measure how much each spatial region contributes to the prediction:

| Masking Condition | F1 |
|-------------------|----|
| **None (baseline)** | **0.631** |
| Top half masked | 0.549 |
| Bottom half masked | 0.501 |
| Left half masked | 0.533 |
| Right half masked | 0.560 |
| Random 10% occluded | 0.584 |
| Random 25% occluded | 0.566 |
| Random 50% occluded | 0.532 |
| Random 75% occluded | 0.491 |
| Context only (pedestrian removed) | 0.457 |
| **Pedestrian only (background removed)** | **0.064 ← near chance** |

> **EfficientPIE classifies crossing by reading the scene, not the person.** Removing the pedestrian body entirely collapses F1 to near chance (0.064). Keeping only the background context preserves ~70% of baseline performance (0.457 vs 0.631).

![Occlusion condition grid](results/verify/occlusion_grid.png)
![Occlusion ablation F1 plot](results/occlusion_plot.png)

---

## Grad-CAM++: Where Is the Model Looking?

We applied Grad-CAM++ to the final convolutional layer to visualize which pixels drive the model's prediction.

- **Road crossing scene:** A crossing pedestrian is ignored. Attention scatters to background houses and nearby road surface, not the person in motion.
- **Child mid-cross:** The model locks onto an SUV and taxi sign in the background. The child actively crossing is completely invisible to the model.

> **The pedestrian body is cold in every image.** The model locks onto static background cues — parked cars, building edges, road signs, road texture — regardless of whether the prediction is correct. This confirms what the occlusion ablation showed statistically.

![Grad-CAM false negative example](results/gradcam/sample_0193_gt-crossing_pred-not_crossing_WRONG.png)

---

## Root Cause: Two Findings, One Cause

The scale paradox and the spatial ablation tell the same story:

| Finding | What it shows |
|---------|---------------|
| **Scale paradox** | When the pedestrian fills the frame, surrounding scene context is cropped out of the 300×300 input. The model has no background signal to work with and collapses. Accuracy drops 18 points in Q5 despite the model reporting peak confidence. |
| **Spatial ablation + Grad-CAM** | Removing the pedestrian body drops F1 to near chance (0.064). Keeping only the background preserves 70% of baseline F1. Grad-CAM++ confirms this visually: the pedestrian is always cold, the background always hot. |

**Root cause:** EfficientPIE has learned to classify crossing intent by reading static background cues, not pedestrian body language or intent signals. The scene shortcuts work in most cases but break down when context is missing (large/close crops) or when the correct answer requires understanding the pedestrian.

**Hypothesis:** If we force the model to align its internal representations with a scene-aware teacher that has access to the full uncropped frame, it may learn more principled scene semantics, reducing reliance on brittle, crop-dependent shortcuts. This motivates VLM Knowledge Distillation.

---

## VLM Knowledge Distillation

We used **CLIP ViT-B/32** as an offline teacher. CLIP processes the full, uncropped JAAD frames, giving it access to complete scene context the student never sees. The teacher's embeddings are extracted once offline; at inference time, only the student runs.

**Architecture:**
- **Student:** EfficientPIE with frozen backbone + 1280→1024→768 MLP projector attached to its bottleneck feature vector (`model.flatten [B, 1280]`)
- **Teacher:** CLIP ViT-B/32 (offline, full uncropped scene, zero inference-time cost)

**Loss:**
```
L = L_task  +  α × L_distill

L_task    — CrossEntropyLoss (crossing / not-crossing)
L_distill — MSELoss (student projector vs CLIP embedding)
α = 0.5   — equal task / distillation weight
```

**Distillation pipeline:**
```
CLIP ViT-B/32 (full uncropped frame, offline) → 768-d embedding
                                                      ↕ MSE
EfficientPIE (cropped 300×300 input) → MLP projector (1280→1024→768)
```

**Result:** Accuracy, F1, and Recall were **unchanged** after distillation. Grad-CAM++ shows a small but visible shift in activation — slightly more architectural and less scattered, with weak activation around the pedestrian's lower body — a sign the distillation signal nudged the model in the right direction. However, the effect is too weak to meaningfully shift what drives the prediction.

Same sample (crossing pedestrian, false negative) — before and after distillation:

| Before (Baseline) | After (Distilled) |
|:-----------------:|:-----------------:|
| ![Baseline Grad-CAM false negative](results/gradcam_fn/sample_0200_gt-crossing_pred-not_crossing_WRONG.png) | ![Distilled Grad-CAM false negative](results/gradcam_fn_distill/sample_0200_gt-crossing_pred-not_crossing_WRONG.png) |

Attention shifts slightly — picking up more on the pedestrian's lower body and feet — but the pedestrian remains largely cold. The background still drives the prediction.

**Why it wasn't enough:** CLIP's general image–text pretraining can be satisfied by background scene templates alone, so the student never has to learn pedestrian-level attention to minimize the distillation loss. A pedestrian-grounded teacher is needed.

---

## Future Work

### 1. Pedestrian-Grounded VLM Distillation
Replace CLIP with a domain-aware VLM (e.g., LLaVA) prompted with pedestrian-specific questions: *"Is this person at a crosswalk?"*, *"Are they facing the road?"*, *"Are they near a curb?"*. A pedestrian-grounded teacher produces a distillation signal the student cannot satisfy with background context alone, while preserving real-time inference speed.

### 2. Scene-Balanced Dataset
Ensure each filming location appears in both crossing and non-crossing conditions. This decorrelates scene type from crossing label, eliminating the environment-intent correlation that EfficientPIE currently exploits. The model would be forced to find genuine behavioral signal.

---

## Dataset Setup (JAAD)

```bash
# 1. Download JAAD video clips
wget http://data.nvision2.eecs.yorku.ca/JAAD_dataset/data/JAAD_clips.zip
unzip JAAD_clips.zip -d JAAD_videos

# 2. Clone JAAD annotations
git clone https://github.com/ykotseruba/JAAD.git

# 3. Move clips into the JAAD repo
mv JAAD_videos/JAAD_clips JAAD/

# 4. Extract frames (parallelized)
python extract_images_parallel.py
```

JAAD contains **346 video clips** from a front-facing dashboard camera, yielding **40,046 samples** after clipping at 0.5 overlap. Each sample is a pedestrian track labeled *crossing* or *not-crossing*.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision torchaudio
pip install pillow tqdm tensorboard thop
# For VLM distillation:
pip install openai-clip
```

---

## Training

**Standard training on JAAD:**
```bash
python train_EfficientPIE_JAAD.py \
    --data-path ./JAAD \
    --epochs 40 \
    --batch-size 32 \
    --lr 1e-5 \
    --device cuda
```

**VLM Knowledge Distillation (requires CLIP embeddings pre-extracted):**
```bash
# Step 1: extract CLIP embeddings offline
python scripts/extract_vlm_features.py --data-path ./JAAD

# Step 2: train with distillation loss
python train_EfficientPIE_JAAD_distill.py \
    --data-path ./JAAD \
    --epochs 40 \
    --batch-size 32 \
    --weights weights/transfer_best_model_JAAD_best.pth \
    --device cuda
```

TensorBoard logs are written to `runs/`. View with:
```bash
tensorboard --logdir=runs
```

---

## Evaluation

**Standard evaluation:**
```bash
python test_EfficientPIE_JAAD.py \
    --data-path ./JAAD \
    --weights weights/transfer_best_model_JAAD_best.pth \
    --device cuda
```

**Occlusion ablation (11 masking conditions):**
```bash
python test_EfficientPIE_JAAD_occlusion.py \
    --data-path ./JAAD \
    --weights weights/transfer_best_model_JAAD_best.pth \
    --device cuda
```

**Scale-stratified analysis:**
```bash
python run_scale_inference.py \
    --data-path ./JAAD \
    --weights weights/transfer_best_model_JAAD_best.pth
```

---

## Grad-CAM++ Visualization

```bash
python gradcam_inference_JAAD.py \
    --data-path ./JAAD \
    --weights weights/transfer_best_model_JAAD_best.pth \
    --device cuda
```

Outputs are saved to `results/gradcam/` with filenames encoding ground truth, prediction, and correctness (e.g., `sample_0193_gt-crossing_pred-not_crossing_WRONG.png`). Distilled model outputs go to `results/gradcam_*_distill/`.

---

## Pretrained Weights

| File | Description |
|------|-------------|
| `weights/transfer_best_model_JAAD_best.pth` | Best EfficientPIE checkpoint trained on JAAD (88.3% acc) |
| `weights/transfer_best_model_distill.pth` | Best distilled model (CLIP ViT-B/32 teacher) |

---

## References

1. Qu et al., *EfficientPIE: real-time prediction on pedestrian crossing intention with sole observation*, IJCAI 2025.
2. Rasouli et al., *PIE: A Large-Scale Dataset and Models for Pedestrian Intention Estimation*, ICCV 2019.
3. Kotseruba et al., *Joint Attention in Autonomous Driving (JAAD)*, arXiv 2016.
4. Hu et al., *Squeeze-and-Excitation Networks*, IEEE TPAMI 2019.
5. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017.
6. Munir et al., *Pedestrian Vision Language Model for Intentions Prediction*, IEEE OJITS 2025.
7. Liu et al., *Spatiotemporal Relationship Reasoning for Pedestrian Intent Prediction*, IEEE RA-L 2020.
