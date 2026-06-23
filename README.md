# 🏏 Real-Time Batsman Footwork Analysis

> Poor footwork is the #1 cause of batting dismissals, yet real-time automated feedback doesn't exist. This project builds a multi-task deep learning model that simultaneously classifies footwork corrections, predicts quality scores, and flags dismissal risk from pose keypoints — **no GPU required at inference**.

**Yash Sarda** · Master of AI & Machine Learning · Adelaide University · 2026

---

## 📋 Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Pipeline](#pipeline)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Ablation Study](#ablation-study)
- [Results](#results)
- [Strengths and Limitations](#strengths-and-limitations)
- [Future Work](#future-work)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Citation](#citation)

---

## Overview

Cricket coaching relies on expert observation — slow, expensive, and unavailable to most players. This project replaces that bottleneck with an end-to-end deep learning pipeline that runs in real time on CPU.

Given a video of a batsman facing a delivery, the system:

1. Extracts 33 pose keypoints per frame using **MediaPipe** (no GPU needed)
2. Passes the keypoint sequence through a **multi-task BiLSTM + attention model**
3. Outputs three predictions simultaneously in a single forward pass:
   - **Footwork correction class** — which of 5 corrections the batsman needs
   - **Quality score** — a continuous score of footwork execution quality
   - **Dismissal risk** — binary flag for high-risk footwork patterns

---

## Problem Statement

| Challenge | Detail |
|---|---|
| Expert dependency | Coaching feedback requires skilled observers — unavailable to most players |
| Latency | Manual feedback arrives after the delivery, not during training |
| Existing systems | Either classify shots (not footwork) or require expensive motion-capture rigs |

**Research Question:** Can a multi-task deep learning model automatically classify footwork corrections, predict quality scores, and assess dismissal risk from pose keypoints — in real time?

---

## Pipeline

| Stage | Output |
|---|---|
| Cricket 26 screen recordings | 299 raw `.npy` keypoint files |
| MediaPipe keypoint extraction | Keypoints ∈ ℝ^(T × 33 × 2), T ≈ 70–230 frames @ 60 FPS, hip-midpoint normalised |
| Manual augmentation + labelling | 500 samples (raw + augmented) |
| TimeGAN synthetic generation | +500 synthetic samples |
| **Final dataset** | **1,000 samples, 5 classes, balanced** |

---

## Dataset

| Class | Label | Dismissal Risk | Raw | Augmented | Synthetic | Total |
|---|---|---|---|---|---|---|
| No Correction Needed | 0 | Low | 100 | — | 100 | 200 |
| Advance Stride | 1 | Low | 49 | 51 | 100 | 200 |
| Widen Back Foot | 2 | HIGH | 50 | 50 | 100 | 200 |
| Transfer Weight Forward | 3 | HIGH | 50 | 50 | 100 | 200 |
| Adjust Guard | 4 | Low | 50 | 50 | 100 | 200 |
| **TOTAL** | | | **299** | **201** | **500** | **1,000** |

---

## Model Architecture

| Layer | Detail |
|---|---|
| Input | Keypoints ∈ ℝ^(T × 33 × 2) |
| Per-joint embedding | TimeDistributed Dense(32) per joint |
| Temporal encoder 1 | BiLSTM (256 units, return_sequences=True) |
| Attention | Multi-Head Attention (4 heads) + LayerNorm |
| Temporal encoder 2 | BiLSTM (256 units) |
| Bottleneck | Dense(512) + Dropout(0.3) |
| Head 1 — Quality Score | Dense(128) → Dense(1), Linear activation, Loss: MSE, Metric: MAE |
| Head 2 — Dismissal Risk | Dense(128) → Dense(1), Sigmoid activation, Loss: BCE, Metric: AUC-ROC |
| Head 3 — Correction Class | Dense(128) → Dense(5), Softmax activation, Loss: Focal(γ=2), Metric: Macro F1 |

**Joint loss:** Kendall et al. uncertainty-weighted multi-task loss — automatically balances task weights during training, no manual tuning of loss coefficients.

**Training config:** AdamW · lr=1e-4 · CosineDecay · 60 epochs · batch=32 · Kaggle T4 GPU

---

## Ablation Study

| Version | Key Changes | MAE ↓ | Macro F1 ↑ | AUC-ROC ↑ | Cohen's κ ↑ |
|---|---|---|---|---|---|
| V1 — Baseline BiLSTM | Single BiLSTM, cross-entropy, no augmentation | 1.153 | 0.421 | 0.813 | 0.313 |
| **V2 — + Attention + Focal Loss ⭐** | Per-joint embedding, 4-head attention, focal loss γ=2, LayerNorm | **0.876** | **0.603** | **0.920** | **0.513** |
| V3 — + Train-Time Augmentation | 5 augmentation ops: temporal jitter, noise, flip, speed perturb, random crop | 0.889 | 0.581 | 0.915 | 0.488 |
| V4 — + Velocity Features + TTA | Velocity features (Δposition), 10 augmentations, test-time averaging (7 passes) | 0.925 | 0.555 | 0.923 | 0.463 |

**Best model: V2.** Attention + focal loss produced the largest single improvement across all versions. V1→V2 delta: **Macro F1 +43%, AUC-ROC +13%**.

---

## Results

### Key Metrics — V2 (Best Model)

| Metric | Value |
|---|---|
| Quality Score MAE | **0.876** |
| Correction Macro F1 | **0.603** |
| Dismissal Risk AUC-ROC | **0.920** |
| Cohen's κ | **0.513** |
| Inference latency | **≤ 200ms on CPU** |

### Per-Class F1 Highlights

| Class | V1 F1 | V2 F1 | Note |
|---|---|---|---|
| Transfer Weight Forward | — | **0.85** | Best class; kinematically distinct, 20/20 correct in confusion matrix |
| Widen Back Foot | 0.19 | **0.69** | Largest per-class gain; attention made the temporal pattern visible |
| Adjust Guard | — | lowest | Consistently hardest; subtle stance shift confused with No Correction |

### Confusion Matrix — V2 (Best Model)

| | Pred: NoCor | Pred: Adv | Pred: Widen | Pred: Trans | Pred: Adj |
|---|---|---|---|---|---|
| **Act: NoCor** | 8 | 3 | 1 | 0 | 8 |
| **Act: Adv** | 4 | 10 | 2 | 2 | 2 |
| **Act: Widen** | 1 | 2 | 12 | 2 | 3 |
| **Act: Trans** | 0 | 0 | 0 | **20** | 0 |
| **Act: Adj** | 2 | 4 | 3 | 0 | 11 |

Main confusion axis: **No Correction ↔ Adjust Guard** — both involve minimal body movement and are visually similar in keypoint space.

---

## Strengths and Limitations

### Strengths

| Strength | Detail |
|---|---|
| Multi-task efficiency | One forward pass produces 3 clinically relevant outputs — no separate models needed |
| No GPU at inference | MediaPipe runs on CPU; inference ≤ 200ms per delivery |
| Strong dismissal detection | AUC-ROC = 0.920 — reliable risk signal for coaches even with 1,000 samples |
| Principled uncertainty | Kendall et al. loss auto-balances task weights throughout training |
| Rigorous evaluation | 4-version ablation study isolates the contribution of each design decision |

### Limitations

| Limitation | Detail |
|---|---|
| Small dataset | 100 samples/class — real-world transfer to live cricket unvalidated |
| Class confusion | No Correction ↔ Adjust Guard overlap in keypoint space |
| Fixed sequence length | Padding/cropping to T=128 discards temporal context in long deliveries |
| Synthetic data source | Cricket 26 game footage, not real cricket — domain gap unquantified |

---

## Future Work

| Priority | Improvement | Rationale |
|---|---|---|
| 🔴 HIGH | Real cricket video dataset | Even 200 real samples/class would significantly close the domain gap |
| 🔴 HIGH | Graph Neural Network for joints | GCN explicitly models anatomical joint relationships (hip–knee–ankle chain) — better spatial inductive bias than per-joint Dense embedding |
| 🟡 MED | Transformer temporal encoder | Replace BiLSTM with self-attention across all T frames for better long-range temporal modelling |
| 🟡 MED | 3D keypoints via depth estimation | Extend to (T, 33, 3) using MediaPipe world landmarks — Z-coordinate critical for forward weight transfer detection |
| 🟢 LOW | Real-time inference pipeline | Webcam → MediaPipe → model → live overlay; sub-200ms already achieved, needs API wrapper and frontend |
| 🟢 LOW | Expert quality score annotation | Replace rule-based scores with certified cricket coach annotations for richer regression targets |

---

## Tech Stack

| Component | Technology |
|---|---|
| Pose estimation | MediaPipe |
| Deep learning framework | PyTorch |
| Synthetic data generation | TimeGAN |
| Data augmentation | Temporal jitter, Gaussian noise, horizontal flip, speed perturbation, random crop |
| Training hardware | Kaggle T4 GPU |
| Data source | Cricket 26 screen recordings |

---

## Getting Started

### Prerequisites

```bash
pip install torch mediapipe numpy pandas scikit-learn matplotlib
```

### Clone

```bash
git clone https://github.com/yashsarda18/batsman-footwork-analysis.git
cd batsman-footwork-analysis
```

### Extract keypoints

```bash
python src/extract_keypoints.py --input data/raw_videos/ --output data/keypoints/
```

### Train

```bash
python src/train.py --model v2 --epochs 60 --batch_size 32
```

### Inference

```bash
python src/inference.py --video path/to/batting_clip.mp4
```

---

## Citation

```bibtex
@misc{sarda2026footwork,
  author      = {Yash Sarda},
  title       = {Real-Time Batsman Footwork Analysis: A Multi-Task LSTM Approach with Ablation Study},
  year        = {2026},
  institution = {Adelaide University},
  note        = {Master of AI & Machine Learning, Assignment 3}
}
```

---

*Built as part of Deep Learning coursework — Adelaide University, 2026.*
