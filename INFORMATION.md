# DINO-based Few-Shot Industrial Object Recognition

## Overview

This project proposes a retrieval-based few-shot object recognition framework for industrial inventory management.

Unlike conventional Few-Shot Object Detection (FSOD) methods that directly predict bounding boxes, our approach focuses on learning a robust visual representation from extremely limited training samples and retrieving the nearest category in the embedding space.

The proposed framework is designed for industrial environments where

- only **1–14 training images per class** are available,
- training images contain **a single close-up object**,
- inference images contain **multiple tiny objects** inside a shopping cart,
- severe **Domain Gap** and **Scale Mismatch** exist between training and inference.

The framework is designed to gradually evolve toward a generalized industrial FSOD system.

---

# Dataset Characteristics

| Property | Value |
|-----------|------:|
| Total classes | 110 |
| Base classes | 63 |
| Novel classes | 47 |
| Training images | 609 |
| Validation images | 40 |
| Avg. images/class | 5.5 |
| Min images/class | 1 |
| Training scene | Single close-up object |
| Validation scene | Multiple products in shopping cart |

The dataset differs significantly from common benchmarks such as PASCAL VOC or MS COCO.

---

# Motivation

Existing FSOD algorithms assume that

- train and test images follow similar distributions,
- object scales remain relatively consistent,
- sufficient support images are available.

These assumptions are violated in real inventory management systems.

Our dataset simultaneously suffers from

- Extreme few-shot learning
- Domain Shift
- Scale Mismatch
- Background Clutter
- Long-tail class distribution

Therefore, directly applying existing FSOD methods leads to poor generalization.

---

# Proposed Framework

The proposed baseline consists of five major stages.

```
Training Images
        │
        ▼
Object Crop
(BBox-based)
        │
        ▼
DINOv2 Feature Extractor
(Self-supervised Representation)
        │
        ▼
Embedding Layer
(256-D)
        │
        ▼
Sub-center ArcFace
Metric Learning
        │
        ▼
Embedding Database
(Offline Construction)
        │
        ▼
FAISS Retrieval
(k-NN Search)
        │
        ▼
Predicted Category
```

Unlike detector-based pipelines, the proposed method performs **metric learning** followed by **nearest-neighbor retrieval**.

---

# Model Components

## 1. Object Crop

Before training, every training image is cropped using the COCO annotation.

The cropping procedure

- removes unnecessary background,
- keeps only the object region,
- updates the COCO annotation automatically,
- significantly reduces scale variation.

This preprocessing improves representation learning without introducing additional labels.

---

## 2. DINOv2 Representation Learning

The backbone is initialized using **DINOv2**, a self-supervised Vision Transformer.

Advantages include

- no dependence on ImageNet labels,
- strong generalization,
- robust local feature representation,
- transferable embeddings,
- improved performance under limited supervision.

Instead of learning object categories from scratch, the network starts from a universal visual representation.

---

## 3. Metric Learning

Instead of conventional classification loss, the embedding space is optimized using **Sub-center ArcFace Loss**.

The objective encourages

- compact intra-class embeddings,
- large inter-class margins,
- robustness against noisy samples,
- multiple cluster centers for each category.

This produces highly discriminative embeddings suitable for retrieval.

---

## 4. Embedding Database

After every validation stage,

embeddings are extracted from all training images.

Several augmented views are additionally generated.

Current augmentation includes

- Original
- Random Crop
- Left Occlusion
- Right Occlusion
- Top Occlusion
- Bottom Occlusion
- Cross-shaped Occlusion

The augmented embeddings are merged into a single embedding database.

This improves robustness against

- partial occlusion,
- viewpoint changes,
- illumination changes,
- object truncation.

---

## 5. FAISS Retrieval

Instead of training a classifier,

the final prediction is obtained using **FAISS k-NN retrieval**.

Pipeline

```
Query Image
      │
      ▼
DINOv2
      │
      ▼
Embedding
      │
      ▼
FAISS Search
      │
      ▼
Top-k Nearest Embeddings
      │
      ▼
Majority Voting
      │
      ▼
Predicted Category
```

This design allows

- adding new categories without retraining,
- few-shot scalability,
- efficient inference,
- incremental database updates.

---

# Current Baseline

Current implementation includes

- DINOv2 backbone
- 256-dimensional embedding layer
- Sub-center ArcFace
- FAISS retrieval
- k-NN prediction
- Offline embedding database
- Multi-view embedding augmentation

---

# Planned Extensions

The current repository serves as the baseline for future research.

Planned modules include

## Domain-aware Feature Adaptation (DAFA)

DAFA aims to reduce the feature discrepancy between

- close-up training images
- real shopping-cart scenes

using feature distribution alignment.

Expected benefits

- background suppression
- domain-invariant representation
- improved retrieval under real environments

---

## Scale-aware Feature Alignment (SAFA)

SAFA is designed to compensate for the severe scale mismatch between

- large training objects
- tiny inference objects

through multi-scale feature alignment.

Expected improvements include

- small-object robustness
- better localization cues
- stable embedding extraction across scales

---

# Research Goal

The long-term objective is to develop an industrial few-shot object detection framework that

- generalizes across unseen environments,
- adapts to newly introduced products,
- works under extremely limited supervision,
- supports continual database expansion,
- bridges the gap between representation learning and industrial object detection.

---

# References

- DINO (ICCV 2021)
- DINOv2 (2023)
- ArcFace (CVPR 2019)
- Sub-center ArcFace (ECCV 2020)
- FAISS (IEEE TBD 2021)
- DANN (ICML 2015)
- AdaIN (ICCV 2017)
- Feature Pyramid Network (CVPR 2017)

---

# Repository Structure

```
orca/
│
├── checkpoints/
├── data/
│   ├── train/
│   ├── valid/
│   ├── example1_annotation_coco_remapped_cropped.json
│   └── crop_coords.json
│
├── notebooks/
│
├── models/
│
├── inference/
│
├── INFORMATION.md
└── README.md
```

---

# Current Status

- ✅ Dataset preprocessing
- ✅ COCO crop generation
- ✅ DINOv2 representation learning
- ✅ Metric learning
- ✅ Embedding database
- ✅ FAISS retrieval baseline
- 🚧 Domain-aware Feature Adaptation (DAFA)
- 🚧 Scale-aware Feature Alignment (SAFA)
- 🚧 Full industrial few-shot object detection framework