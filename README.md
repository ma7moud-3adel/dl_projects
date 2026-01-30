# Deep Learning Experiments: Dense vs CNN
## MNIST & PlantVillage Image Classification

---

##  Project Objective
This project aims to **compare Fully Connected (Dense) models and Convolutional Neural Networks (CNNs)** on image classification tasks, analyzing not only accuracy but also:

- Error patterns
- Confusion matrices
- Misclassified samples
- Model behavior

Experiments are conducted on:
- **MNIST** (handwritten digits – 10 classes)
- **PlantVillage** (plant disease classification – 38 classes)

---

## Dataset 1: MNIST (10 Classes)

### 🔹 Experiment 1: MNIST – CNN

- **Test Accuracy:** `0.9784`
- **Total Test Samples:** 10,000
- **Misclassified Samples:** 216

**Classification Metrics (Test):**
- Macro F1-score ≈ **0.978**
- Weighted F1-score ≈ **0.978**

**Top Confusion Pairs:**
| True | Pred | Count |
|-----|------|-------|
| 9 | 4 | 16 |
| 7 | 2 | 15 |
| 8 | 2 | 8 |
| 7 | 9 | 7 |
| 2 | 7 | 7 |

**Observation:**
CNN effectively learns spatial patterns (edges and strokes), leading to strong generalization. Most errors occur between visually similar digits.

---

### 🔹 Experiment 2: MNIST – Dense (ANN)

- **Test Accuracy:** `0.9801`
- **Total Test Samples:** 10,000
- **Misclassified Samples:** 199

**Classification Metrics (Test):**
- Macro F1-score ≈ **0.980**
- Weighted F1-score ≈ **0.980**

**Top Confusion Pairs:**
| True | Pred | Count |
|-----|------|-------|
| 2 | 7 | 14 |
| 5 | 3 | 11 |
| 9 | 4 | 9 |
| 8 | 9 | 8 |
| 4 | 9 | 8 |

**Observation:**
Despite ignoring spatial structure (due to flattening), Dense models perform competitively on MNIST because the dataset is simple and low-dimensional.

---

## CNN vs Dense – MNIST Comparison

| Model | Test Accuracy | Misclassified | Key Strength |
|-----|---------------|---------------|--------------|
| CNN | 0.9784 | 216 | Learns spatial features |
| Dense | 0.9801 | 199 | Fits simple data well |

### Key Insight
Although Dense slightly outperforms CNN on MNIST, this advantage is **dataset-specific**. MNIST images are small (28×28) and simple, allowing Dense models to perform well.

However, this does **not scale** to real-world image datasets.

---

## Why CNNs Are Preferred for Real Images
Dense networks require flattening images:
- MNIST: 28×28 = 784 features (manageable)
- PlantVillage: 224×224×3 ≈ 150,000 features

This leads to:
- Huge parameter counts
- Poor generalization
- High overfitting risk

CNNs overcome this by:
- Preserving spatial structure
- Sharing weights
- Learning local patterns efficiently

---

## Dataset 2: PlantVillage (Next Stage)
Upcoming experiments will apply the same pipeline to PlantVillage:
- CNN vs Dense
- Metrics & confusion matrices
- Misclassified image analysis

CNNs are expected to significantly outperform Dense models on this dataset.

---

## Next Steps
- Run PlantVillage CNN experiment
- Compare against Dense baseline
- Tune hyperparameters
- Extend analysis to training time & model size
