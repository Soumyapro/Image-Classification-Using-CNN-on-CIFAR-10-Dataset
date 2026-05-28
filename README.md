# Deep Learning Based Image Classification Using CNN on CIFAR-10 Dataset

---

## Overview

This project implements a **Convolutional Neural Network (CNN)** from scratch to classify images from the **CIFAR-10 dataset** into 10 categories. The model achieves a test accuracy of **85.84%** using data augmentation, batch normalization, dropout regularization, and learning rate scheduling.

---

## Dataset — CIFAR-10

| Property | Details |
|---|---|
| Total Images | 60,000 |
| Training Images | 50,000 |
| Testing Images | 10,000 |
| Image Size | 32 × 32 × 3 (RGB) |
| Classes | 10 |
| Images per Class | 6,000 (balanced) |

### Classes
| Label | Class | Label | Class |
|---|---|---|---|
| 0 | Airplane | 5 | Dog |
| 1 | Automobile | 6 | Frog |
| 2 | Bird | 7 | Horse |
| 3 | Cat | 8 | Ship |
| 4 | Deer | 9 | Truck |

---

## Model Architecture

A custom **3-block CNN** with progressively increasing filters:

```
Input (32×32×3)
      ↓
┌─────────────────────────────────────────┐
│ Block 1                                 │
│  Conv2D(32, 3×3, relu, same)            │
│  BatchNormalization                     │
│  Conv2D(32, 3×3, relu, same)            │
│  MaxPooling2D(2×2) → 16×16             │
│  Dropout(0.2)                           │
└─────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────┐
│ Block 2                                 │
│  Conv2D(64, 3×3, relu, same)            │
│  BatchNormalization                     │
│  Conv2D(64, 3×3, relu, same)            │
│  MaxPooling2D(2×2) → 8×8              │
│  Dropout(0.2)                           │
└─────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────┐
│ Block 3                                 │
│  Conv2D(128, 3×3, relu, same)           │
│  BatchNormalization                     │
│  Conv2D(128, 3×3, relu, same)           │
│  MaxPooling2D(2×2) → 4×4              │
│  Dropout(0.2)                           │
└─────────────────────────────────────────┘
      ↓
┌─────────────────────────────────────────┐
│ Classifier Head                         │
│  Flatten → 2048                         │
│  Dense(128, relu) → Dropout(0.2)        │
│  Dense(64, relu)  → Dropout(0.2)        │
│  Dense(10, softmax)                     │
└─────────────────────────────────────────┘
```

**Total Parameters:** ~559,082

---

## ⚙️ Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Categorical Crossentropy |
| Batch Size | 64 |
| Epochs | 50 (with Early Stopping) |
| Metrics | Accuracy |

### Callbacks
| Callback | Configuration |
|---|---|
| EarlyStopping | patience=10, restore_best_weights=True |
| ReduceLROnPlateau | factor=0.5, patience=5, min_lr=1e-6 |
| ModelCheckpoint | save_best_only=True → `best_model.keras` |

### Data Augmentation
```python
ImageDataGenerator(
    rotation_range    = 15,
    width_shift_range = 0.1,
    height_shift_range= 0.1,
    horizontal_flip   = True,
    zoom_range        = 0.1
)
```

---

## Results

| Metric | Value |
|---|---|
| est Accuracy | **85.84%** |
| Test Loss | ~0.45 |
| Train Accuracy | ~88% |
| Train-Val Gap | ~3% (minimal overfitting) |

### Training Curves
- Both train and validation accuracy converge steadily
- Loss decreases smoothly across all 50 epochs
- Small spike around epoch 45 due to learning rate reduction (expected behaviour)

---

##  Getting Started

### Prerequisites
```bash
pip install tensorflow numpy matplotlib pandas
```

### Run on Google Colab
1. Open [Google Colab](https://colab.research.google.com/)
2. Upload `CIFAR_10.ipynb`
3. Run all cells (`Runtime → Run All`)

### Clone & Run Locally
```bash
git clone https://github.com/yourusername/cifar10-cnn.git
cd cifar10-cnn
pip install -r requirements.txt
jupyter notebook CIFAR_10.ipynb
```

---

## Project Structure

```
cifar10-cnn/
│
├── CIFAR_10.ipynb        ← Main notebook
├── best_model.keras      ← Saved best model weights
├── requirements.txt      ← Dependencies
└── README.md             ← This file
```

---

## Requirements

```
tensorflow>=2.10
numpy
pandas
matplotlib
scikit-learn
opencv-python
```
