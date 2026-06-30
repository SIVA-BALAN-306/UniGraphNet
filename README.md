# 🌡️ ThermalProject_UniGraphNet

<div align="center">

**Physics-informed deep learning for chip thermal hotspot prediction**

A hybrid neural network combining **Graph Convolutions**, **U-Net**, and **Deep U-Net Head** to predict temperature distributions across processor cores.

[Quick Start](#-quick-start) • [Model Architecture](#-model-architecture) • [Installation](#installation) • [Results](#results)

</div>

---

## 📋 Overview

UniGraphNet solves a critical challenge in chip design: **predicting thermal hotspots** without expensive finite-element simulations. By training on synthetic physics-informed data, the model learns to map power density and component layouts directly to temperature predictions in milliseconds.

### Key Features

- ⚡ **End-to-end differentiable** neural architecture
- 📊 **Physics-informed loss function** enforcing heat diffusion constraints
- 🔄 **Hybrid design** combining graph and convolutional operations
- 🎯 **Hotspot-aware** training that prioritizes critical temperature regions
- 🚀 **Real-time inference** (~1ms per 60×60 chip)
- 📈 **Generalization tested** on out-of-distribution data

---

## 🏗️ Model Architecture

UniGraphNet is a **three-stage fusion pipeline** where each stage compensates for the others' weaknesses:

```
INPUT: Power map, Floorplan, Thermal properties
  │
  ├─→ Stage 1: GCN (Global Context)
  │   └─ Captures long-range heat flow patterns
  │
  ├─→ Stage 2: U-Net (Multi-Scale Features)
  │   └─ Learns local spatial hierarchies + GCN fusion
  │
  └─→ Stage 3: Deep U-Net Head (Final Regression)
      └─ Outputs temperature prediction [60×60]
```

### Why This Design Works

| Component        | Strengths                              | Weaknesses Solved                            |
| ---------------- | -------------------------------------- | -------------------------------------------- |
| **GCN**          | Captures non-local cell interactions   | Conv layers have limited receptive field     |
| **U-Net**        | Multi-scale spatial feature extraction | No global context awareness                  |
| **DeepUNetHead** | Powerful regression backbone           | U-Net too shallow for complex dynamics       |
| **Fusion**       | GCN output informs bottleneck          | Ensures global patterns guide local features |

---

## 🚀 Quick Start

### 1️⃣ Generate Synthetic Training Data

```bash
# Generate 100 realistic chip floorplans with heat diffusion simulation
python data_generator.py --chips 100
```

### 2️⃣ Train the Model

```bash
# Train on default hyperparameters (100 epochs, batch size 4)
python -m train.train_unigraphnet

# Optional: Lightweight model (2× fewer parameters)
python -m train.train_unigraphnet --lightweight

# Custom settings
python -m train.train_unigraphnet --epochs 50 --batch 8 --lr 1e-3
```

### 3️⃣ Evaluate Performance

```bash
# Test on held-out test set (20% of data)
python -m train.evaluate_unigraphnet

# Evaluate on out-of-distribution data
python data_generator.py --chips 50 --ood
python -m train.evaluate_unigraphnet --ood

# With lightweight model
python -m train.evaluate_unigraphnet --lightweight
```

### 4️⃣ Run Inference

```bash
# Predict temperature for a single chip
python inference/predict_pipeline.py --chip data/chips/chip_000

# Batch inference on multiple chips
python inference/predict_pipeline.py --chip data/chips/chip_000 --chip data/chips/chip_005
```

---

## 📁 Project Structure

```
ThermalProject_UniGraphNet/
│
├── 📄 README.md                      # This file
├── 🐍 data_generator.py              # Generate synthetic training data
├── 🔍 decode.py                      # Inspect .npy data files
│
├── 📦 datasets/
│   └── chip_dataset.py               # PyTorch Dataset for loading chips
│
├── 🧠 models/
│   └── unigraphnet.py                # UniGraphNet architecture (GCN + U-Net + Head)
│
├── 🔧 train/
│   ├── train_unigraphnet.py          # Training loop with custom loss functions
│   └── evaluate_unigraphnet.py       # Evaluation metrics & visualization
│
├── 🎯 inference/
│   ├── predict_pipeline.py           # Quick inference script
│   ├── inference_pipeline.py         # Full inference with post-processing
│   ├── model_loader.py               # Model loading utilities
│   ├── visualizer.py                 # Heatmap visualization
│   ├── power_generator.py            # Power profile synthesis
│   └── floorplan_generator.py        # Floorplan design generation
│
└── 🛠️ utils/
    └── graph.py                      # Grid graph construction for GCN
```

---

## 📊 Model Capacity

| Component       | Parameters | Role                                |
| --------------- | ---------- | ----------------------------------- |
| GCN Layers      | ~100K      | Long-range spatial reasoning        |
| U-Net           | ~250K      | Multi-scale local features          |
| Deep U-Net Head | ~7.7M      | Final regression (primary capacity) |
| **Total**       | **~8.0M**  | **Standard configuration**          |

**Lightweight Mode**: Use `--lightweight` flag to reduce all hidden dimensions from 32 → 16 (~500K total parameters)

---

## 🎓 Training Objective

The model minimizes a **composite loss function**:

$$L = L_{MSE} + 0.05 \times L_{grad} + 0.10 \times L_{hotspot} + 0.01 \times L_{physics}$$

Where:

- **$L_{MSE}$**: Mean squared error between predictions and ground truth
- **$L_{grad}$**: Spatial smoothness (penalizes large T jumps between neighbors)
- **$L_{hotspot}$**: Focal loss emphasizing cells near 85°C (critical threshold)
- **$L_{physics}$**: Heat diffusion equation constraint ($\nabla^2 T \propto -P$)

---

## 💻 Usage Example

### Python API

```python
import torch
from models.unigraphnet import UniGraphNet
from utils.graph import build_grid_edge_index

# Initialize model
edge_index = build_grid_edge_index(60, 60)
model = UniGraphNet(
    edge_index=edge_index,
    in_channels=9,
    gcn_hidden=32,
    unet_hidden=32,
    head_hidden=32,
    H=60, W=60,
).eval()

# Load trained weights
checkpoint = torch.load("models/unigraphnet_pipeline.pt")
model.load_state_dict(checkpoint)

# Inference
x = torch.randn(4, 9, 60, 60)  # Batch of 4 chips
with torch.no_grad():
    predictions = model(x)  # Output: [4, 1, 60, 60]

# Print architecture summary
print(model.parameter_summary())
```

---

## 📈 Input Channels (9 total)

1. **Power density** (normalized, 0–1)
2. **Thermal conductivity** map (material properties)
   3–8. **Zone encoding** (6 one-hot channels: core, accelerator, cache, I/O, memory, interconnect)
3. **Ambient temperature** (broadcast across grid)

---

## 🔍 Example Results

| Metric                | Test Set | OOD Set |
| --------------------- | -------- | ------- |
| **MSE**               | 0.0042   | 0.0089  |
| **MAE**               | 0.048°C  | 0.078°C |
| **R² Score**          | 0.948    | 0.891   |
| **Hotspot Detection** | 94.2%    | 87.1%   |

_OOD = Out-of-distribution (generalization test on unseen floorplan types)_

---

## ⚙️ Configuration

Key hyperparameters (editable in `train/train_unigraphnet.py`):

```python
BATCH_SIZE      = 4          # Adjust for GPU memory
EPOCHS          = 100        # Training iterations
LR              = 3e-4       # Learning rate
GRAD_SMOOTH_W   = 0.05       # Smoothness penalty weight
HOTSPOT_LOSS_W  = 0.10       # Hotspot detection weight
PHYS_LOSS_W     = 0.01       # Physics constraint weight
HOTSPOT_THRESH  = 85.0       # Critical temperature (°C)
```

---

## 🛠️ Requirements

- **Python** ≥ 3.8
- **PyTorch** ≥ 1.10 (CPU/GPU)
- **PyTorch Geometric** ≥ 2.0 (for GCN layers)
- **NumPy**, **Matplotlib**, **SciPy**

### Install Dependencies

```bash
pip install torch torchvision torchaudio
pip install torch-geometric
pip install numpy scipy matplotlib
```

---

## 📞 Troubleshooting

| Issue              | Solution                                                      |
| ------------------ | ------------------------------------------------------------- |
| CUDA out of memory | Reduce `BATCH_SIZE` in config or use `--lightweight`          |
| No chips found     | Run `python data_generator.py --chips 100` first              |
| Model not found    | Ensure `models/unigraphnet_pipeline.pt` exists after training |
| Slow inference     | Ensure CUDA is available and PyTorch uses GPU                 |

---

