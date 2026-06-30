# ThermalProject_UniGraphNet

Physics-informed surrogate model for chip thermal hotspot prediction using
**UniGraphNet** — an end-to-end GCN + U-Net + Deep U-Net pipeline trained on
synthetic steady-state heat diffusion data.

---

## Model: UniGraphNet

UniGraphNet is a three-stage fusion pipeline:

```
Input x  [B, C, H, W]
   │
   ├──────────────────────────────────────────────────────────────────────┐
   │  Stage 1 – GCN (Graph Convolutional Network)                         │
   │  • Flattens [B,C,H,W] → [B,N,C]  (N = H×W grid nodes)              │
   │  • Two GCN layers with LayerNorm and Dropout                         │
   │  • Captures long-range heat diffusion between cells                  │
   │  • Output: gcn_map [B, gcn_hidden, H, W]                            │
   └─────────────────────────────────────────────────┐                    │
                                                      ▼                    │
   ┌──────────────────────────────────────────────────────────────────┐   │
   │  Stage 2 – U-Net (Convolutional Encoder-Decoder + GCN Fusion)    │   │
   │  • Encoder: 2 down-steps (double conv + MaxPool)                  │   │
   │  • Bottleneck fused with GCN map via cat → 1×1 conv              │   │
   │  • Decoder: 2 up-steps with skip connections                      │   │
   │  • Output: unet_feat [B, unet_hidden, H, W]                      │   │
   └──────────────────────────────────────────────────┐               │   │
                                                       │               │   │
   ┌───────────────────────────────────────────────────▼───────────────────┘
   │  cat([x, unet_feat])  [B, C + unet_hidden, H, W]
   │
   │  Stage 3 – DeepUNetHead (Deep U-Net Regression Head)
   │  • 4 encoder levels + bottleneck + 4 decoder levels
   │  • Skip connections at every level
   │  • Produces final temperature prediction
   │
   └──▶  pred [B, 1, H, W]   (normalised temperature 0–1)
```

### Why this integration works

| Stage           | Role                                          | Compensates for                             |
|-----------------|-----------------------------------------------|---------------------------------------------|
| **GCN**         | Long-range cell-to-cell heat propagation      | Convolutions' limited receptive field       |
| **U-Net**       | Multi-scale local spatial feature extraction  | GCN's lack of spatial hierarchy             |
| **DeepUNetHead**| Deep spatial regression with skip connections | U-Net's shallow depth                       |
| **Fusion**      | GCN → U-Net bottleneck via `cat + 1×1 conv`  | Ensures global context reaches conv stages  |

---

## Quick Start

```bash
# 1. Generate 100 chips
python data_generator.py --chips 100

# 2. Train
python -m train.train_unigraphnet

# 3. Evaluate
python -m train.evaluate_unigraphnet

# 4. OOD evaluation
python data_generator.py --chips 50 --ood
python -m train.evaluate_unigraphnet --ood

# 5. Lightweight model
python -m train.train_unigraphnet --lightweight
python -m train.evaluate_unigraphnet --lightweight

# 6. Single-chip inference
python inference/predict_pipeline.py --chip data/chips/chip_000
```

---

## File Structure

```
ThermalProject_UniGraphNet/
├── data_generator.py              # Synthetic chip data generation
├── ablation_results.json          # Sample ablation results
├── datasets/
│   └── chip_dataset.py
├── models/
│   └── unigraphnet.py             # UniGraphNet (GCN + U-Net + DeepUNetHead)
├── train/
│   ├── train_unigraphnet.py       # Training script
│   └── evaluate_unigraphnet.py    # Full evaluation metrics
├── inference/
│   └── predict_pipeline.py        # Single/multi-chip inference
└── utils/
    └── graph.py
```

---

## Model Parameters (default hidden=32)

| Stage            | Parameters |
|------------------|------------|
| GCN              | ~100K      |
| U-Net            | ~250K      |
| DeepUNetHead     | ~7.7M      |
| **Total**        | **~8M**    |

Use `--lightweight` to cut all hidden dims to 16 (~500K total).

---

## Loss Function

```
L = MSE + 0.05 × grad_smooth + 0.10 × focal_hotspot + 0.01 × physics_residual
```

---

## Programmatic Usage

```python
from models.unigraphnet import UniGraphNet
from utils.graph import build_grid_edge_index
import torch

edge_index = build_grid_edge_index(60, 60)
model = UniGraphNet(
    edge_index  = edge_index,
    in_channels = 9,
    gcn_hidden  = 32,
    unet_hidden = 32,
    head_hidden = 32,
    H=60, W=60,
)

x    = torch.randn(4, 9, 60, 60)
pred = model(x)   # [4, 1, 60, 60]
print(model.parameter_summary())
```
