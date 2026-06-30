# train/train_unigraphnet.py - Training the UniGraphNet model
"""
Train the three-stage thermal prediction pipeline.

What we're optimizing for:
  1. Prediction accuracy: minimize the difference between predicted and true temps
  2. Spatial smoothness: nearby cells should have similar temps (gradient penalty)
  3. Hotspot detection: cells near 85°C are particularly important for chip design
  4. Physics consistency: the Laplacian of temperature should match power density

All these objectives are combined into a single loss function that balances them.

Run:
    python -m train.train_unigraphnet              # Train with defaults
    python -m train.train_unigraphnet --lightweight  # Smaller model
    python -m train.train_unigraphnet --epochs 50 --batch 8
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from datasets.chip_dataset import ChipDataset
from models.unigraphnet import UniGraphNet
from utils.graph import build_grid_edge_index

# Training configuration
DATA_DIR        = "data/chips"
MODEL_PATH      = "models/unigraphnet_pipeline.pt"
BATCH_SIZE      = 4                # Process 4 chips at a time
EPOCHS          = 100              # Train for 100 passes through the data
LR              = 3e-4             # Learning rate
WEIGHT_DECAY    = 1e-4             # L2 regularization strength
GRAD_SMOOTH_W   = 0.05             # Weight for spatial smoothness penalty
HOTSPOT_LOSS_W  = 0.10             # Weight for hotspot detection accuracy
PHYS_LOSS_W     = 0.01             # Weight for physics constraint
HOTSPOT_THRESH  = 85.0             # Temperature threshold in Celsius
USE_KMAP        = True              # Include thermal conductivity map as input
USE_ZONE        = True              # Include zone labels as input
USE_AMBIENT     = True              # Include ambient temperature as input
GCN_HIDDEN      = 32                # Hidden dimension for GCN layers
UNET_HIDDEN     = 32                # Hidden dimension for U-Net layers
HEAD_HIDDEN     = 32                # Hidden dimension for the regression head
MIN_CHIPS_WARN  = 20                # Warn if training set is too small
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Spatial smoothness loss: penalize large temperature jumps between neighbors
# Heat doesn't typically change drastically from one cell to the next,
# so we encourage smooth transitions.
def gradient_loss(pred: torch.Tensor) -> torch.Tensor:
    dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]  # vertical differences
    dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]  # horizontal differences
    return dx.abs().mean() + dy.abs().mean()


# Hotspot loss: care more about predicting temps near critical thresholds
# This uses a sigmoid to gradually increase the weight for hotter regions.
# Why? Because missing a 85°C hotspot is worse than being off by 1° in cool areas.
def focal_hotspot_loss(pred: torch.Tensor, target: torch.Tensor,
                       thresh_norm: float = 0.6) -> torch.Tensor:
    weight = 1.0 + 4.0 * torch.sigmoid(10.0 * (target - thresh_norm))
    return (weight * (pred.squeeze(1) - target) ** 2).mean()


# Physics constraint: enforce the heat diffusion equation
# In steady state: Laplacian(T) ∝ Power Density
# This regularizer makes the model learn physically plausible temperatures.
def physics_residual_loss(pred: torch.Tensor,
                          power_ch: torch.Tensor) -> torch.Tensor:
    T   = pred
    # Compute discrete Laplacian (sum of neighbors - 4*center)
    lap = (T[:, :, 2:,  1:-1] + T[:, :, :-2, 1:-1] +
           T[:, :, 1:-1, 2:]  + T[:, :, 1:-1, :-2] -
           4 * T[:, :, 1:-1, 1:-1])
    P_inner = power_ch[:, :, 1:-1, 1:-1]
    return F.mse_loss(lap, -P_inner * 0.1)  # Penalize deviation from physics


def combined_loss(pred, target, power_input,
                  grad_w=GRAD_SMOOTH_W,
                  hotspot_w=HOTSPOT_LOSS_W,
                  phys_w=PHYS_LOSS_W):
    mse   = F.mse_loss(pred.squeeze(1), target)
    grad  = gradient_loss(pred)
    focal = focal_hotspot_loss(pred, target)
    phys  = physics_residual_loss(pred, power_input[:, :1, :, :])
    return mse + grad_w * grad + hotspot_w * focal + phys_w * phys


# ── Augmentation ──────────────────────────────────────────────────────────────

def augment(power: torch.Tensor, temp: torch.Tensor):
    k = torch.randint(0, 4, (1,)).item()
    if k > 0:
        power = torch.rot90(power, k, dims=[2, 3])
        temp  = torch.rot90(temp,  k, dims=[1, 2])
    if torch.rand(1).item() > 0.5:
        power = torch.flip(power, dims=[3])
        temp  = torch.flip(temp,  dims=[2])
    if torch.rand(1).item() > 0.5:
        power = torch.flip(power, dims=[2])
        temp  = torch.flip(temp,  dims=[1])
    return power, temp


# ── Argument parsing ──────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="UniGraphNet Pipeline Training")
    p.add_argument("--lightweight", action="store_true",
                   help="Use smaller hidden dims (gcn=16, unet=16, head=16)")
    p.add_argument("--no_zone",    action="store_true")
    p.add_argument("--no_ambient", action="store_true")
    p.add_argument("--epochs",     type=int, default=EPOCHS)
    p.add_argument("--batch",      type=int, default=BATCH_SIZE)
    p.add_argument("--lr",         type=float, default=LR)
    return p.parse_args()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    print(f"Device : {DEVICE}")
    print(f"Pipeline: GCN → U-Net → DeepUNetHead  (UniGraphNet)")

    dataset = ChipDataset(
        DATA_DIR,
        use_kmap    = USE_KMAP,
        use_zone    = USE_ZONE    and not args.no_zone,
        use_ambient = USE_AMBIENT and not args.no_ambient,
    )
    in_channels = dataset.in_channels
    n_chips     = len(dataset)
    print(f"Dataset : {n_chips} chips  |  input channels: {in_channels}")

    if n_chips < MIN_CHIPS_WARN:
        print(f"\n  ⚠  Only {n_chips} chips found. "
              f"Run: python data_generator.py --chips 100\n")

    train_size   = max(1, int(0.8 * n_chips))
    test_size    = n_chips - train_size
    train_ds, _  = random_split(dataset, [train_size, test_size],
                                 generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=min(args.batch, train_size),
                              shuffle=True, num_workers=0)

    hidden = 16 if args.lightweight else 32
    edge_index = build_grid_edge_index(60, 60).to(DEVICE)

    model = UniGraphNet(
        edge_index  = edge_index,
        in_channels = in_channels,
        gcn_hidden  = hidden,
        unet_hidden = hidden,
        head_hidden = hidden,
        H=60, W=60,
    ).to(DEVICE)

    summary = model.parameter_summary()
    label   = "lightweight" if args.lightweight else "full"
    print(f"\nModel parameter summary ({label}):")
    print(f"  Stage 1 – GCN          : {summary['gcn_params']:>10,}")
    print(f"  Stage 2 – U-Net        : {summary['unet_params']:>10,}")
    print(f"  Stage 3 – DeepUNetHead : {summary['head_params']:>10,}")
    print(f"  ─────────────────────────────────────")
    print(f"  Total                  : {summary['total_params']:>10,}")

    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=25, T_mult=2, eta_min=1e-6
    )

    model_path = MODEL_PATH.replace(".pt", "_lightweight.pt") \
                 if args.lightweight else MODEL_PATH
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    print(f"\nTraining for {args.epochs} epochs  "
          f"(batch={min(args.batch, train_size)}, "
          f"loss=MSE+grad+focal_hotspot+physics)...")

    best_loss  = float("inf")
    log_epochs = set(range(1, args.epochs + 1, 5)) | {1, args.epochs}

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = total_mae = 0.0

        for power, temp, temp_min, temp_max in train_loader:
            power = power.to(DEVICE)
            temp  = temp.to(DEVICE)
            power, temp = augment(power, temp)

            pred = model(power)
            loss = combined_loss(pred, temp, power)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            with torch.no_grad():
                scale   = (temp_max - temp_min).to(DEVICE).view(-1, 1, 1)
                bias    = temp_min.to(DEVICE).view(-1, 1, 1)
                p_real  = pred.squeeze(1) * scale + bias
                t_real  = temp            * scale + bias
                total_mae += (p_real - t_real).abs().mean().item()

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        avg_mae  = total_mae  / len(train_loader)

        saved = ""
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), model_path)
            saved = "  ← saved"

        if epoch in log_epochs:
            print(f"  Epoch {epoch:4d}/{args.epochs}  "
                  f"Loss: {avg_loss:.6f}  "
                  f"MAE: {avg_mae:.2f}°C  "
                  f"LR: {scheduler.get_last_lr()[0]:.2e}"
                  f"{saved}")

    print(f"\nTraining complete.")
    print(f"  Best loss : {best_loss:.6f}")
    print(f"  Model     → {model_path}")


if __name__ == "__main__":
    main()
