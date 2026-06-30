# inference/predict_pipeline.py - Run the trained model on any chip
"""
Quickly predict temperature maps for chips without waiting for full evaluation.

Usage:
    python inference/predict_pipeline.py --chip data/chips/chip_000
    python inference/predict_pipeline.py --chip data/chips/chip_000 --chip data/chips/chip_005

This script loads the trained model and runs inference on one or more chips,
then visualizes the predictions for quick inspection.
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt

from models.unigraphnet import UniGraphNet
from utils.graph import build_grid_edge_index

# ─── Config ───────────────────────────────────────────────
MODEL_PATH   = "models/unigraphnet_pipeline.pt"
HOTSPOT_THR  = 85.0          # °C
USE_KMAP     = True
IN_CHANNELS  = 9
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ──────────────────────────────────────────────────────────


def load_chip(chip_dir: str):
    power     = np.load(os.path.join(chip_dir, "power.npy")).astype(np.float32)
    power_norm = (power - power.min()) / (power.max() - power.min() + 1e-8)
    channels  = [power_norm[np.newaxis, ...]]

    if USE_KMAP:
        kpath = os.path.join(chip_dir, "k_map.npy")
        if os.path.exists(kpath):
            k      = np.load(kpath).astype(np.float32)
            k_norm = (k - k.min()) / (k.max() - k.min() + 1e-8)
            channels.append(k_norm[np.newaxis, ...])

    meta_path = os.path.join(chip_dir, "meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        t_min, t_max   = meta["temp_min"],    meta["temp_max"]
        ambient_val    = meta.get("ambient_temp", t_min)
    else:
        temp  = np.load(os.path.join(chip_dir, "temperature.npy"))
        t_min = float(temp.min()); t_max = float(temp.max())
        ambient_val = t_min

    H, W = power.shape

    zone_path = os.path.join(chip_dir, "zone_onehot.npy")
    if os.path.exists(zone_path):
        zone_oh = np.load(zone_path).astype(np.float32).transpose(2, 0, 1)
        channels.append(zone_oh)
    else:
        channels.append(np.zeros((6, H, W), dtype=np.float32))

    amb_norm = np.full((1, H, W), (ambient_val - 20.0) / 60.0, dtype=np.float32)
    channels.append(amb_norm)

    x = torch.tensor(np.concatenate(channels, axis=0), dtype=torch.float32).unsqueeze(0)
    return x, t_min, t_max, power


def predict(model, x, t_min, t_max):
    with torch.no_grad():
        pred_norm = model(x.to(DEVICE)).squeeze().cpu().numpy()
    pred_real = pred_norm * (t_max - t_min) + t_min
    hotspots  = (pred_real >= HOTSPOT_THR).astype(np.uint8)
    return pred_real, hotspots


def plot_chip(chip_dir, pred_real, hotspots, power, t_min, t_max):
    chip_name = os.path.basename(chip_dir)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(f"UniGraphNet Pipeline Inference – {chip_name}", fontsize=13)

    im0 = axes[0].imshow(power, cmap="hot", origin="lower")
    axes[0].set_title("Input: Power Density (W/cm²)")
    plt.colorbar(im0, ax=axes[0])

    im1 = axes[1].imshow(pred_real, cmap="inferno", origin="lower",
                          vmin=t_min, vmax=t_max)
    axes[1].set_title("Predicted Temperature (°C)\n[UniGraphNet: GCN + U-Net + DeepUNetHead]")
    plt.colorbar(im1, ax=axes[1])
    axes[1].contour(pred_real, levels=[HOTSPOT_THR], colors="cyan",
                    linewidths=1.5, linestyles="--")

    axes[2].imshow(hotspots, cmap="Reds", origin="lower", vmin=0, vmax=1)
    axes[2].set_title(f"Hotspot Map  (≥{HOTSPOT_THR}°C)  –  {hotspots.sum()} cells")

    for ax in axes:
        ax.set_xlabel("x"); ax.set_ylabel("y")

    plt.tight_layout()
    out_path = os.path.join(chip_dir, "predicted_heatmap_unigraphnet.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved → {out_path}  |  hotspot cells: {hotspots.sum()}")


def main():
    parser = argparse.ArgumentParser(
        description="UniGraphNet Pipeline Inference"
    )
    parser.add_argument("--chip", action="append", required=True,
                        help="Path to chip folder (can repeat for multiple chips)")
    parser.add_argument("--model",  default=MODEL_PATH)
    parser.add_argument("--hidden", type=int, default=32,
                        help="Hidden dim used during training (16 for lightweight)")
    args = parser.parse_args()

    edge_index = build_grid_edge_index(60, 60).to(DEVICE)

    first_x, _, _, _ = load_chip(args.chip[0])
    in_ch = first_x.shape[1]
    print(f"Detected input channels: {in_ch}")

    model = UniGraphNet(
        edge_index  = edge_index,
        in_channels = in_ch,
        gcn_hidden  = args.hidden,
        unet_hidden = args.hidden,
        head_hidden = args.hidden,
        H=60, W=60,
    ).to(DEVICE)

    model.load_state_dict(torch.load(args.model, map_location=DEVICE))
    model.eval()

    summary = model.parameter_summary()
    print(f"Loaded model  → {args.model}")
    print(f"Total params  : {summary['total_params']:,}  "
          f"(GCN={summary['gcn_params']:,}  "
          f"U-Net={summary['unet_params']:,}  "
          f"DeepUNetHead={summary['head_params']:,})")

    for chip_dir in args.chip:
        if not os.path.isdir(chip_dir):
            print(f"  [SKIP] Not a directory: {chip_dir}")
            continue
        x, t_min, t_max, power = load_chip(chip_dir)
        pred_real, hotspots    = predict(model, x, t_min, t_max)
        plot_chip(chip_dir, pred_real, hotspots, power, t_min, t_max)


if __name__ == "__main__":
    main()
