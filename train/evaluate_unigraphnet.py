# train/evaluate_unigraphnet.py - Evaluate trained thermal prediction model
"""
Test the model on held-out data and compute metrics.

We evaluate:
  - MSE, MAE: how close predictions are to true temps
  - R² score: goodness of fit
  - Correlation: how well trends are captured
  - Hotspot detection: can we find cells above 85°C?
  - Visualization: plot predictions vs ground truth

Run:
    python -m train.evaluate_unigraphnet              # Evaluate on test set
    python -m train.evaluate_unigraphnet --ood        # Test generalization
    python -m train.evaluate_unigraphnet --lightweight # Evaluate smaller model
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from torch.utils.data import DataLoader, random_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr

from datasets.chip_dataset import ChipDataset
from models.unigraphnet import UniGraphNet
from utils.graph import build_grid_edge_index

# ─── Config ───────────────────────────────────────────────────────────────────
DATA_DIR    = "data/chips"
MODEL_PATH  = "models/unigraphnet_pipeline.pt"
SAVE_DIR    = "predictions_unigraphnet"
TOLERANCES  = [2.0, 5.0, 10.0]
USE_KMAP    = True
USE_ZONE    = True
USE_AMBIENT = True
HOTSPOT_THR = 85.0
VIS_SAMPLES = 3
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ZONE_LIST   = ["core", "accelerator", "cache", "io_ring", "memory", "interconnect"]
# ──────────────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(description="UniGraphNet Pipeline Evaluation")
    p.add_argument("--ood",         action="store_true")
    p.add_argument("--lightweight", action="store_true")
    p.add_argument("--no_zone",     action="store_true")
    p.add_argument("--no_ambient",  action="store_true")
    return p.parse_args()


def get_chip_meta(test_ds, test_ds_idx):
    if hasattr(test_ds, "dataset"):
        real_idx  = test_ds.indices[test_ds_idx]
        chip_name = test_ds.dataset.chips[real_idx]
        root      = test_ds.dataset.root_dir
    else:
        chip_name = test_ds.chips[test_ds_idx]
        root      = test_ds.root_dir
    chip_path = os.path.join(root, chip_name)
    zone_map  = np.load(os.path.join(chip_path, "zone_map.npy"), allow_pickle=True)
    with open(os.path.join(chip_path, "meta.json")) as f:
        meta = json.load(f)
    return zone_map, meta


def main():
    args = parse_args()
    data_dir   = "data/chips_ood" if args.ood else DATA_DIR
    model_path = MODEL_PATH.replace(".pt", "_lightweight.pt") \
                 if args.lightweight else MODEL_PATH
    save_dir   = SAVE_DIR + ("_ood" if args.ood else "")
    os.makedirs(save_dir, exist_ok=True)

    print(f"Device  : {DEVICE}")
    print(f"Data    : {data_dir}")
    print(f"Pipeline: GCN → U-Net → DeepUNetHead  (UniGraphNet)")

    dataset = ChipDataset(data_dir,
                          use_kmap    = USE_KMAP,
                          use_zone    = USE_ZONE    and not args.no_zone,
                          use_ambient = USE_AMBIENT and not args.no_ambient)
    in_channels = dataset.in_channels

    if args.ood:
        test_ds = dataset
    else:
        train_size = max(1, int(0.8 * len(dataset)))
        test_size  = len(dataset) - train_size
        _, test_ds = random_split(dataset, [train_size, test_size],
                                  generator=torch.Generator().manual_seed(42))

    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    print(f"Test set: {len(test_ds)} chip(s)  |  input channels: {in_channels}")

    if len(test_ds) == 0:
        print("\n  ⚠  No test chips. Run data_generator.py first.")
        sys.exit(0)

    hidden     = 16 if args.lightweight else 32
    edge_index = build_grid_edge_index(60, 60).to(DEVICE)

    model = UniGraphNet(
        edge_index  = edge_index,
        in_channels = in_channels,
        gcn_hidden  = hidden,
        unet_hidden = hidden,
        head_hidden = hidden,
        H=60, W=60,
    ).to(DEVICE)

    if not os.path.exists(model_path):
        print(f"\n  ⚠  Model not found: '{model_path}'. Train first.")
        sys.exit(1)

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    summary = model.parameter_summary()
    label   = "lightweight" if args.lightweight else "full"
    print(f"\nModel parameter summary ({label}):")
    print(f"  Stage 1 – GCN          : {summary['gcn_params']:>10,}")
    print(f"  Stage 2 – U-Net        : {summary['unet_params']:>10,}")
    print(f"  Stage 3 – DeepUNetHead : {summary['head_params']:>10,}")
    print(f"  Total                  : {summary['total_params']:>10,}")
    print(f"\nLoaded model → {model_path}")

    all_preds, all_truths = [], []
    accuracy_counts       = {tol: 0 for tol in TOLERANCES}
    hotspot_tp = hotspot_fp = hotspot_fn = hotspot_tn = 0
    total_pixels = 0

    zone_mae_sum   = {z: 0.0 for z in ZONE_LIST}
    zone_pix_count = {z: 0   for z in ZONE_LIST}
    fp_tp  = {}; fp_fn = {}; fp_fp_d = {}
    grad_smooth_vals = []
    power_temp_corr  = []

    with torch.no_grad():
        for idx, (power, temp_norm, temp_min, temp_max) in enumerate(test_loader):
            power = power.to(DEVICE)

            pred_norm = model(power).squeeze(0).squeeze(0).cpu().numpy()
            temp_norm = temp_norm.squeeze(0).numpy()
            t_min, t_max = float(temp_min), float(temp_max)

            pred_real = pred_norm * (t_max - t_min) + t_min
            temp_real = temp_norm * (t_max - t_min) + t_min

            np.save(os.path.join(save_dir, f"pred_{idx}.npy"), pred_real)
            plt.imsave(os.path.join(save_dir, f"pred_{idx}.png"), pred_real, cmap="hot")

            p_flat = pred_real.flatten()
            t_flat = temp_real.flatten()
            all_preds.append(p_flat); all_truths.append(t_flat)

            for tol in TOLERANCES:
                accuracy_counts[tol] += int(np.sum(np.abs(p_flat - t_flat) <= tol))
            total_pixels += len(p_flat)

            pred_hs = pred_real >= HOTSPOT_THR
            true_hs = temp_real >= HOTSPOT_THR
            hotspot_tp += int(( pred_hs &  true_hs).sum())
            hotspot_fp += int(( pred_hs & ~true_hs).sum())
            hotspot_fn += int((~pred_hs &  true_hs).sum())
            hotspot_tn += int((~pred_hs & ~true_hs).sum())

            try:
                zone_map, meta = get_chip_meta(test_ds, idx)
                fp_style = meta.get("floorplan_style", "unknown")
                for z in ZONE_LIST:
                    mask = (zone_map == z)
                    if mask.any():
                        zone_mae_sum[z]   += np.abs(pred_real[mask] - temp_real[mask]).mean()
                        zone_pix_count[z] += 1

                tp     = int(( pred_hs &  true_hs).sum())
                fp_val = int(( pred_hs & ~true_hs).sum())
                fn     = int((~pred_hs &  true_hs).sum())
                fp_tp[fp_style]   = fp_tp.get(fp_style, 0)   + tp
                fp_fn[fp_style]   = fp_fn.get(fp_style, 0)   + fn
                fp_fp_d[fp_style] = fp_fp_d.get(fp_style, 0) + fp_val
            except Exception:
                pass

            dy = np.diff(pred_real, axis=0); dx = np.diff(pred_real, axis=1)
            grad_smooth_vals.append((np.abs(dy).mean() + np.abs(dx).mean()) / 2)

            power_np = power.squeeze(0)[0].cpu().numpy()
            corr, _ = pearsonr(power_np.flatten(), temp_real.flatten())
            power_temp_corr.append(corr)

            if idx < VIS_SAMPLES:
                err = pred_real - temp_real; abserr = np.abs(err)
                fig = plt.figure(figsize=(18, 5))
                fig.suptitle(
                    f"UniGraphNet Pipeline  –  Test sample #{idx}\n"
                    f"MAE={abserr.mean():.2f}°C  "
                    f"RMSE={np.sqrt((err**2).mean()):.2f}°C  "
                    f"R²={r2_score(t_flat, p_flat):.3f}",
                    fontsize=11
                )
                gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.35)

                ax0 = fig.add_subplot(gs[0])
                im0 = ax0.imshow(temp_real, cmap="hot", origin="upper",
                                 vmin=t_min, vmax=t_max)
                ax0.contour(true_hs.astype(float), levels=[0.5], colors="cyan",
                            linewidths=1.2, linestyles="--")
                ax0.set_title("Ground Truth (°C)")
                plt.colorbar(im0, ax=ax0, fraction=0.046)

                ax1 = fig.add_subplot(gs[1])
                im1 = ax1.imshow(pred_real, cmap="hot", origin="upper",
                                 vmin=t_min, vmax=t_max)
                ax1.contour(pred_hs.astype(float), levels=[0.5], colors="cyan",
                            linewidths=1.2, linestyles="--")
                ax1.set_title("UniGraphNet Predicted (°C)")
                plt.colorbar(im1, ax=ax1, fraction=0.046)

                ax2 = fig.add_subplot(gs[2])
                im2 = ax2.imshow(abserr, cmap="viridis", origin="upper")
                ax2.set_title("Absolute Error (°C)")
                plt.colorbar(im2, ax=ax2, fraction=0.046)

                ax3 = fig.add_subplot(gs[3])
                ax3.scatter(t_flat, p_flat, s=1, alpha=0.15, c="steelblue")
                lims = [min(t_flat.min(), p_flat.min()),
                        max(t_flat.max(), p_flat.max())]
                ax3.plot(lims, lims, "r--", lw=1, label="ideal")
                ax3.set_xlabel("True temp (°C)")
                ax3.set_ylabel("Pred temp (°C)")
                ax3.set_title("True vs Predicted")
                ax3.legend(fontsize=8)

                for ax in [ax0, ax1, ax2]:
                    ax.set_xlabel("x"); ax.set_ylabel("y")

                plt.tight_layout()
                out_fig = os.path.join(save_dir, f"vis_{idx}.png")
                plt.savefig(out_fig, dpi=150, bbox_inches="tight")
                plt.close()
                print(f"  Saved visualisation → {out_fig}")

    all_preds  = np.concatenate(all_preds)
    all_truths = np.concatenate(all_truths)

    mse  = mean_squared_error(all_truths, all_preds)
    rmse = float(np.sqrt(mse))
    mae  = mean_absolute_error(all_truths, all_preds)
    r2   = r2_score(all_truths, all_preds)

    prec    = hotspot_tp / (hotspot_tp + hotspot_fp + 1e-9)
    rec     = hotspot_tp / (hotspot_tp + hotspot_fn + 1e-9)
    f1      = 2 * prec * rec / (prec + rec + 1e-9)
    pix_acc = (hotspot_tp + hotspot_tn) / total_pixels * 100

    sep = "=" * 65
    print(f"\n{sep}")
    print("  UNIGRAPHNET PIPELINE  –  EVALUATION RESULTS")
    print(sep)
    print(f"  Test chips              : {len(test_ds)}")
    print(f"  OOD mode                : {args.ood}")
    print(f"\n  Regression Metrics (denormalised °C):")
    print(f"    MSE                   : {mse:.4f}  °C²")
    print(f"    RMSE                  : {rmse:.4f}  °C")
    print(f"    MAE                   : {mae:.4f}  °C")
    print(f"    R² Score              : {r2:.4f}")

    print(f"\n  Tolerance Accuracy:")
    for tol in TOLERANCES:
        pct = accuracy_counts[tol] / total_pixels * 100
        bar = "█" * int(pct / 2)
        print(f"    ±{tol:4.1f}°C  {pct:6.2f}%  {bar}")

    print(f"\n  Hotspot Classification (≥{HOTSPOT_THR}°C):")
    print(f"    True hotspot pixels   : {hotspot_tp + hotspot_fn:,}")
    print(f"    Predicted hotspot px  : {hotspot_tp + hotspot_fp:,}")
    print(f"    Precision             : {prec:.4f}")
    print(f"    Recall                : {rec:.4f}")
    print(f"    F1 Score              : {f1:.4f}")
    print(f"    Pixel Accuracy        : {pix_acc:.2f}%")

    print(f"\n  Per-Zone MAE (°C):")
    for z in ZONE_LIST:
        n = zone_pix_count[z]
        if n > 0:
            z_mae = zone_mae_sum[z] / n
            bar   = "█" * int(z_mae * 5)
            print(f"    {z:<14}  {z_mae:.3f}°C  {bar}")

    print(f"\n  Per-Floorplan Hotspot F1:")
    for fp_style in sorted(fp_tp.keys()):
        tp   = fp_tp[fp_style]; fn = fp_fn[fp_style]; fp_d = fp_fp_d[fp_style]
        p    = tp / (tp + fp_d + 1e-9)
        r    = tp / (tp + fn + 1e-9)
        f    = 2 * p * r / (p + r + 1e-9)
        print(f"    {fp_style:<14}  F1={f:.3f}  P={p:.3f}  R={r:.3f}")

    print(f"\n  Physical Consistency:")
    print(f"    Avg gradient smoothness : {np.mean(grad_smooth_vals):.4f}  (lower = smoother)")
    print(f"    Avg power-temp Pearson r: {np.mean(power_temp_corr):.4f}  (higher = more physical)")

    print(f"\n  Predictions saved → {save_dir}/")
    print(sep)

    def _f(x): return round(float(x), 4)
    def _fp_f1(fp):
        tp = fp_tp[fp]; fn = fp_fn[fp]; fp_d = fp_fp_d[fp]
        p  = tp / (tp + fp_d + 1e-9)
        r  = tp / (tp + fn  + 1e-9)
        return _f(2 * p * r / (p + r + 1e-9))

    summary_dict = dict(
        model        = "UniGraphNet (GCN + U-Net + DeepUNetHead)",
        test_chips   = len(test_ds),
        ood          = bool(args.ood),
        mse=_f(mse), rmse=_f(rmse), mae=_f(mae), r2=_f(r2),
        tol_accuracy = {str(t): _f(accuracy_counts[t] / total_pixels * 100)
                        for t in TOLERANCES},
        hotspot      = dict(precision=_f(prec), recall=_f(rec),
                            f1=_f(f1), pixel_acc=_f(pix_acc)),
        per_zone_mae = {z: _f(zone_mae_sum[z] / zone_pix_count[z])
                        if zone_pix_count[z] > 0 else None
                        for z in ZONE_LIST},
        per_floorplan_f1 = {fp: _fp_f1(fp) for fp in fp_tp},
        physics      = dict(
            avg_gradient_smoothness   = _f(np.mean(grad_smooth_vals)),
            avg_power_temp_pearson_r  = _f(np.mean(power_temp_corr)),
        ),
        params = {k: int(v) for k, v in model.parameter_summary().items()},
    )
    metrics_path = os.path.join(save_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(summary_dict, f, indent=2)
    print(f"  Metrics saved → {metrics_path}")


if __name__ == "__main__":
    main()
