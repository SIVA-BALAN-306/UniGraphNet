# inference_pipeline.py
"""
UniGraphNet Thermal Hotspot Inference Pipeline
================================================
Interactive end-to-end pipeline. Just run:

    python inference_pipeline.py

The script will:
  1. Ask you for chip specifications interactively.
  2. Generate a realistic 60×60 floorplan (zone map).
  3. Show a floorplan preview and ask to approve or regenerate.
  4. Generate conductivity (k_map) and power density maps.
  5. Build the 9-channel input tensor and run UniGraphNet.
  6. Save and display the full 5-panel thermal analysis.

If no model checkpoint is found it runs in DEMO mode (simulated temperature
via the Jacobi heat diffusion solver from data_generator.py) so the
visualization still looks realistic.
"""

import os
import sys
import numpy as np

# ── Project path setup ────────────────────────────────────────────────────────
_THIS_DIR     = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.normpath(
    os.path.join(_THIS_DIR, "..", "ThermalProject_UniGraphNet",
                 "ThermalProject_UniGraphNet")
)
if os.path.isdir(_PROJECT_ROOT):
    sys.path.insert(0, _PROJECT_ROOT)

# ── Local pipeline modules ────────────────────────────────────────────────────
from floorplan_generator import generate_floorplan, ZONE_LIST
from power_generator     import generate_power_map, generate_kmap, generate_ambient_channel
from visualizer          import plot_full_analysis, plot_floorplan, print_summary

# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_MODEL_PATH = os.path.join(_PROJECT_ROOT, "models", "unigraphnet_pipeline.pt")
IN_CHANNELS        = 9
GRID_H, GRID_W     = 60, 60


# ═════════════════════════════════════════════════════════════════════════════
#  Interactive spec collection
# ═════════════════════════════════════════════════════════════════════════════

def _ask_int(prompt, default, lo=None, hi=None):
    while True:
        raw = input(f"  {prompt} [{default}]: ").strip()
        val = int(raw) if raw else default
        if lo is not None and val < lo: print(f"    ✗ Must be ≥ {lo}"); continue
        if hi is not None and val > hi: print(f"    ✗ Must be ≤ {hi}"); continue
        return val

def _ask_float(prompt, default, lo=None, hi=None):
    while True:
        raw = input(f"  {prompt} [{default}]: ").strip()
        val = float(raw) if raw else default
        if lo is not None and val < lo: print(f"    ✗ Must be ≥ {lo}"); continue
        if hi is not None and val > hi: print(f"    ✗ Must be ≤ {hi}"); continue
        return val

def _ask_choice(prompt, default, choices):
    while True:
        opts = " / ".join(choices)
        raw  = input(f"  {prompt} ({opts}) [{default}]: ").strip().lower()
        val  = raw if raw else default
        if val in choices:
            return val
        print(f"    ✗ Choose one of: {opts}")

def _ask_yes(prompt):
    raw = input(f"  {prompt} [Y/n]: ").strip().lower()
    return raw in ("", "y", "yes")


def collect_specs() -> dict:
    print()
    print("╔══════════════════════════════════════════════════════╗")
    print("║   UniGraphNet  ·  Thermal Hotspot Prediction          ║")
    print("║   Technology-Informed Chip Generator                  ║")
    print("╚══════════════════════════════════════════════════════╝")
    print("\n  Enter chip specifications (press Enter to use defaults):\n")

    specs = dict(
        num_cores        = _ask_int  ("Number of CPU cores",              4,   lo=1, hi=8),
        num_accelerators = _ask_int  ("Number of accelerators",            2,   lo=0, hi=6),
        memory_level     = _ask_choice("Memory level",                    "medium",
                                       ["low", "medium", "high"]),
        workload         = _ask_float ("Workload intensity  (0.0 – 1.0)", 0.7, lo=0.0, hi=1.0),
        voltage_scale    = _ask_float ("Voltage scaling factor (0.8–1.2)",1.0, lo=0.5, hi=1.5),
        ambient_temp     = _ask_float ("Ambient temperature (°C)",        45.0, lo=20.0, hi=80.0),
    )
    print()
    return specs


# ═════════════════════════════════════════════════════════════════════════════
#  Tensor builder
# ═════════════════════════════════════════════════════════════════════════════

def build_input_tensor(specs: dict, seed: int):
    """
    Build the 9-channel [9, 60, 60] float32 input array.

    Channel layout (must match training exactly):
      0   : power density       (per-sample min-max normalized)
      1   : k_map conductivity  (per-sample min-max normalized)
      2–7 : zone one-hot        (6 channels)
      8   : ambient temperature (normalized over 20–80 °C)
    """
    zone_onehot, zone_map, k_map_raw, style = generate_floorplan(
        num_cores        = specs["num_cores"],
        num_accelerators = specs["num_accelerators"],
        memory_level     = specs["memory_level"],
        seed             = seed,
    )

    k_norm     = generate_kmap(k_map_raw)
    power_norm, power_raw = generate_power_map(
        zone_map      = zone_map,
        workload      = specs["workload"],
        voltage_scale = specs["voltage_scale"],
        seed          = seed,
    )
    amb_ch = generate_ambient_channel(specs["ambient_temp"])

    channels = np.concatenate([
        power_norm[np.newaxis],   # ch 0
        k_norm[np.newaxis],       # ch 1
        zone_onehot,              # ch 2–7
        amb_ch,                   # ch 8
    ], axis=0)                    # → [9, 60, 60]

    assert channels.shape == (9, GRID_H, GRID_W), \
        f"Tensor shape error: {channels.shape}"

    return channels, zone_onehot, zone_map, k_map_raw, k_norm, power_norm, power_raw, style


# ═════════════════════════════════════════════════════════════════════════════
#  Inference backends
# ═════════════════════════════════════════════════════════════════════════════

def _infer_model(channels, model_path, specs):
    """Run the trained UniGraphNet model."""
    import torch
    from model_loader import load_model, run_inference

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  [Model] Device : {device}")

    model  = load_model(model_path, in_channels=IN_CHANNELS, device=device)
    tensor = torch.tensor(channels[np.newaxis], dtype=torch.float32)

    t_min  = specs["ambient_temp"]
    t_max  = t_min + 80.0 * specs["workload"] * (specs["voltage_scale"] ** 2)
    pred_temp, hotspot_mask = run_inference(
        model, tensor, t_min, t_max, device, hotspot_percentile=95.0
    )
    return pred_temp, hotspot_mask


def _infer_jacobi(channels, zone_map, specs):
    """
    Demo inference via Jacobi heat diffusion solver —
    identical algorithm to data_generator.py's solve_temperature().
    Produces realistic-looking temperature maps without a trained model.
    """
    from scipy.ndimage import gaussian_filter

    print("  [Demo] Running Jacobi diffusion solver (no model checkpoint) …")

    k_map_raw = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    K_VALS    = {"core":1.00,"accelerator":0.85,"cache":1.20,
                 "io_ring":0.80,"memory":0.90,"interconnect":0.60}
    for name, k in K_VALS.items():
        k_map_raw[zone_map == name] = k

    power_raw = channels[0] * 130.0   # de-normalize to W/cm² scale

    H, W      = GRID_H, GRID_W
    ambient   = float(specs["ambient_temp"])
    n_iter    = 200

    k_min, k_max = k_map_raw.min(), k_map_raw.max()
    k = 0.5 + (k_map_raw - k_min) / (k_max - k_min + 1e-9)

    target_rise = 75.0 * specs["workload"] * (specs["voltage_scale"] ** 2)
    S = (power_raw / (power_raw.max() + 1e-9)) * target_rise / n_iter
    T = np.full((H, W), ambient, dtype=np.float64)

    for _ in range(n_iter):
        Tn = T[0:-2, 1:-1];  Ts = T[2:,   1:-1]
        Tw = T[1:-1, 0:-2];  Te = T[1:-1, 2:]
        kc = k[1:-1, 1:-1]
        kn = 0.5*(kc + k[0:-2, 1:-1]);  ks = 0.5*(kc + k[2:,   1:-1])
        kw = 0.5*(kc + k[1:-1, 0:-2]);  ke = 0.5*(kc + k[1:-1, 2:])
        denom = kn + ks + kw + ke
        T_new          = T.copy()
        T_new[1:-1, 1:-1] = (kn*Tn + ks*Ts + kw*Tw + ke*Te) / denom + S[1:-1, 1:-1]
        T_new[0,:]         = T_new[-1,:] = T_new[:,0] = T_new[:,-1] = ambient
        T = T_new

    pred_temp    = T.astype(np.float32)
    threshold    = np.percentile(pred_temp, 95)
    hotspot_mask = (pred_temp >= threshold).astype(np.uint8)
    return pred_temp, hotspot_mask


# ═════════════════════════════════════════════════════════════════════════════
#  Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ── Step 1: Collect specs ─────────────────────────────────────────────────
    specs = collect_specs()

    # ── Step 2–4: Generate floorplan (with approve / regenerate loop) ─────────
    seed = 42
    while True:
        print(f"  Generating floorplan  (seed={seed}) …")
        (channels, zone_onehot, zone_map,
         k_map_raw, k_norm, power_norm, power_raw, style) = build_input_tensor(specs, seed)

        print(f"  Floorplan style : {style}")

        # Preview floorplan
        preview_path = os.path.join(_THIS_DIR, "_floorplan_preview.png")
        fig_fp = plot_floorplan(zone_onehot,
                                title=f"Chip Floorplan Preview  [{style}]  (seed={seed})")
        fig_fp.savefig(preview_path, dpi=120, bbox_inches="tight", facecolor="#0F1117")
        plt.close(fig_fp)
        print(f"  Floorplan preview saved → {preview_path}")
        print()

        if _ask_yes("Approve this floorplan?"):
            break
        seed = int(input("  Enter new seed (or press Enter for seed+1): ").strip() or seed + 1)
        seed = int(seed)

    # ── Steps 5–6: Inference ──────────────────────────────────────────────────
    print()
    model_path = input(
        f"  Model checkpoint path\n  [{DEFAULT_MODEL_PATH}]: "
    ).strip() or DEFAULT_MODEL_PATH

    use_demo = not os.path.exists(model_path)
    if use_demo and model_path != DEFAULT_MODEL_PATH:
        print(f"  ✗ Checkpoint not found: {model_path}")
    if use_demo:
        print("  ➜  Using Jacobi diffusion demo (no checkpoint).")

    print()
    if not use_demo:
        try:
            pred_temp, hotspot_mask = _infer_model(channels, model_path, specs)
        except Exception as e:
            print(f"  ✗ Model inference failed: {e}")
            print("  ➜  Falling back to Jacobi diffusion demo.")
            pred_temp, hotspot_mask = _infer_jacobi(channels, zone_map, specs)
    else:
        pred_temp, hotspot_mask = _infer_jacobi(channels, zone_map, specs)

    # ── Step 7: Visualize ─────────────────────────────────────────────────────
    out_name  = input("  Output filename [thermal_output.png]: ").strip() or "thermal_output.png"
    out_path  = os.path.join(_THIS_DIR, out_name)

    print()
    print("  Generating 5-panel thermal analysis …")
    fig = plot_full_analysis(
        zone_onehot  = zone_onehot,
        k_norm       = k_norm,
        power_norm   = power_norm,
        power_raw    = power_raw,
        pred_temp    = pred_temp,
        hotspot_mask = hotspot_mask,
        chip_specs   = specs,
        style        = style,
        save_path    = out_path,
    )
    plt.close(fig)

    print_summary(pred_temp, hotspot_mask, chip_specs=specs)
    print(f"\n  ✓ Done!  Output → {out_path}\n")


if __name__ == "__main__":
    main()