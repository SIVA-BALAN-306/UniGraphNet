"""
Synthetic thermal chip data generator.

Creates realistic chip floorplans and simulates heat diffusion across them.
Each "chip" is a 60x60 grid where we place CPU cores, GPUs, caches, and other
components. Then we solve the heat diffusion equation to get temperature maps.

Features:
  - Multi-zone floorplans (cores, accelerators, cache, etc.)
  - Physics-informed steady-state heat diffusion (Jacobi method)
  - Random power profiles and ambient temperatures to increase diversity
  - Out-of-distribution (OOD) flag for testing generalization
  - Per-chip metadata with zone labels for analysis

Each generated chip contains:
  power.npy       - Power consumption map (60x60)
  temperature.npy - Ground truth temperature map (60x60)
  k_map.npy       - Thermal conductivity map (60x60)
  zone_map.npy    - Zone labels (which cells belong to which component)
  zone_onehot.npy - One-hot encoded zones (useful for the neural network)
  meta.json       - Metadata (zone names, ambient temp, etc.)

Usage:
    python data_generator.py              # Generate 100 chips
    python data_generator.py --chips 500  # Generate 500 chips
    python data_generator.py --chips 50 --ood  # Out-of-distribution data
"""

import argparse
import numpy as np
import os
import json
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import gaussian_filter
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────
CFG = dict(
    grid_h          = 60,
    grid_w          = 60,
    n_chips         = 100,
    ambient_T       = 45.0,
    ambient_var     = 8.0,
    max_power       = 130.0,
    diffusion_iter  = 200,
    hotspot_thresh  = 85.0,
    seed            = 42,
    output_dir      = Path("data/chips"),
)

ZONES = {
    "core"        : (1.00, 1.00),
    "accelerator" : (0.85, 1.15),
    "cache"       : (1.20, 0.55),
    "io_ring"     : (0.80, 0.35),
    "memory"      : (0.90, 0.20),
    "interconnect": (0.60, 0.08),
}
ZONE_LIST = list(ZONES.keys())
N_ZONES   = len(ZONE_LIST)

OOD_CFG_DELTA = dict(
    ambient_T   = 60.0,
    ambient_var = 12.0,
    max_power   = 160.0,
)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _fill(zone_map, k_map, r0, c0, r1, c1, name, H, W):
    r0, r1 = max(0, int(r0)), min(H, int(r1))
    c0, c1 = max(0, int(c0)), min(W, int(c1))
    if r1 <= r0 or c1 <= c0:
        return
    zone_map[r0:r1, c0:c1] = name
    k_map   [r0:r1, c0:c1] = ZONES[name][0]


def _fill_mask(zone_map, k_map, mask, name):
    zone_map[mask] = name
    k_map   [mask] = ZONES[name][0]


def _rotated_rect_mask(H, W, cy, cx, h, w, angle_deg):
    yr, xr = np.ogrid[:H, :W]
    theta  = np.radians(angle_deg)
    dy = (yr - cy) * np.cos(theta) + (xr - cx) * np.sin(theta)
    dx = -(yr - cy) * np.sin(theta) + (xr - cx) * np.cos(theta)
    return (np.abs(dy) <= h / 2) & (np.abs(dx) <= w / 2)


def _l_shape_mask(H, W, r0, c0, h, w, arm_h, arm_w):
    mask = np.zeros((H, W), dtype=bool)
    r1, c1 = min(H, r0+h), min(W, c0+w)
    mask[r0:r1, c0:c1] = True
    mask[r1:min(H, r1+arm_h), c0:min(W, c0+arm_w)] = True
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# 1. Floorplan generators
# ─────────────────────────────────────────────────────────────────────────────

def floorplan_single_core(H, W, rng):
    """Classic single-core layout (same as v2)."""
    zone_map = np.full((H, W), "interconnect", dtype=object)
    k_map    = np.ones((H, W), dtype=np.float32) * ZONES["interconnect"][0]

    for args in [(0,0,H,2),(0,W-2,H,W),(0,2,2,W-2),(H-2,2,H,W-2)]:
        _fill(zone_map, k_map, *args, "io_ring", H, W)

    cy = int(rng.integers(H//4, 3*H//4))
    cx = int(rng.integers(W//4, 3*W//4))
    ch = int(rng.integers(H//6, H//4))
    cw = int(rng.integers(W//6, W//4))
    r0 = max(2, cy-ch//2); r1 = min(H-2, r0+ch)
    c0 = max(2, cx-cw//2); c1 = min(W-2, c0+cw)
    _fill(zone_map, k_map, r0, c0, r1, c1, "core", H, W)

    for _ in range(int(rng.integers(1, 4))):
        side = rng.choice(["top","bot","left","right"])
        bh, bw = int(rng.integers(4,10)), int(rng.integers(4,10))
        if side == "top":
            br0 = max(2,r0-bh); bc0 = int(rng.integers(c0, max(c0+1,c1-bw)))
            _fill(zone_map, k_map, br0, bc0, br0+bh, bc0+bw, "cache", H, W)
        elif side == "bot":
            br0 = min(H-2,r1); bc0 = int(rng.integers(c0, max(c0+1,c1-bw)))
            _fill(zone_map, k_map, br0, bc0, br0+bh, bc0+bw, "cache", H, W)
        elif side == "left":
            bc0 = max(2,c0-bw); br0 = int(rng.integers(r0, max(r0+1,r1-bh)))
            _fill(zone_map, k_map, br0, bc0, br0+bh, bc0+bw, "cache", H, W)
        else:
            bc0 = min(W-2,c1); br0 = int(rng.integers(r0, max(r0+1,r1-bh)))
            _fill(zone_map, k_map, br0, bc0, br0+bh, bc0+bw, "cache", H, W)

    for _ in range(int(rng.integers(2,5))):
        mr0 = int(rng.integers(2,H-8)); mc0 = int(rng.integers(2,W-8))
        mh = int(rng.integers(4,9)); mw = int(rng.integers(6,12))
        if zone_map[mr0, mc0] == "interconnect":
            _fill(zone_map, k_map, mr0, mc0, mr0+mh, mc0+mw, "memory", H, W)

    return zone_map, k_map, "single_core"


def floorplan_multi_core(H, W, rng):
    """NEW: 2–4 CPU cores + optional accelerator block."""
    zone_map = np.full((H, W), "interconnect", dtype=object)
    k_map    = np.ones((H, W), dtype=np.float32) * ZONES["interconnect"][0]

    for args in [(0,0,H,2),(0,W-2,H,W),(0,2,2,W-2),(H-2,2,H,W-2)]:
        _fill(zone_map, k_map, *args, "io_ring", H, W)

    n_cores = int(rng.integers(2, 5))
    core_h  = int(rng.integers(7, 13))
    core_w  = int(rng.integers(7, 13))
    cols_per_row = 2 if n_cores <= 2 else int(np.ceil(np.sqrt(n_cores)))
    rows_needed  = int(np.ceil(n_cores / cols_per_row))
    spacing_y    = (H - 4) // (rows_needed + 1)
    spacing_x    = (W - 4) // (cols_per_row + 1)

    for i in range(n_cores):
        row = i // cols_per_row
        col = i  % cols_per_row
        cy  = 2 + (row+1)*spacing_y + int(rng.integers(-3,4))
        cx  = 2 + (col+1)*spacing_x + int(rng.integers(-3,4))
        r0  = max(2, cy-core_h//2); r1 = min(H-2, r0+core_h)
        c0  = max(2, cx-core_w//2); c1 = min(W-2, c0+core_w)
        _fill(zone_map, k_map, r0, c0, r1, c1, "core", H, W)
        if rng.random() > 0.3:
            ch, cw = int(rng.integers(3,8)), int(rng.integers(3,8))
            _fill(zone_map, k_map, r0, max(2,c0-cw), r1, max(2,c0), "cache", H, W)

    if rng.random() > 0.4:
        ah = int(rng.integers(8,16)); aw = int(rng.integers(8,16))
        ar0 = int(rng.integers(2,H-ah-2)); ac0 = int(rng.integers(2,W-aw-2))
        _fill(zone_map, k_map, ar0, ac0, ar0+ah, ac0+aw, "accelerator", H, W)

    for _ in range(int(rng.integers(2,5))):
        mr0 = int(rng.integers(2,H-8)); mc0 = int(rng.integers(2,W-8))
        mh = int(rng.integers(3,8)); mw = int(rng.integers(5,12))
        if zone_map[mr0, mc0] == "interconnect":
            _fill(zone_map, k_map, mr0, mc0, mr0+mh, mc0+mw, "memory", H, W)

    return zone_map, k_map, "multi_core"


def floorplan_irregular(H, W, rng):
    """NEW: Irregular zone shapes – rotated rects, L-shapes, blobs."""
    zone_map = np.full((H, W), "interconnect", dtype=object)
    k_map    = np.ones((H, W), dtype=np.float32) * ZONES["interconnect"][0]
    yr, xr   = np.ogrid[:H, :W]

    for args in [(0,0,H,2),(0,W-2,H,W),(0,2,2,W-2),(H-2,2,H,W-2)]:
        _fill(zone_map, k_map, *args, "io_ring", H, W)

    cy = int(rng.integers(H//4, 3*H//4))
    cx = int(rng.integers(W//4, 3*W//4))
    angle = float(rng.uniform(-30, 30))
    ch = float(rng.integers(8,16)); cw = float(rng.integers(8,16))
    core_mask = _rotated_rect_mask(H, W, cy, cx, ch, cw, angle)
    core_mask[0:2,:] = core_mask[-2:,:] = core_mask[:,0:2] = core_mask[:,-2:] = False
    _fill_mask(zone_map, k_map, core_mask, "core")

    for _ in range(int(rng.integers(1,3))):
        r0c = max(2, cy-5); c0c = max(2, cx-3)
        lh = int(rng.integers(5,10)); lw = int(rng.integers(5,10))
        ah = int(rng.integers(3,6));  aw = int(rng.integers(3,6))
        lmask = _l_shape_mask(H, W, r0c, c0c, lh, lw, ah, aw)
        lmask[0:2,:] = lmask[-2:,:] = lmask[:,0:2] = lmask[:,-2:] = False
        lmask &= (zone_map == "interconnect")
        _fill_mask(zone_map, k_map, lmask, "cache")

    if rng.random() > 0.5:
        ay = int(rng.integers(5,H-5)); ax = int(rng.integers(5,W-5))
        blob = np.zeros((H, W))
        for _ in range(3):
            dy = int(rng.integers(-5,6)); dx = int(rng.integers(-5,6))
            sig = float(rng.uniform(2,5))
            blob += np.exp(-((yr-ay-dy)**2 + (xr-ax-dx)**2) / (2*sig**2))
        acc_mask = (blob > 0.5) & (zone_map == "interconnect")
        acc_mask[0:2,:] = acc_mask[-2:,:] = acc_mask[:,0:2] = acc_mask[:,-2:] = False
        _fill_mask(zone_map, k_map, acc_mask, "accelerator")

    for _ in range(int(rng.integers(2,4))):
        angle2 = float(rng.uniform(-20,20))
        my = int(rng.integers(5,H-5)); mx = int(rng.integers(5,W-5))
        mh = float(rng.integers(4,9));  mw = float(rng.integers(6,12))
        mmask = _rotated_rect_mask(H, W, my, mx, mh, mw, angle2)
        mmask &= (zone_map == "interconnect")
        mmask[0:2,:] = mmask[-2:,:] = mmask[:,0:2] = mmask[:,-2:] = False
        _fill_mask(zone_map, k_map, mmask, "memory")

    return zone_map, k_map, "irregular"


def assign_floorplan(H, W, rng):
    style = rng.choice(["single_core","multi_core","irregular"], p=[0.30,0.40,0.30])
    if style == "single_core":
        return floorplan_single_core(H, W, rng)
    elif style == "multi_core":
        return floorplan_multi_core(H, W, rng)
    else:
        return floorplan_irregular(H, W, rng)


# ─────────────────────────────────────────────────────────────────────────────
# 2. One-hot zone encoding
# ─────────────────────────────────────────────────────────────────────────────

def zone_to_onehot(zone_map, H, W):
    out = np.zeros((H, W, N_ZONES), dtype=np.uint8)
    for i, name in enumerate(ZONE_LIST):
        out[:,:,i] = (zone_map == name).astype(np.uint8)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. Spatially-correlated noise
# ─────────────────────────────────────────────────────────────────────────────

def perlin_noise(H, W, scale, rng):
    noise = np.zeros((H, W))
    amp = 1.0
    for octave in range(4):
        raw   = rng.standard_normal((H, W))
        sigma = max(1.0, scale / (2**octave))
        noise += amp * gaussian_filter(raw, sigma=sigma)
        amp  *= 0.5
    noise -= noise.mean()
    std = noise.std()
    if std > 1e-9:
        noise /= std
    return noise


# ─────────────────────────────────────────────────────────────────────────────
# 4. Power density map
# ─────────────────────────────────────────────────────────────────────────────

def generate_power_map(zone_map, k_map, H, W, rng, max_power):
    P          = np.zeros((H, W))
    proc_noise = perlin_noise(H, W, scale=8.0, rng=rng)
    yr, xc    = np.ogrid[:H, :W]

    for name, (rel_k, pscale) in ZONES.items():
        mask = (zone_map == name)
        if not mask.any():
            continue
        base   = max_power * pscale
        spread = base * 0.25
        rows, cols = np.where(mask)
        n_bumps = max(1, len(rows) // 40)
        if name == "accelerator":
            n_bumps = max(2, len(rows) // 20)

        for _ in range(n_bumps):
            idx  = int(rng.integers(len(rows)))
            cr, cc = rows[idx], cols[idx]
            sig  = float(rng.uniform(1.5, 4.5))
            amp  = float(rng.uniform(base - spread, base + spread))
            bump = amp * np.exp(-((yr-cr)**2 + (xc-cc)**2) / (2*sig**2))
            P   += bump * mask

    P = np.clip(P * (1 + 0.05*proc_noise), 0, max_power)
    return P


# ─────────────────────────────────────────────────────────────────────────────
# 5. Heat diffusion solver (Jacobi)
# ─────────────────────────────────────────────────────────────────────────────

def solve_temperature(P, k_map, H, W, ambient, n_iter):
    k_min, k_max = k_map.min(), k_map.max()
    k = 0.5 + (k_map - k_min) / (k_max - k_min + 1e-9)
    target_rise = 75.0
    S = (P / (P.max() + 1e-9)) * target_rise / n_iter
    T = np.full((H, W), float(ambient))

    for _ in range(n_iter):
        Tn = T[0:-2,1:-1]; Ts = T[2:,1:-1]
        Tw = T[1:-1,0:-2]; Te = T[1:-1,2:]
        kc = k[1:-1,1:-1]
        kn = 0.5*(kc + k[0:-2,1:-1]); ks = 0.5*(kc + k[2:,1:-1])
        kw = 0.5*(kc + k[1:-1,0:-2]); ke = 0.5*(kc + k[1:-1,2:])
        denom = kn + ks + kw + ke
        T_int = (kn*Tn + ks*Ts + kw*Tw + ke*Te) / denom + S[1:-1,1:-1]
        T_new = T.copy()
        T_new[1:-1,1:-1] = T_int
        T_new[0,:] = T_new[-1,:] = T_new[:,0] = T_new[:,-1] = ambient
        T = T_new

    return T


# ─────────────────────────────────────────────────────────────────────────────
# 6. Generate and save single chip
# ─────────────────────────────────────────────────────────────────────────────

def generate_and_save_chip(chip_id, rng, cfg):
    H, W    = cfg["grid_h"], cfg["grid_w"]
    ambient = cfg["ambient_T"] + float(rng.uniform(-cfg["ambient_var"], cfg["ambient_var"]))

    zone_map, k_map, fp_style = assign_floorplan(H, W, rng)
    P       = generate_power_map(zone_map, k_map, H, W, rng, cfg["max_power"])
    T       = solve_temperature(P, k_map, H, W, ambient, cfg["diffusion_iter"])
    zone_oh = zone_to_onehot(zone_map, H, W)

    chip_dir = cfg["output_dir"] / f"chip_{chip_id:03d}"
    chip_dir.mkdir(parents=True, exist_ok=True)

    np.save(chip_dir / "power.npy",       P.astype(np.float32))
    np.save(chip_dir / "temperature.npy", T.astype(np.float32))
    np.save(chip_dir / "zone_map.npy",    zone_map)
    np.save(chip_dir / "k_map.npy",       k_map.astype(np.float32))
    np.save(chip_dir / "zone_onehot.npy", zone_oh)

    with open(chip_dir / "meta.json", "w") as f:
        json.dump({
            "ambient_temp"    : round(float(ambient), 2),
            "hotspot_cells"   : int((T >= cfg["hotspot_thresh"]).sum()),
            "temp_min"        : round(float(T.min()), 4),
            "temp_max"        : round(float(T.max()), 4),
            "floorplan_style" : fp_style,
            "max_power_cfg"   : cfg["max_power"],
        }, f)

    return P, T, zone_map, k_map


# ─────────────────────────────────────────────────────────────────────────────
# 7. Visualise
# ─────────────────────────────────────────────────────────────────────────────

def visualise_chip(chip_id, rng, cfg, save_path):
    P, T, zone_map, _ = generate_and_save_chip(chip_id, rng, cfg)
    zone_idx = np.vectorize(lambda z: ZONE_LIST.index(z))(zone_map)

    cmap = plt.cm.get_cmap("tab10", N_ZONES)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(f"Enhanced Thermal Data v3 – Chip #{chip_id}", fontsize=13)

    axes[0].imshow(zone_idx, cmap=cmap, origin="lower", vmin=0, vmax=N_ZONES-1)
    axes[0].set_title("Floorplan / Zone Map")
    patches = [mpatches.Patch(color=cmap(i/N_ZONES), label=z)
               for i, z in enumerate(ZONE_LIST)]
    axes[0].legend(handles=patches, loc="upper right", fontsize=7)

    im1 = axes[1].imshow(P, cmap="hot", origin="lower")
    plt.colorbar(im1, ax=axes[1], label="W/cm²")
    axes[1].set_title("Power Density Map")

    im2 = axes[2].imshow(T, cmap="inferno", origin="lower",
                          vmin=cfg["ambient_T"]-5, vmax=cfg["ambient_T"]+80)
    plt.colorbar(im2, ax=axes[2], label="°C")
    axes[2].contour(T, levels=[cfg["hotspot_thresh"]], colors="cyan",
                    linewidths=1.5, linestyles="--")
    axes[2].set_title(f"Temperature Map  (cyan ≥ {cfg['hotspot_thresh']}°C)")

    for ax in axes:
        ax.set_xlabel("x (cell)"); ax.set_ylabel("y (cell)")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved visualisation → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Thermal Hotspot Data Generator v3")
    parser.add_argument("--chips", type=int, default=CFG["n_chips"])
    parser.add_argument("--ood",   action="store_true",
                        help="OOD mode: extreme power + ambient for generalisation testing")
    parser.add_argument("--seed",  type=int, default=CFG["seed"])
    args = parser.parse_args()

    cfg = {**CFG, "n_chips": args.chips, "seed": args.seed}
    if args.ood:
        cfg.update(OOD_CFG_DELTA)
        cfg["output_dir"] = Path("data/chips_ood")
        print("OOD mode: higher ambient + extreme power densities")
    cfg["output_dir"] = Path(cfg["output_dir"])
    cfg["output_dir"].mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg["seed"])

    print("Generating sample visualisations...")
    vis_dir = Path("data"); vis_dir.mkdir(exist_ok=True)
    suffix = "_ood" if args.ood else ""
    visualise_chip(0, np.random.default_rng(cfg["seed"]),     cfg, vis_dir / f"sample_chip_0{suffix}.png")
    visualise_chip(7, np.random.default_rng(cfg["seed"] + 7), cfg, vis_dir / f"sample_chip_7{suffix}.png")

    print(f"\nGenerating {cfg['n_chips']} chip samples ({cfg['grid_h']}×{cfg['grid_w']})...")
    t0 = time.time()
    stats = {"hotspot_total": 0, "temp_max_overall": -999, "fp_counts": {}}

    for chip_id in range(cfg["n_chips"]):
        P, T, zone_map, _ = generate_and_save_chip(chip_id, rng, cfg)
        stats["hotspot_total"] += int((T >= cfg["hotspot_thresh"]).sum())
        if T.max() > stats["temp_max_overall"]:
            stats["temp_max_overall"] = float(T.max())

        meta_p = cfg["output_dir"] / f"chip_{chip_id:03d}" / "meta.json"
        with open(meta_p) as f:
            fp = json.load(f).get("floorplan_style", "single_core")
        stats["fp_counts"][fp] = stats["fp_counts"].get(fp, 0) + 1

        if (chip_id + 1) % 20 == 0:
            print(f"  [{chip_id+1}/{cfg['n_chips']}]  {time.time()-t0:.1f}s")

    total_cells = cfg["n_chips"] * cfg["grid_h"] * cfg["grid_w"]
    hotspot_pct = stats["hotspot_total"] / total_cells * 100
    print(f"\nDone in {time.time()-t0:.1f}s")
    print(f"Chips saved      : {cfg['n_chips']:,} → {cfg['output_dir']}")
    print(f"Total cells      : {total_cells:,}")
    print(f"Hotspot cells    : {stats['hotspot_total']:,}  ({hotspot_pct:.2f}%)")
    print(f"Max temperature  : {stats['temp_max_overall']:.2f}°C")
    print(f"Floorplan mix    : {stats['fp_counts']}")


if __name__ == "__main__":
    main()
