# power_generator.py
"""
Power Density & Conductivity Map Generator
===========================================
Directly ported from data_generator.py:

  Power map:
  - Zone-based Gaussian power bumps (same n_bumps, amp, sigma logic)
  - Perlin-like octave noise overlay (same 4-octave smoothed Gaussian)
  - Final clip + per-sample min-max normalization

  Conductivity map:
  - Directly from zone names (no randomization)
  - Per-sample min-max normalization

  Ambient channel:
  - Constant map, normalized over 20–80 °C (same as chip_dataset.py)
"""

import numpy as np
from scipy.ndimage import gaussian_filter

ZONE_LIST = ["core", "accelerator", "cache", "io_ring", "memory", "interconnect"]

# (k, power_scale) per zone — identical to ZONES dict in data_generator.py
ZONES = {
    "core":        (1.00, 1.00),
    "accelerator": (0.85, 1.15),
    "cache":       (1.20, 0.55),
    "io_ring":     (0.80, 0.35),
    "memory":      (0.90, 0.20),
    "interconnect":(0.60, 0.08),
}

MAX_POWER = 130.0   # W/cm² — same as training data


# ─────────────────────────────────────────────────────────────────────────────
# Perlin-like noise  (exact copy from data_generator.py)
# ─────────────────────────────────────────────────────────────────────────────

def _perlin_noise(H, W, scale, rng):
    """4-octave smoothed Gaussian noise — same as data_generator.py."""
    noise = np.zeros((H, W))
    amp   = 1.0
    for octave in range(4):
        raw   = rng.standard_normal((H, W))
        sigma = max(1.0, scale / (2 ** octave))
        noise += amp * gaussian_filter(raw, sigma=sigma)
        amp   *= 0.5
    noise -= noise.mean()
    std = noise.std()
    if std > 1e-9:
        noise /= std
    return noise


# ─────────────────────────────────────────────────────────────────────────────
# Power density map  (exact logic from data_generator.py)
# ─────────────────────────────────────────────────────────────────────────────

def generate_power_map(
    zone_map:      np.ndarray,   # [60, 60] object – string zone labels
    workload:      float = 0.7,
    voltage_scale: float = 1.0,
    seed:          int   = 42,
) -> tuple:
    """
    Generate a spatially-realistic power density map using:
      - Zone-based Gaussian bumps (same as training data_generator.py)
      - Perlin-like octave noise overlay
      - Workload and voltage scaling (power ∝ workload × V²)

    Returns
    -------
    power_norm : np.ndarray [60, 60] float32 – per-sample min-max normalized
    power_raw  : np.ndarray [60, 60] float32 – raw W/cm² values (for display)
    """
    rng    = np.random.default_rng(seed)
    H, W   = zone_map.shape
    P      = np.zeros((H, W), dtype=np.float64)
    yr, xc = np.ogrid[:H, :W]

    # Effective max power after workload + voltage scaling
    eff_max = MAX_POWER * workload * (voltage_scale ** 2)

    proc_noise = _perlin_noise(H, W, scale=8.0, rng=rng)

    for name, (_, pscale) in ZONES.items():
        mask = (zone_map == name)
        if not mask.any():
            continue

        base   = eff_max * pscale
        spread = base * 0.25
        rows, cols = np.where(mask)

        # Number of Gaussian bumps — more for accelerators (exactly as original)
        n_bumps = max(1, len(rows) // 40)
        if name == "accelerator":
            n_bumps = max(2, len(rows) // 20)

        for _ in range(n_bumps):
            idx  = int(rng.integers(len(rows)))
            cr, cc = rows[idx], cols[idx]
            sig  = float(rng.uniform(1.5, 4.5))
            amp  = float(rng.uniform(base - spread, base + spread))
            bump = amp * np.exp(-((yr - cr)**2 + (xc - cc)**2) / (2 * sig**2))
            P   += bump * mask

    # Overlay process noise (same 5% weight as data_generator.py)
    P = np.clip(P * (1.0 + 0.05 * proc_noise), 0, MAX_POWER)

    power_raw  = P.astype(np.float32)
    power_norm = ((P - P.min()) / (P.max() - P.min() + 1e-8)).astype(np.float32)
    return power_norm, power_raw


# ─────────────────────────────────────────────────────────────────────────────
# Conductivity map
# ─────────────────────────────────────────────────────────────────────────────

def generate_kmap(k_map_raw: np.ndarray) -> np.ndarray:
    """
    Per-sample min-max normalize the raw conductivity map.
    Input k_map_raw already has zone-correct values from floorplan_generator.
    """
    k = k_map_raw.astype(np.float32)
    return ((k - k.min()) / (k.max() - k.min() + 1e-8)).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Ambient channel
# ─────────────────────────────────────────────────────────────────────────────

def generate_ambient_channel(ambient_temp: float, H: int = 60, W: int = 60) -> np.ndarray:
    """
    Build the ambient temperature broadcast channel.
    Normalized over 20–80 °C — matches chip_dataset.py exactly.

    Returns np.ndarray [1, H, W] float32.
    """
    amb_norm = float(np.clip((ambient_temp - 20.0) / 60.0, 0.0, 1.0))
    return np.full((1, H, W), amb_norm, dtype=np.float32)