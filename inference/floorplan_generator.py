# floorplan_generator.py
"""
Technology-Informed 60×60 Chip Floorplan Generator
====================================================
Generates realistic chip layouts that mimic actual chip architecture:

  ✓ Rectangular macros only (real chips don't have diagonal blobs)
  ✓ Core tiles arranged in a grid with slight jitter
  ✓ Cache strips tightly attached to each core (shared L2/L3 pattern)
  ✓ Accelerators as clean detached rectangular blocks
  ✓ Memory as small scattered islands around the periphery
  ✓ Large interconnect sea between all blocks
  ✓ Strict no-overlap: every zone only written to free cells

Zone order (FIXED — must match training exactly):
  0: core  1: accelerator  2: cache  3: io_ring  4: memory  5: interconnect
"""

import numpy as np

ZONE_LIST = ["core", "accelerator", "cache", "io_ring", "memory", "interconnect"]
ZONE_IDX  = {z: i for i, z in enumerate(ZONE_LIST)}

ZONE_K = {
    "core":         1.00,
    "accelerator":  0.85,
    "cache":        1.20,
    "io_ring":      0.80,
    "memory":       0.90,
    "interconnect": 0.60,
}

GRID_H = 60
GRID_W = 60
FREE   = "interconnect"


# ─────────────────────────────────────────────────────────────────────────────
# Low-level helpers
# ─────────────────────────────────────────────────────────────────────────────

def _clip(r0, c0, r1, c1):
    """Clip rectangle to valid grid bounds (inside IO ring = rows/cols 2..57)."""
    return (max(2, int(r0)), max(2, int(c0)),
            min(GRID_H-2, int(r1)), min(GRID_W-2, int(c1)))


def _is_free(zone_map, r0, c0, r1, c1):
    """Return True only if every cell in the rectangle is FREE."""
    r0, c0, r1, c1 = _clip(r0, c0, r1, c1)
    if r1 <= r0 or c1 <= c0:
        return False
    return bool(np.all(zone_map[r0:r1, c0:c1] == FREE))


def _paint(zone_map, r0, c0, r1, c1, name, free_only=True):
    """Paint a rectangle. With free_only=True, only touches FREE cells."""
    r0, c0, r1, c1 = _clip(r0, c0, r1, c1)
    if r1 <= r0 or c1 <= c0:
        return
    if free_only:
        mask = zone_map[r0:r1, c0:c1] == FREE
        zone_map[r0:r1, c0:c1][mask] = name
    else:
        zone_map[r0:r1, c0:c1] = name


# ─────────────────────────────────────────────────────────────────────────────
# IO ring — painted absolutely, never overwritten
# ─────────────────────────────────────────────────────────────────────────────

def _place_io_ring(zone_map):
    zone_map[:2,  :]  = "io_ring"
    zone_map[-2:, :]  = "io_ring"
    zone_map[:,  :2]  = "io_ring"
    zone_map[:, -2:]  = "io_ring"


# ─────────────────────────────────────────────────────────────────────────────
# Memory islands — small scattered rectangles, placed before cores
# so cores+cache can overwrite them if they land there (memory is low priority)
# ─────────────────────────────────────────────────────────────────────────────

def _place_memory_islands(zone_map, rng, n_islands):
    """
    Scatter small rectangular memory islands across the chip.
    Placed first so they occupy peripheral/empty space naturally.
    """
    placed = 0
    tries  = 0
    while placed < n_islands and tries < n_islands * 25:
        tries += 1
        h  = int(rng.integers(3, 8))
        w  = int(rng.integers(5, 11))
        r0 = int(rng.integers(3, GRID_H - h - 3))
        c0 = int(rng.integers(3, GRID_W - w - 3))
        r1, c1 = r0 + h, c0 + w
        if _is_free(zone_map, r0, c0, r1, c1):
            _paint(zone_map, r0, c0, r1, c1, "memory", free_only=False)
            placed += 1


# ─────────────────────────────────────────────────────────────────────────────
# Core tile placement — rectangular, tiled grid with jitter
# ─────────────────────────────────────────────────────────────────────────────

def _place_core_tile(zone_map, rng, cy, cx, h, w, max_tries=20):
    """
    Place one core tile of size h×w centred near (cy, cx).
    Tries with small jitter until a free spot is found.
    Returns bounding box (r0, c0, r1, c1) or None.
    """
    for attempt in range(max_tries):
        # Jitter decreases as attempts grow so late tries land closer to target
        jitter = max(1, 5 - attempt)
        jr = int(rng.integers(-jitter, jitter + 1))
        jc = int(rng.integers(-jitter, jitter + 1))
        r0 = int(np.clip(cy + jr - h // 2, 3, GRID_H - h - 3))
        c0 = int(np.clip(cx + jc - w // 2, 3, GRID_W - w - 3))
        r1, c1 = r0 + h, c0 + w
        if _is_free(zone_map, r0, c0, r1, c1):
            _paint(zone_map, r0, c0, r1, c1, "core", free_only=False)
            return r0, c0, r1, c1
    return None


def _attach_cache(zone_map, rng, r0, c0, r1, c1):
    """
    Attach one cache strip tightly to one side of a core rectangle.
    Strip only touches FREE cells — never overlaps the core.
    """
    thickness = int(rng.integers(2, 6))
    side = rng.choice(["top", "bot", "left", "right"])
    if side == "top":
        _paint(zone_map, r0 - thickness, c0, r0, c1, "cache")
    elif side == "bot":
        _paint(zone_map, r1, c0, r1 + thickness, c1, "cache")
    elif side == "left":
        _paint(zone_map, r0, c0 - thickness, r1, c0, "cache")
    else:
        _paint(zone_map, r0, c1, r1, c1 + thickness, "cache")


# ─────────────────────────────────────────────────────────────────────────────
# Accelerator placement — clean rectangular blocks, detached from cores
# ─────────────────────────────────────────────────────────────────────────────

def _place_accelerators(zone_map, rng, n_accels):
    """
    Place rectangular accelerator blocks in free space.
    Slightly larger than cores to reflect GPU-style high-TDP blocks.
    """
    placed = 0
    tries  = 0
    while placed < n_accels and tries < n_accels * 30:
        tries += 1
        h  = int(rng.integers(6, 13))
        w  = int(rng.integers(6, 13))
        r0 = int(rng.integers(3, GRID_H - h - 3))
        c0 = int(rng.integers(3, GRID_W - w - 3))
        r1, c1 = r0 + h, c0 + w
        # Require a 1-cell gap from any existing non-free zone
        r0g, c0g, r1g, c1g = r0 - 1, c0 - 1, r1 + 1, c1 + 1
        if _is_free(zone_map,
                    max(2, r0g), max(2, c0g),
                    min(GRID_H-2, r1g), min(GRID_W-2, c1g)):
            _paint(zone_map, r0, c0, r1, c1, "accelerator", free_only=False)
            placed += 1


# ─────────────────────────────────────────────────────────────────────────────
# Main floorplan builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_floorplan(rng, num_cores, num_accelerators, memory_level):
    """
    Single unified builder that always produces a realistic chip-like layout:
    - Tiled core grid with slight jitter
    - Per-core cache strip
    - Detached accelerator blocks
    - Scattered memory islands
    - Large interconnect sea

    The layout parameters scale with user specs so more cores = denser
    core area, more memory = more islands, etc. — but the rectangular
    macro style is constant.
    """
    zone_map = np.full((GRID_H, GRID_W), FREE, dtype=object)
    _place_io_ring(zone_map)

    # ── Memory islands first (low priority, periphery) ────────────────────────
    n_mem = {"low": 2, "medium": 4, "high": 7}.get(memory_level, 4)
    _place_memory_islands(zone_map, rng, n_mem)

    # ── Core tiles on a grid ──────────────────────────────────────────────────
    n_cores = int(np.clip(num_cores, 1, 8))

    # Tile size: fewer cores → each tile is larger (fewer bigger tiles)
    core_h = int(rng.integers(
        max(5, 12 - n_cores),
        max(7, 16 - n_cores)
    ))
    core_w = int(rng.integers(
        max(5, 12 - n_cores),
        max(7, 16 - n_cores)
    ))

    # Grid layout
    cols_per_row = 1 if n_cores == 1 else (2 if n_cores <= 4 else 3)
    rows_needed  = int(np.ceil(n_cores / cols_per_row))

    # Spacing between tile centres — spread them across the inner grid
    inner_h = GRID_H - 6    # rows 3..56
    inner_w = GRID_W - 6    # cols 3..56
    step_y  = inner_h // (rows_needed + 1)
    step_x  = inner_w // (cols_per_row + 1)

    # Clamp step so tiles don't pile up
    step_y = max(step_y, core_h + 3)
    step_x = max(step_x, core_w + 3)

    core_rects = []
    for i in range(n_cores):
        row = i // cols_per_row
        col = i %  cols_per_row
        cy  = 3 + (row + 1) * step_y
        cx  = 3 + (col + 1) * step_x
        result = _place_core_tile(zone_map, rng, cy, cx, core_h, core_w)
        if result:
            core_rects.append(result)
            # Attach cache strip to each placed core
            _attach_cache(zone_map, rng, *result)

    # ── Accelerators ──────────────────────────────────────────────────────────
    _place_accelerators(zone_map, rng, num_accelerators)

    return zone_map, core_rects


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def generate_floorplan(
    num_cores:        int = 4,
    num_accelerators: int = 2,
    memory_level:     str = "medium",
    seed:             int = 42,
):
    """
    Generate a clean, realistic 60×60 chip floorplan.

    Returns
    -------
    zone_onehot : np.ndarray [6, 60, 60] float32  – one-hot per zone class
    zone_map    : np.ndarray [60, 60] object       – string zone labels
    k_map       : np.ndarray [60, 60] float32      – raw conductivity
    style       : str  – always "tiled_cores" (one consistent style)
    """
    rng      = np.random.default_rng(seed)
    zone_map, _ = _build_floorplan(rng, num_cores, num_accelerators, memory_level)

    # k_map from zone names
    k_map = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    for name, k_val in ZONE_K.items():
        k_map[zone_map == name] = k_val

    # One-hot [6, 60, 60] — order MUST match ZONE_LIST
    zone_onehot = np.zeros((6, GRID_H, GRID_W), dtype=np.float32)
    for i, name in enumerate(ZONE_LIST):
        zone_onehot[i] = (zone_map == name).astype(np.float32)

    # Guarantee: every cell belongs to exactly one zone
    assert np.all(zone_onehot.sum(axis=0) == 1.0), "Zone overlap detected!"

    return zone_onehot, zone_map, k_map, "tiled_cores"