# visualizer.py
"""
Hackathon-Ready Thermal Visualization Module
=============================================
5-panel dark-theme figure:
  ① Zone Floorplan  – color-coded zone map with legend
  ② Conductivity    – k_map heatmap (plasma)
  ③ Power Density   – raw W/cm² heatmap (hot)
  ④ Temperature     – predicted °C (inferno) with hotspot contour
  ⑤ Hotspot Mask    – top-5% cells highlighted with zone boundary overlay
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, BoundaryNorm

ZONE_LIST = ["core", "accelerator", "cache", "io_ring", "memory", "interconnect"]

ZONE_COLORS = {
    "core":         "#E63946",
    "accelerator":  "#F4A261",
    "cache":        "#2A9D8F",
    "io_ring":      "#264653",
    "memory":       "#A8DADC",
    "interconnect": "#E9C46A",
}
ZONE_COLOR_LIST = [ZONE_COLORS[z] for z in ZONE_LIST]

BG = "#0F1117"
PANEL_BG = "#161b22"


def _zone_cmap():
    cmap = ListedColormap(ZONE_COLOR_LIST)
    norm = BoundaryNorm(boundaries=np.arange(-0.5, 6.5, 1), ncolors=6)
    return cmap, norm


def _zone_legend():
    return [mpatches.Patch(color=ZONE_COLORS[z],
                           label=z.replace("_", " ").title())
            for z in ZONE_LIST]


def _style_ax(ax):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors="#aaaaaa", labelsize=8)
    ax.xaxis.label.set_color("#aaaaaa")
    ax.yaxis.label.set_color("#aaaaaa")
    ax.title.set_color("white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")


def _cbar(im, ax, label):
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.ax.tick_params(colors="#aaaaaa", labelsize=7)
    cb.set_label(label, color="#aaaaaa", fontsize=8)
    return cb


# ─────────────────────────────────────────────────────────────────────────────
# Standalone floorplan preview
# ─────────────────────────────────────────────────────────────────────────────

def plot_floorplan(zone_onehot: np.ndarray, title: str = "Chip Floorplan") -> plt.Figure:
    zone_label = np.argmax(zone_onehot, axis=0)
    cmap, norm = _zone_cmap()

    fig, ax = plt.subplots(figsize=(6, 6), facecolor=BG)
    _style_ax(ax)

    ax.imshow(zone_label, cmap=cmap, norm=norm, origin="lower", interpolation="nearest")
    ax.set_title(title, fontweight="bold", fontsize=11, color="white")
    ax.set_xlabel("Column");  ax.set_ylabel("Row")

    leg = ax.legend(handles=_zone_legend(), loc="upper right",
                    fontsize=7, framealpha=0.85, ncol=2)
    leg.get_frame().set_facecolor("#1c1c2e")
    for t in leg.get_texts():
        t.set_color("white")

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Full 5-panel analysis
# ─────────────────────────────────────────────────────────────────────────────

def plot_full_analysis(
    zone_onehot:  np.ndarray,
    k_norm:       np.ndarray,
    power_norm:   np.ndarray,
    power_raw:    np.ndarray,
    pred_temp:    np.ndarray,
    hotspot_mask: np.ndarray,
    chip_specs:   dict = None,
    style:        str  = "",
    save_path:    str  = None,
) -> plt.Figure:
    """
    Create the complete 5-panel thermal analysis figure.

    Parameters
    ----------
    zone_onehot  : [6, 60, 60] one-hot zone map
    k_norm       : [60, 60] normalized conductivity
    power_norm   : [60, 60] normalized power (for tensor)
    power_raw    : [60, 60] raw power W/cm² (for display label)
    pred_temp    : [60, 60] predicted temperature °C
    hotspot_mask : [60, 60] uint8 hotspot mask
    chip_specs   : dict of user specs (for suptitle)
    style        : floorplan style string
    save_path    : save figure here if provided
    """
    zone_label  = np.argmax(zone_onehot, axis=0)
    cmap_z, nz  = _zone_cmap()

    fig, axes = plt.subplots(1, 5, figsize=(24, 5.5), facecolor=BG)
    for ax in axes:
        _style_ax(ax)

    # ── ① Zone Floorplan ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.imshow(zone_label, cmap=cmap_z, norm=nz, origin="lower", interpolation="nearest")
    ax.set_title(f"① Zone Floorplan\n[{style}]", fontweight="bold")
    ax.set_xlabel("Column");  ax.set_ylabel("Row")
    leg = ax.legend(handles=_zone_legend(), loc="upper right",
                    fontsize=6.5, framealpha=0.85, ncol=2)
    leg.get_frame().set_facecolor("#1c1c2e")
    for t in leg.get_texts():
        t.set_color("white")

    # ── ② Conductivity ────────────────────────────────────────────────────────
    ax = axes[1]
    im2 = ax.imshow(k_norm, cmap="plasma", origin="lower", vmin=0, vmax=1)
    ax.set_title("② Conductivity  (k-map)", fontweight="bold")
    ax.set_xlabel("Column");  ax.set_ylabel("Row")
    _cbar(im2, ax, "Normalised k")

    # ── ③ Power Density ───────────────────────────────────────────────────────
    ax = axes[2]
    # Show raw W/cm² values for meaningful axis label
    im3 = ax.imshow(power_raw, cmap="hot", origin="lower")
    ax.set_title("③ Power Density", fontweight="bold")
    ax.set_xlabel("Column");  ax.set_ylabel("Row")
    _cbar(im3, ax, "W/cm²")

    # ── ④ Predicted Temperature ───────────────────────────────────────────────
    ax = axes[3]
    t_lo = pred_temp.min();  t_hi = pred_temp.max()
    im4  = ax.imshow(pred_temp, cmap="inferno", origin="lower", vmin=t_lo, vmax=t_hi)
    ax.set_title("④ Predicted Temperature", fontweight="bold")
    ax.set_xlabel("Column");  ax.set_ylabel("Row")
    _cbar(im4, ax, "°C")

    thr = float(np.percentile(pred_temp, 95))
    ax.contour(pred_temp, levels=[thr], colors="cyan", linewidths=1.5, linestyles="--")
    ax.text(1, 1, f"Hotspot ≥ {thr:.1f}°C", color="cyan", fontsize=7,
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="#0F1117", alpha=0.6))

    # ── ⑤ Hotspot Mask ────────────────────────────────────────────────────────
    ax = axes[4]
    ax.imshow(hotspot_mask, cmap="Reds", origin="lower", vmin=0, vmax=1,
              interpolation="nearest")
    ax.contour(zone_label, levels=np.arange(0.5, 6, 1),
               colors="#555555", linewidths=0.5, alpha=0.7)
    n_hot = int(hotspot_mask.sum())
    ax.set_title(f"⑤ Hotspot Mask  ({n_hot} cells  ·  top 5%)", fontweight="bold")
    ax.set_xlabel("Column");  ax.set_ylabel("Row")

    # ── Suptitle ──────────────────────────────────────────────────────────────
    if chip_specs:
        info = (
            f"Cores={chip_specs.get('num_cores','?')}  "
            f"Accels={chip_specs.get('num_accelerators','?')}  "
            f"Mem={chip_specs.get('memory_level','?')}  "
            f"Workload={chip_specs.get('workload','?')}  "
            f"V={chip_specs.get('voltage_scale','?')}  "
            f"Tamb={chip_specs.get('ambient_temp','?')}°C"
        )
    else:
        info = "UniGraphNet Thermal Inference"

    fig.suptitle(
        f"UniGraphNet  ·  Thermal Hotspot Prediction\n{info}",
        fontsize=12, fontweight="bold", color="white", y=1.03
    )
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=BG)
        print(f"  [Visualizer] Saved → {save_path}")

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Console summary
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(pred_temp: np.ndarray, hotspot_mask: np.ndarray,
                  chip_specs: dict = None):
    bar = "─" * 52
    print(f"\n{bar}")
    print("   UniGraphNet  ·  Thermal Analysis Summary")
    print(bar)
    if chip_specs:
        for k, v in chip_specs.items():
            print(f"   {k:<26}: {v}")
        print(bar)
    print(f"   Peak Temperature        : {pred_temp.max():.2f} °C")
    print(f"   Mean Temperature        : {pred_temp.mean():.2f} °C")
    print(f"   Min  Temperature        : {pred_temp.min():.2f} °C")
    print(f"   Hotspot Cells (top 5%)  : {hotspot_mask.sum()} / {hotspot_mask.size}")
    print(f"   Hotspot Coverage        : {100*hotspot_mask.mean():.1f}%")
    print(f"   Hotspot Threshold       : {np.percentile(pred_temp,95):.2f} °C")
    print(bar)