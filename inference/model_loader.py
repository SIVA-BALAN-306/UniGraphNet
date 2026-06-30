# model_loader.py
"""
Model Loader for UniGraphNet Thermal Prediction Pipeline
=========================================================
Handles model instantiation, checkpoint loading, and device management.
Strictly keeps IN_CHANNELS = 9 and architecture unchanged.
"""

import os
import torch
from pathlib import Path


def _get_graph_util():
    """Import graph utility from project or provide inline fallback."""
    try:
        import sys
        # Try to find the utils from the original project
        project_root = Path(__file__).parent.parent
        print(f"[ModelLoader] Looking for graph utilities in: {project_root}")
        if project_root.exists():
            sys.path.insert(0, str(project_root))
        from utils.graph import build_grid_edge_index
        return build_grid_edge_index
    except ImportError:
        pass

    # Inline fallback if project structure not found
    def build_grid_edge_index(H, W):
        edges = []
        for x in range(H):
            for y in range(W):
                idx = x * W + y
                for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < H and 0 <= ny < W:
                        nidx = nx * W + ny
                        edges.append([idx, nidx])
        return torch.tensor(edges, dtype=torch.long).t()

    return build_grid_edge_index


def _get_model_class():
    """Import UniGraphNet from project or raise descriptive error."""
    try:
        import sys
        project_root = Path(__file__).parent.parent / "ThermalProject_UniGraphNet" / "ThermalProject_UniGraphNet"
        if project_root.exists():
            sys.path.insert(0, str(project_root))
        from models.unigraphnet import UniGraphNet
        return UniGraphNet
    except ImportError as e:
        raise ImportError(
            "Could not import UniGraphNet. Ensure the original project is available "
            "alongside this pipeline, or add its root to PYTHONPATH.\n"
            f"Original error: {e}"
        )


def load_model(
    checkpoint_path: str,
    in_channels:     int = 9,
    gcn_hidden:      int = 32,
    unet_hidden:     int = 32,
    head_hidden:     int = 32,
    H:               int = 60,
    W:               int = 60,
    device:          torch.device = None,
) -> torch.nn.Module:
    """
    Load a trained UniGraphNet model from a checkpoint file.

    Parameters
    ----------
    checkpoint_path : Path to the .pt or .pth checkpoint file.
    in_channels     : Input channels (MUST be 9 – do not change).
    gcn_hidden      : Hidden dim for GCN stage (must match training).
    unet_hidden     : Hidden dim for U-Net stage (must match training).
    head_hidden     : Hidden dim for DeepUNetHead (must match training).
    H, W            : Grid dimensions (must be 60x60).
    device          : Torch device (auto-detected if None).

    Returns
    -------
    model : UniGraphNet model in eval() mode, on the selected device.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            "Please place the trained model weights at that path."
        )

    build_grid_edge_index = _get_graph_util()
    UniGraphNet = _get_model_class()

    edge_index = build_grid_edge_index(H, W).to(device)

    model = UniGraphNet(
        edge_index  = edge_index,
        in_channels = in_channels,
        gcn_hidden  = gcn_hidden,
        unet_hidden = unet_hidden,
        head_hidden = head_hidden,
        H=H, W=W,
    ).to(device)

    state_dict = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()

    summary = model.parameter_summary()
    print(f"[ModelLoader] Loaded: {checkpoint_path}")
    print(f"[ModelLoader] Params: {summary['total_params']:,} "
          f"(GCN={summary['gcn_params']:,}, "
          f"UNet={summary['unet_params']:,}, "
          f"Head={summary['head_params']:,})")

    return model


def run_inference(
    model:       torch.nn.Module,
    input_tensor: torch.Tensor,
    t_min:       float,
    t_max:       float,
    device:      torch.device = None,
    hotspot_percentile: float = 95.0,
) -> tuple:
    """
    Run a single inference pass and return temperature + hotspot maps.

    Parameters
    ----------
    model        : Loaded UniGraphNet model (eval mode).
    input_tensor : [1, 9, 60, 60] float32 tensor.
    t_min        : Min temperature (°C) for denormalization.
    t_max        : Max temperature (°C) for denormalization.
    device       : Torch device.
    hotspot_percentile : Threshold percentile for hotspot mask (default 95).

    Returns
    -------
    pred_temp    : np.ndarray [60, 60] predicted temperature in °C.
    hotspot_mask : np.ndarray [60, 60] uint8 – 1 where hotspot, 0 elsewhere.
    """
    import numpy as np

    if device is None:
        device = next(model.parameters()).device

    assert input_tensor.dtype == torch.float32, "Input must be float32"
    assert input_tensor.shape == (1, 9, 60, 60), \
        f"Expected shape [1,9,60,60], got {tuple(input_tensor.shape)}"

    with torch.no_grad():
        pred_norm = model(input_tensor.to(device)).squeeze().cpu().numpy()

    # Denormalize back to °C
    pred_temp = pred_norm * (t_max - t_min) + t_min

    # Hotspot: top N% highest-temperature pixels
    threshold = np.percentile(pred_temp, hotspot_percentile)
    hotspot_mask = (pred_temp >= threshold).astype(np.uint8)

    return pred_temp.astype(np.float32), hotspot_mask

_get_graph_util()