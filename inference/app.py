import os
import sys
import numpy as np
import torch
import streamlit as st
import matplotlib.pyplot as plt

# ── Project path setup ────────────────────────────────────────────────────────
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))

# Robustly find the project root so imports work regardless of where this script is saved
if os.path.exists(os.path.join(_THIS_DIR, "models")):
    _PROJECT_ROOT = _THIS_DIR
elif os.path.exists(os.path.join(_THIS_DIR, "..", "models")):
    _PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, ".."))
else:
    # Fallback to the original deeply nested structure if necessary
    _PROJECT_ROOT = os.path.normpath(
        os.path.join(_THIS_DIR, "..", "ThermalProject_UniGraphNet", "ThermalProject_UniGraphNet")
    )

# Add the determined root to sys.path so Python can find your modules
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

# ── Local pipeline modules ────────────────────────────────────────────────────
try:
    from floorplan_generator import generate_floorplan
    from power_generator     import generate_power_map, generate_kmap, generate_ambient_channel
    from visualizer          import plot_full_analysis, plot_floorplan
    
    # Import Model Architecture
    from models.unigraphnet  import UniGraphNet
    from utils.graph         import build_grid_edge_index
    
except ImportError as e:
    st.error(f"❌ Critical Import Error.\n\nPython tried looking for your modules in: `{_PROJECT_ROOT}`\n\nError details: {e}")
    st.stop()

# ── Constants ─────────────────────────────────────────────────────────────────
DEFAULT_MODEL_PATH = os.path.join(_PROJECT_ROOT, "models", "unigraphnet_pipeline.pt")

IN_CHANNELS        = 9
GRID_H, GRID_W     = 60, 60
HOTSPOT_THR        = 85.0  # Threshold for critical temp in °C

# Streamlit Page Config
st.set_page_config(page_title="UniGraphNet Dashboard", page_icon="🎛️", layout="wide")


# ═════════════════════════════════════════════════════════════════════════════
#  Model Loading & Inference Functions
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_pytorch_model(model_path):
    """Loads the PyTorch model only once and caches it in memory."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Reconstruct the model architecture exactly as defined in predict_pipeline.py
    edge_index = build_grid_edge_index(GRID_H, GRID_W).to(device)
    
    model = UniGraphNet(
        edge_index=edge_index,
        in_channels=IN_CHANNELS,
        gcn_hidden=32,   # Ensure these match your training config
        unet_hidden=32,
        head_hidden=32,
        H=GRID_H, 
        W=GRID_W
    ).to(device)
    
    # Load weights
    try:
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
    except Exception as e:
        raise RuntimeError(f"Failed to load state dict: {e}")

    return model, device

def _infer_model(channels, model_path, specs):
    """Runs the actual deep learning inference."""
    # Load cached model
    model, device = load_pytorch_model(model_path)
    
    # Prepare Input: Add batch dimension [1, 9, 60, 60]
    tensor = torch.tensor(channels[np.newaxis], dtype=torch.float32).to(device)

    # Temperature Scaling Limits
    t_min = specs["ambient_temp"]
    # Heuristic for max temp scaling used in training data generation
    t_max = t_min + 80.0 * specs["workload"] * (specs["voltage_scale"] ** 2)

    with torch.no_grad():
        # Model returns normalized temperature [0, 1]
        pred_norm = model(tensor).squeeze().cpu().numpy()

    # De-normalize to real world °C
    pred_real = pred_norm * (t_max - t_min) + t_min
    
    # Calculate Hotspots
    hotspot_mask = (pred_real >= HOTSPOT_THR).astype(np.uint8)
    
    return pred_real, hotspot_mask, "UniGraphNet (PyTorch)"

def _infer_jacobi(channels, zone_map, specs):
    """Fallback physics simulation if model fails."""
    k_map_raw = np.zeros((GRID_H, GRID_W), dtype=np.float32)
    K_VALS    = {"core":1.00, "accelerator":0.85, "cache":1.20,
                 "io_ring":0.80, "memory":0.90, "interconnect":0.60}
    for name, k in K_VALS.items():
        k_map_raw[zone_map == name] = k

    # De-normalize power channel to approx W/cm²
    power_raw = channels[0] * 130.0 

    H, W    = GRID_H, GRID_W
    ambient = float(specs["ambient_temp"])
    n_iter  = 200

    k_min, k_max = k_map_raw.min(), k_map_raw.max()
    k = 0.5 + (k_map_raw - k_min) / (k_max - k_min + 1e-9)

    target_rise = 75.0 * specs["workload"] * (specs["voltage_scale"] ** 2)
    S = (power_raw / (power_raw.max() + 1e-9)) * target_rise / n_iter
    T = np.full((H, W), ambient, dtype=np.float64)

    # Jacobi Iteration
    for _ in range(n_iter):
        Tn = T[0:-2, 1:-1];  Ts = T[2:,   1:-1]
        Tw = T[1:-1, 0:-2];  Te = T[1:-1, 2:]
        kc = k[1:-1, 1:-1]
        kn = 0.5*(kc + k[0:-2, 1:-1]);  ks = 0.5*(kc + k[2:,   1:-1])
        kw = 0.5*(kc + k[1:-1, 0:-2]);  ke = 0.5*(kc + k[1:-1, 2:])
        denom = kn + ks + kw + ke
        T_new             = T.copy()
        T_new[1:-1, 1:-1] = (kn*Tn + ks*Ts + kw*Tw + ke*Te) / denom + S[1:-1, 1:-1]
        T_new[0,:]        = T_new[-1,:] = T_new[:,0] = T_new[:,-1] = ambient
        T = T_new

    pred_temp    = T.astype(np.float32)
    hotspot_mask = (pred_temp >= HOTSPOT_THR).astype(np.uint8)
    return pred_temp, hotspot_mask, "Jacobi Solver (Fallback)"


def build_input_tensor(specs: dict, seed: int):
    """Generates the 9-channel input tensor from specifications."""
    zone_onehot, zone_map, k_map_raw, style = generate_floorplan(
        num_cores        = specs["num_cores"],
        num_accelerators = specs["num_accelerators"],
        memory_level     = specs["memory_level"],
        seed             = seed,
    )
    k_norm = generate_kmap(k_map_raw)
    power_norm, power_raw = generate_power_map(
        zone_map      = zone_map,
        workload      = specs["workload"],
        voltage_scale = specs["voltage_scale"],
        seed          = seed,
    )
    amb_ch = generate_ambient_channel(specs["ambient_temp"])

    channels = np.concatenate([
        power_norm[np.newaxis],   # ch 0: Power
        k_norm[np.newaxis],       # ch 1: Conductivity
        zone_onehot,              # ch 2-7: Zones
        amb_ch,                   # ch 8: Ambient Temp
    ], axis=0)
    
    return channels, zone_onehot, zone_map, k_map_raw, k_norm, power_norm, power_raw, style


# ═════════════════════════════════════════════════════════════════════════════
#  Streamlit UI Layout
# ═════════════════════════════════════════════════════════════════════════════

# --- Session State for Floorplan Seed ---
if 'seed' not in st.session_state:
    st.session_state.seed = 42

st.title("🎛️ UniGraphNet Thermal Analysis Dashboard")

# --- Sidebar: Chip Specifications ---
st.sidebar.header("Chip Specifications & Input")

specs = {
    "num_cores": st.sidebar.slider("Number of CPU cores", 1, 8, 4),
    "num_accelerators": st.sidebar.slider("Number of accelerators", 0, 6, 2),
    "memory_level": st.sidebar.selectbox("Memory level", ["low", "medium", "high"], index=1),
    "workload": st.sidebar.slider("Workload intensity", 0.0, 1.0, 0.70, 0.05),
    "voltage_scale": st.sidebar.slider("Voltage scaling factor", 0.5, 1.5, 1.00, 0.05),
    "ambient_temp": st.sidebar.slider("Ambient temperature (°C)", 20.0, 80.0, 45.0, 1.0)
}

st.sidebar.markdown("---")
if st.sidebar.button("🔄 Regenerate Floorplan (New Seed)", use_container_width=True):
    st.session_state.seed += 1

# --- Generate Base Data (Instant) ---
(channels, zone_onehot, zone_map, k_map_raw, k_norm, 
 power_norm, power_raw, style) = build_input_tensor(specs, st.session_state.seed)

# --- Main Columns ---
col1, col2 = st.columns([1, 3])

with col1:
    st.subheader("Floorplan Preview")
    st.caption(f"Style: {style} | Seed: {st.session_state.seed}")
    
    # Render floorplan
    fig_fp = plot_floorplan(zone_onehot)
    st.pyplot(fig_fp)
    
    run_inference_btn = st.button("🚀 Run Thermal Inference", type="primary", use_container_width=True)

with col2:
    if run_inference_btn:
        with st.spinner("Running inference pipeline..."):
            
            # --- Inference Logic with Robust Fallback ---
            try:
                # Attempt to run the actual model
                pred_temp, hotspot_mask, engine = _infer_model(channels, DEFAULT_MODEL_PATH, specs)
                
            except Exception as e:
                # If model fails, capture the error and print it to the UI
                st.warning(f"⚠️ Model inference failed. Falling back to Jacobi solver.\n\nReason: {e}")
                pred_temp, hotspot_mask, engine = _infer_jacobi(channels, zone_map, specs)

            # Success Message
            st.success(f"Analysis Complete! Engine: **{engine}**")

            # --- Calculate Metrics ---
            max_temp = pred_temp.max()
            avg_temp = pred_temp.mean()
            hotspot_area_pct = (hotspot_mask.sum() / (GRID_H * GRID_W)) * 100
            peak_power = power_raw.max()

            # --- Display Dashboard Metrics ---
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Max Temp", f"{max_temp:.1f} °C", 
                      delta="CRITICAL" if max_temp > HOTSPOT_THR else "OK", 
                      delta_color="inverse")
            m2.metric("Avg Temp", f"{avg_temp:.1f} °C")
            m3.metric("Hotspot Area", f"{hotspot_area_pct:.1f} %")
            m4.metric("Peak Power Density", f"{peak_power:.1f} W/cm²")

            st.markdown("---")
            st.subheader("Thermal Analysis Results")
            
            # --- Plot Full Analysis ---
            fig_full = plot_full_analysis(
                zone_onehot=zone_onehot,
                k_norm=k_norm,
                power_norm=power_norm,
                power_raw=power_raw,
                pred_temp=pred_temp,
                hotspot_mask=hotspot_mask,
                chip_specs=specs,
                style=style
            )
            st.pyplot(fig_full)
    else:
        # Placeholder instruction when idle
        st.info("👈 Adjust specs in the sidebar, review the floorplan, then click **Run Thermal Inference** to see results.")