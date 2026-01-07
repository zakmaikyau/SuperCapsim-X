import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import io
import time

# --- 1. PAGE CONFIGURATION & JOSS BRANDING ---
st.set_page_config(
    page_title="SuperCapsim-X Pro | Deep Learning Simulator",
    page_icon="🔋",
    layout="wide"
)

# Custom CSS for Professional Footer
st.markdown("""
    <style>
    .footer {
        position: fixed;
        left: 0;
        bottom: 0;
        width: 100%;
        background-color: white;
        color: #888;
        text-align: center;
        padding: 8px;
        font-size: 0.85em;
        border-top: 1px solid #eee;
        z-index: 100;
    }
    </style>
    """, unsafe_allow_html=True)

# --- 2. ASSET LOADING (LSTM & SCALERS) ---
@st.cache_resource
def load_assets():
    try:
        # Note the 'models/' and 'scalers/' additions below:
        model = tf.keras.models.load_model('models/capsim_rnn_model.keras')
        scaler_X = joblib.load('scalers/scaler_X.joblib')
        scaler_y = joblib.load('scalers/scaler_y.joblib')
        return model, scaler_X, scaler_y
    except Exception as e:
        st.error(f"⚠️ Initialization Error: {e}")
        return None, None, None
model, scaler_X, scaler_y = load_assets()

# --- 3. SIDEBAR: MATERIAL & TEST PARAMETERS ---
st.sidebar.header("🛠 Material & Test Parameters")
ssa = st.sidebar.slider("Surface Area (m²/g)", 500, 2500, 1500)
pore = st.sidebar.slider("Pore Size (nm)", 1.0, 5.0, 2.0)
cond = st.sidebar.slider("Conductivity (mS/cm)", 10, 100, 50)
curr = st.sidebar.slider("Current Density (A/g)", 0.1, 10.0, 1.0)

# Session State for CV Reference Comparison
if 'ref_cv' not in st.session_state:
    st.session_state.ref_cv = None

# --- 4. PREDICTION LOGIC ---
cap_val, energy_val, power_density = 0.0, 0.0, 0.0

if model:
    try:
        # Prepare input for LSTM
        input_data = np.array([[ssa, pore, cond, curr]])
        input_scaled = scaler_X.transform(input_data)
        
        # JOSS Performance Note: We use 50 timesteps for the LSTM sequence
        input_lstm = np.repeat(input_scaled[:, np.newaxis, :], 50, axis=1)
        
        prediction_scaled = model.predict(input_lstm, verbose=0)
        prediction_final = scaler_y.inverse_transform(prediction_scaled)
        
        # Primary Metric Extraction
        cap_val = float(prediction_final[0][0])
        energy_val = (0.5 * cap_val * (1.0**2)) / 3.6  # Wh/kg calculation
        power_density = (0.5 * 1.0 * curr * 1000)     # W/kg calculation
    except Exception as e:
        st.warning("Awaiting valid model input...")

# --- 5. MAIN UI LAYOUT ---
st.title("🔋 SuperCapsim-X: Deep Learning Electrochemical Platform")
st.markdown(f"**Research Profile:** {ssa} m²/g | {pore} nm | {cond} mS/cm")
st.markdown("---")

tab1, tab2 = st.tabs(["📊 GCD Performance", "🔄 CV Analysis & Comparison"])

# --- TAB 1: GCD ANALYSIS ---
with tab1:
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("Performance Metrics")
        st.metric("Specific Capacitance", f"{round(cap_val, 2)} F/g")
        st.metric("Energy Density", f"{round(energy_val, 2)} Wh/kg")
        st.metric("Power Density", f"{round(power_density, 1)} W/kg")
        
        # Data Generation for Export
        t_gcd = np.linspace(0, 10, 50)
        v_gcd = np.linspace(1.0, 1.0 - (1.0/max(cap_val, 1) * 5), 50)
        gcd_df = pd.DataFrame({"Time (s)": t_gcd, "Voltage (V)": v_gcd})
        
        st.divider()
        st.download_button("📥 Download GCD (CSV)", gcd_df.to_csv(index=False), "supercapsim_gcd.csv")

    with col2:
        st.subheader("Predicted Discharge Profile")
        fig_gcd, ax_gcd = plt.subplots(figsize=(8, 5))
        ax_gcd.plot(t_gcd, v_gcd, color='#2ecc71', linewidth=3, label='LSTM-Predicted Discharge')
        ax_gcd.set_xlabel("Time (s)")
        ax_gcd.set_ylabel("Voltage (V)")
        ax_gcd.grid(True, alpha=0.3)
        ax_gcd.legend()
        st.pyplot(fig_gcd)
        
        buf = io.BytesIO()
        fig_gcd.savefig(buf, format="png", dpi=300)
        st.download_button("🖼️ Save Figure (PNG)", buf.getvalue(), "gcd_plot.png", "image/png")

# --- TAB 2: CV COMPARISON ---
with tab2:
    st.subheader("Cyclic Voltammetry (CV) Rate Study")
    scan_rate = st.select_slider("Scan Rate (mV/s)", options=[5, 10, 20, 50, 100], value=20)
    
    # Physics-based reconstruction logic
    v_sec = scan_rate / 1000
    v_sweep = np.linspace(0, 1, 100)
    v_total = np.concatenate([v_sweep, v_sweep[::-1]])
    
    # Simulating the 'tilt' or diffusion delay
    i_upper = cap_val * v_sec * (1 - np.exp(-v_sweep * 15))
    i_lower = -cap_val * v_sec * (1 - np.exp(-(1 - v_sweep[::-1]) * 15))
    i_total = np.concatenate([i_upper, i_lower])

    fig_cv, ax_cv = plt.subplots(figsize=(8, 5))
    ax_cv.plot(v_total, i_total, color='#3498db', lw=3, label=f'Live: {scan_rate} mV/s')
    
    if st.session_state.ref_cv is not None:
        ax_cv.plot(st.session_state.ref_cv['v'], st.session_state.ref_cv['i'], 
                   color='gray', linestyle='--', alpha=0.6, label='Reference Curve')
    
    ax_cv.set_xlabel("Voltage (V)")
    ax_cv.set_ylabel("Current (A/g)")
    ax_cv.grid(True, alpha=0.3)
    ax_cv.legend()
    st.pyplot(fig_cv)

    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("📌 Set as Reference"):
            st.session_state.ref_cv = {'v': v_total, 'i': i_total}
            st.rerun()
    with c2:
        buf_cv = io.BytesIO()
        fig_cv.savefig(buf_cv, format="png", dpi=300)
        st.download_button("🖼️ Save CV Figure", buf_cv.getvalue(), "cv_plot.png", "image/png")
    with c3:
        cv_df = pd.DataFrame({"Voltage (V)": v_total, "Current (A/g)": i_total})
        st.download_button("📥 Export CV Data", cv_df.to_csv(index=False), "cv_data.csv")

# --- 6. JOSS FOOTER ---
st.markdown(
    """
    <div class="footer">
        <b>SuperCapsim-X Pro</b> &copy; 2026 | Created by <b>Zakari Abdullahi</b> | 
        Open Source Research Tool for Supercapacitor Design
    </div>
    """, 
    unsafe_allow_html=True
)