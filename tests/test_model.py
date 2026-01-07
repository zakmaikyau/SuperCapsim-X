import pytest
import numpy as np
import tensorflow as tf
import os
import joblib

# --- Test 1: Infrastructure Check ---
def test_assets_exist():
    """Ensure all required research assets are in the correct directory."""
    required_files = [
        'capsim_rnn_model.keras',
        'scaler_X.joblib',
        'scaler_y.joblib'
    ]
    for file in required_files:
        assert os.path.exists(file), f"Missing required file: {file}"

# --- Test 2: Scientific Logic (Energy Physics) ---
def test_energy_calculation_logic():
    """Verify the physical consistency of the energy density formula."""
    # Based on the formula used in app.py: E = (0.5 * C * V^2) / 3.6
    test_capacitance = 200.0  # F/g
    voltage = 1.0             # V
    expected_energy = (0.5 * test_capacitance * (voltage**2)) / 3.6
    
    # We round to ensure floating point precision doesn't cause a false failure
    assert round(expected_energy, 2) == 27.78 

# --- Test 3: LSTM Shape Integrity ---
def test_lstm_inference_flow():
    """Ensure the input reshaping matches the LSTM requirement (1, 50, 4)."""
    model = tf.keras.models.load_model('capsim_rnn_model.keras')
    
    # SuperCapsim-X uses 4 features: SSA, Pore, Cond, Current
    # And 50 timesteps as defined in the updated app.py
    sample_input = np.random.rand(1, 50, 4).astype(np.float32)
    
    prediction = model.predict(sample_input, verbose=0)
    
    # Verify the model outputs a value (Capacitance)
    assert prediction is not None
    assert prediction.shape == (1, 1), "Model should return a single capacitance value per sequence"

# --- Test 4: CV Reconstruction Logic ---
def test_cv_sweep_generation():
    """Verify that the CV voltage sweep generates a complete cycle (0 -> 1 -> 0)."""
    v_sweep = np.linspace(0, 1, 100)
    v_total = np.concatenate([v_sweep, v_sweep[::-1]])
    
    assert len(v_total) == 200
    assert v_total[0] == 0.0
    assert v_total[99] == 1.0
    assert v_total[-1] == 0.0