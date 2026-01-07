import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import joblib

# 1. Generate Synthetic Data
def generate_data(n_samples=2000, seq_len=50):
    # Features: [SSA, Pore_Size, Conductivity, Current_Density]
    X_raw = np.column_stack([
        np.random.uniform(500, 2500, n_samples),
        np.random.uniform(1, 5, n_samples),
        np.random.uniform(10, 100, n_samples),
        np.random.uniform(0.1, 10, n_samples)
    ])
    # Target: Specific Capacitance (Simplified Physics)
    y_raw = (X_raw[:, 0] * 0.1) / (X_raw[:, 3] * 0.5)
    return X_raw, y_raw.reshape(-1, 1)

X_raw, y_raw = generate_data()

# 2. Scaling (The "Superpower" for RNN stability)
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()

X_scaled = scaler_X.fit_transform(X_raw)
y_scaled = scaler_y.fit_transform(y_raw)

# Save scalers for the App
joblib.dump(scaler_X, 'scaler_X.joblib')
joblib.dump(scaler_y, 'scaler_y.joblib')

# 3. Reshape for LSTM [samples, time_steps, features]
# We repeat the features across time steps to simulate a steady state
X_lstm = np.repeat(X_scaled[:, np.newaxis, :], 50, axis=1)

# 4. Build RNN
model = Sequential([
    LSTM(64, input_shape=(50, 4), return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dense(16, activation='relu'),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')
print("🚀 Training CapSim-X RNN...")
model.fit(X_lstm, y_scaled, epochs=15, batch_size=32, verbose=1)

model.save('capsim_rnn_model.keras')
print("✅ Model saved in native Keras format!")