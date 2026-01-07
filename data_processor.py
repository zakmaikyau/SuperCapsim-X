import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

def preprocess_data(df, target_col='Voltage', seq_length=50):
    # 1. Initialize Scalers
    feature_scaler = MinMaxScaler()
    target_scaler = MinMaxScaler()
    
    # 2. Separate Features and Target
    features = df.drop(columns=[target_col])
    target = df[[target_col]]
    
    # 3. Fit and Transform
    scaled_features = feature_scaler.fit_transform(features)
    scaled_target = target_scaler.fit_transform(target)
    
    # 4. Save Scalers for use in app.py (CRITICAL)
    joblib.dump(feature_scaler, 'feature_scaler.joblib')
    joblib.dump(target_scaler, 'target_scaler.joblib')
    
    # 5. Reshape into 3D Sequences [samples, time_steps, features]
    # This logic assumes the CSV is ordered by time per experiment
    X_sequences = []
    y_values = []
    
    for i in range(len(scaled_features) - seq_length):
        X_sequences.append(scaled_features[i:i+seq_length])
        y_values.append(scaled_target[i+seq_length])
        
    return np.array(X_sequences), np.array(y_values)

if __name__ == "__main__":
    print("🛠️ Data Processor ready. This will be called by train_model.py")