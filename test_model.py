import numpy as np
import joblib
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
from tensorflow.keras.models import load_model

print("🔍 Loading Model and Scaler...")
model = load_model('ddos_lstm_clean.keras')
scaler = joblib.load('scaler.save')

print("\n=== 🧠 SCALER SECRETS EXPOSED ===")
print("Since this is a MinMaxScaler, let's look at the MAXIMUM values it saw during training:")
print(f"Feature 1 Max: {scaler.data_max_[0]:.2f}")
print(f"Feature 2 Max: {scaler.data_max_[1]:.2f}")
print(f"Feature 3 Max: {scaler.data_max_[2]:.2f}")
print(f"Feature 4 Max: {scaler.data_max_[3]:.2f}")
print(f"Feature 5 Max: {scaler.data_max_[4]:.2f}")

print("\n=== 🚀 TESTING EXTREME ATTACK DATA ===")
# Testing the data exactly as Ryu currently sends it
ryu_test_data = [
    [5000.0, 0.0, 5000000.0, 0.0, 1.0],
    [5000.0, 0.0, 5000000.0, 0.0, 1.0],
    [5000.0, 0.0, 5000000.0, 0.0, 1.0],
    [5000.0, 0.0, 5000000.0, 0.0, 1.0],
    [5000.0, 0.0, 5000000.0, 0.0, 1.0]
]

scaled_data = scaler.transform(ryu_test_data)
prediction = model.predict(np.array([scaled_data]), verbose=0)[0][0]

print(f"Ryu Array Risk Score: {prediction:.6f}")