import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os

# Create synthetic Smart City IoT dataset
np.random.seed(42)

n_samples = 2000

# Normal IoT sensor data
temperature = np.random.normal(25, 2, n_samples)
humidity = np.random.normal(60, 5, n_samples)
traffic_flow = np.random.normal(200, 30, n_samples)
power_usage = np.random.normal(500, 50, n_samples)

# Combine into DataFrame
data = pd.DataFrame({
    "temperature": temperature,
    "humidity": humidity,
    "traffic_flow": traffic_flow,
    "power_usage": power_usage
})

# Introduce anomalies (cyber attack / sensor tampering simulation)
n_anomalies = 100
anomaly_indices = np.random.choice(n_samples, n_anomalies)

data.loc[anomaly_indices, "temperature"] = np.random.normal(80, 5, n_anomalies)
data.loc[anomaly_indices, "power_usage"] = np.random.normal(1000, 100, n_anomalies)

# Feature scaling
scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Train Isolation Forest (unsupervised anomaly detection)
model = IsolationForest(contamination=0.05, random_state=42)
model.fit(scaled_data)

# Save model and scaler
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/anomaly_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("Model trained and saved successfully!")