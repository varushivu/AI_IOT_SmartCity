import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense
import joblib
import os

np.random.seed(42)

# Generate synthetic normal data
n_samples = 2000
temperature = np.random.normal(25, 2, n_samples)
humidity = np.random.normal(60, 5, n_samples)
traffic_flow = np.random.normal(200, 30, n_samples)
power_usage = np.random.normal(500, 50, n_samples)

data = pd.DataFrame({
    "temperature": temperature,
    "humidity": humidity,
    "traffic_flow": traffic_flow,
    "power_usage": power_usage
})

scaler = StandardScaler()
scaled_data = scaler.fit_transform(data)

# Reshape for LSTM (samples, timesteps, features)
timesteps = 1
X = scaled_data.reshape((scaled_data.shape[0], timesteps, scaled_data.shape[1]))

inputs = Input(shape=(timesteps, 4))
encoded = LSTM(16, activation='relu')(inputs)
decoded = RepeatVector(timesteps)(encoded)
decoded = LSTM(16, activation='relu', return_sequences=True)(decoded)
decoded = TimeDistributed(Dense(4))(decoded)

autoencoder = Model(inputs, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

autoencoder.fit(X, X, epochs=20, batch_size=32, validation_split=0.1)

os.makedirs("models", exist_ok=True)
autoencoder.save("models/lstm_autoencoder.keras")
joblib.dump(scaler, "models/lstm_scaler.pkl")

print("LSTM Autoencoder trained and saved!")