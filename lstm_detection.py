import numpy as np
import joblib
import tensorflow as tf

# Load model and scaler
model = tf.keras.models.load_model("models/lstm_autoencoder.keras")
scaler = joblib.load("models/lstm_scaler.pkl")

THRESHOLD = 0.5  # You can tune this later

def predict_lstm(temperature, humidity, traffic_flow, power_usage):
    input_data = np.array([[temperature, humidity, traffic_flow, power_usage]])
    scaled = scaler.transform(input_data)

    X = scaled.reshape((1, 1, 4))

    reconstruction = model.predict(X)
    mse = np.mean(np.power(X - reconstruction, 2))

    if mse > THRESHOLD:
        return "Anomaly Detected (LSTM) ⚠️", mse
    else:
        return "Normal (LSTM) ✅", mse


if __name__ == "__main__":
    result, error = predict_lstm(25,60,200,500)
    print(result, "| Reconstruction Error:", error)