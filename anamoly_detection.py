import joblib
import numpy as np

# Load trained model and scaler
model = joblib.load("models/anomaly_model.pkl")
scaler = joblib.load("models/scaler.pkl")

def predict_anomaly(temperature, humidity, traffic_flow, power_usage):
    input_data = np.array([[temperature, humidity, traffic_flow, power_usage]])
    scaled_data = scaler.transform(input_data)
    
    prediction = model.predict(scaled_data)
    
    if prediction[0] == -1:
        return "Anomaly Detected ⚠️"
    else:
        return "Normal ✅"


# Test manually
if __name__ == "__main__":
    result = predict_anomaly(25, 60, 200, 500)
    print(result)