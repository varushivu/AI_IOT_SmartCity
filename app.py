from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
import datetime
import os

# Load model and scaler
model = joblib.load("models/anomaly_model.pkl")
scaler = joblib.load("models/scaler.pkl")

app = FastAPI(title="AI-Enhanced IoT Smart City Security API")

# Define input structure
class SensorData(BaseModel):
    temperature: float
    humidity: float
    traffic_flow: float
    power_usage: float


@app.get("/")
def home():
    return {"message": "Smart City AI-IoT Security System Running"}


@app.post("/predict")
def predict(data: SensorData):
    input_data = np.array([[data.temperature,
                            data.humidity,
                            data.traffic_flow,
                            data.power_usage]])
    
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)

    if prediction[0] == -1:
        result = "Anomaly Detected ⚠️"
        
        # Logging anomaly
        os.makedirs("logs", exist_ok=True)
        with open("logs/anomalies.log", "a") as f:
            f.write(f"{datetime.datetime.now()} | {data.dict()} | ANOMALY\n")

    else:
        result = "Normal ✅"

    return {"prediction": result}