import requests
import random
import time

API_URL = "http://127.0.0.1:8000/predict"

def generate_data():
    return {
        "temperature": random.uniform(20, 30),
        "humidity": random.uniform(50, 70),
        "traffic_flow": random.uniform(150, 250),
        "power_usage": random.uniform(400, 600)
    }

def generate_anomaly():
    return {
        "temperature": random.uniform(75, 90),
        "humidity": random.uniform(80, 95),
        "traffic_flow": random.uniform(300, 500),
        "power_usage": random.uniform(900, 1200)
    }

while True:
    # 10% chance anomaly
    if random.random() < 0.1:
        data = generate_anomaly()
        print("Sending anomaly data...")
    else:
        data = generate_data()
        print("Sending normal data...")

    response = requests.post(API_URL, json=data)
    print("Response:", response.json())

    time.sleep(3)