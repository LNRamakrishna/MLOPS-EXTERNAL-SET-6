"""Demonstrate two valid predictions and one invalid request without Swagger UI."""
import requests
URL = "http://127.0.0.1:8000/predict"
valid_inputs = [
    {"field_area": 2.5, "soil_moisture": 25, "forecast_temperature": 32,
     "forecast_rainfall": 8, "wind_speed": 12, "crop_stage": 3,
     "irrigation_efficiency": 80, "sandy_soil": 0},
    {"field_area": 4.0, "soil_moisture": 18, "forecast_temperature": 39,
     "forecast_rainfall": 2, "wind_speed": 22, "crop_stage": 4,
     "irrigation_efficiency": 70, "sandy_soil": 1},
]
for i, payload in enumerate(valid_inputs, 1):
    response = requests.post(URL, json=payload, timeout=10)
    print(f"Valid request {i}: HTTP {response.status_code} -> {response.json()}")
invalid = dict(valid_inputs[0], field_area=-2)
response = requests.post(URL, json=invalid, timeout=10)
print(f"Invalid request: HTTP {response.status_code} -> {response.json()}")
