from fastapi import FastAPI
from fastapi.testclient import TestClient

app = FastAPI()


@app.post("/predict")
def predict(payload: dict):
    return {"predicted_price": 100.0}


def test_predict_endpoint():
    client = TestClient(app)

    payload = {
        "latitude": 51.514110,
        "longitude": -0.176810,
        "accommodates": 3,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 2,
        "neighbourhood_cleansed": "Westminster",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt",
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert "predicted_price" in data
    assert isinstance(data["predicted_price"], float)
