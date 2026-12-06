from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pickle
import os
import pandas as pd

app = FastAPI(title="MLOps API")

# Загружаем модель при старте
MODEL_PATH = '/app/model/model.pkl'
model = None

@app.on_event("startup")
def load_model():
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Модель не найдена по пути {MODEL_PATH}")
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("✅ Модело загружена в API")

class HouseFeatures(BaseModel):
    latitude: float
    longitude: float
    accommodates: int
    bathrooms: float
    bedrooms: float
    beds: float
    minimum_nights: int
    neighbourhood_cleansed: str
    property_type: str
    room_type: str

@app.post("/predict")
def predict(features: HouseFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Модель не загружена")
    
    input_data = pd.DataFrame([features.dict()])
    
    try:
        prediction = model.predict(input_data)[0]
        return {"predicted_price": float(prediction)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}
