from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(
    title="House Price Prediction API"
)

model = joblib.load("house_price_model.joblib")


class HouseFeatures(BaseModel):
    Size_sqft: float
    Bedrooms: int
    Bathrooms: int
    Age_years: int
    Distance_city_km: float
    Floor: int


@app.get("/")
def home():
    return {
        "message": "House Price Prediction API"
    }


@app.post("/predict")
def predict(data: HouseFeatures):

    features = np.array([
        [
            data.Size_sqft,
            data.Bedrooms,
            data.Bathrooms,
            data.Age_years,
            data.Distance_city_km,
            data.Floor
        ]
    ])

    prediction = model.predict(features)

    return {
        "predicted_price": round(float(prediction[0]), 2)
    }