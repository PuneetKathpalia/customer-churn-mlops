from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI(title="Customer Churn Prediction API")

MODEL_PATH = "models/production_model.pkl"
model = joblib.load(MODEL_PATH)

@app.post("/predict")
def predict(features: dict):
    df = pd.DataFrame([features])
    prediction = model.predict(df)[0]
    return {"churn": int(prediction)}
