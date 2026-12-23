import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal

MODEL_VERSION = "v3.0"
MODEL_PATH = "model.pkl"

app = FastAPI(title="Titanic Inference API", version=MODEL_VERSION)

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]


class Passenger(BaseModel):
    Pclass: int
    Sex: Literal["male", "female"]
    Age: float | None = None
    SibSp: int
    Parch: int
    Fare: float


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict")
def predict(passenger: Passenger):
    try:
        data = pd.DataFrame([passenger.model_dump()])

        data["Age"] = data["Age"].fillna(artifact["age_median"])

        data = pd.get_dummies(data, columns=["Sex"], dtype=int)

        data = data.reindex(
            columns=artifact["feature_columns"],
            fill_value=0
        )

        probability = float(model.predict_proba(data)[0][1])

        return {
            "model_version": MODEL_VERSION,
            "variant": "titanic",
            "survival_probability": round(probability, 4),
            "survived": probability >= 0.5
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
