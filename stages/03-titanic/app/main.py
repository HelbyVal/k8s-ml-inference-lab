import os
import pandas as pd
import mlflow
import mlflow.sklearn

from mlflow.tracking import MlflowClient
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Literal


API_VERSION = "v4.0"
MODEL_NAME = "TitanicClassifier"

app = FastAPI(title="Titanic Inference API", version=API_VERSION)

mlflow.set_tracking_uri(
    os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
)

client = MlflowClient()

model_version = client.get_model_version_by_alias(
    MODEL_NAME,
    "champion"
)

model_uri = f"models:/{MODEL_NAME}/{model_version.version}"

model = mlflow.sklearn.load_model(model_uri)

run = client.get_run(model_version.run_id)
age_median = float(run.data.params["age_median"])

feature_columns = list(model.feature_names_in_)


class Passenger(BaseModel):
    Pclass: int
    Sex: Literal["male", "female"]
    Age: float | None = None
    SibSp: int
    Parch: int
    Fare: float


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_version": API_VERSION
    }


@app.post("/infer")
def infer(passenger: Passenger):
    try:
        data = pd.DataFrame([passenger.model_dump()])

        data["Age"] = data["Age"].fillna(age_median)

        data = pd.get_dummies(
            data,
            columns=["Sex"],
            dtype=int
        )

        data = data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        probability = float(model.predict_proba(data)[0][1])

        return {
            "model_version": API_VERSION,
            "variant": "titanic",
            "survival_probability": round(probability, 4),
            "survived": probability >= 0.5
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))