import lorem
from fastapi import FastAPI
from typing import Literal

MODEL_VERSION = "v2.0"

app = FastAPI(title="Inference API", version=MODEL_VERSION)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/infer")
def infer(volume: Literal["sentence", "paragraph", "text"] = "sentence") -> dict:
    generators = {
        "sentence": lorem.sentence,
        "paragraph": lorem.paragraph,
        "text": lorem.text,
    }

    return {
        "model_version": MODEL_VERSION,
        "volume": volume,
        "result": generators[volume](),
    }