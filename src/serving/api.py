from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.serving.load_predictor import load_predictor
from src.serving.predictor import ViTPredictor
from src.serving.schemas import HealthResponse, MetadataResponse, PredictionItem, PredictionResponse

DEVICE = os.getenv("DEVICE", "auto")

predictor: ViTPredictor | None = None
_health_message: str | None = None
_model_source: str | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor, _health_message, _model_source
    predictor, _model_source, _health_message = load_predictor(device=DEVICE)
    yield


app = FastAPI(title="ViT CIFAR-100 Inference API", version="1.0.0", lifespan=lifespan)


@app.get("/")
def root() -> dict[str, str]:
    """Identify this service so you can confirm port 8000 is this API (not another app)."""
    return {
        "service": "vit-cifar100-inference",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict (multipart file field: file)",
    }


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=predictor is not None,
        model_source=_model_source,
        message=_health_message,
    )


@app.get("/metadata", response_model=MetadataResponse)
def metadata() -> MetadataResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    return MetadataResponse(**predictor.metadata())


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...), top_k: int = 5) -> PredictionResponse:
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
    if top_k < 1 or top_k > 10:
        raise HTTPException(status_code=400, detail="top_k must be between 1 and 10.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    preds = predictor.predict(content, top_k=top_k)
    items = [PredictionItem(**p) for p in preds]
    return PredictionResponse(predictions=items, model_name=predictor.metadata()["model_name"])
