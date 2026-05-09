from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    label: str
    score: float = Field(ge=0.0, le=1.0)


class PredictionResponse(BaseModel):
    predictions: list[PredictionItem]
    model_name: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_source: str | None = None
    message: str | None = None


class MetadataResponse(BaseModel):
    model_name: str
    num_labels: int
    labels: dict[int, str]
