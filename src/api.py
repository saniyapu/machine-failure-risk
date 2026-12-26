"""Prediction API for the frozen machine-failure model"""

import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field
from predict import Predictor
from prediction_logging import predict_with_logging

PositiveNumber = Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)]
PositiveInteger = Annotated[int, Field(strict=True, gt=0)]
NonNegativeInteger = Annotated[int, Field(strict=True, ge=0)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product_type: Literal["L", "M", "H"]
    air_temperature_k: PositiveNumber
    process_temperature_k: PositiveNumber
    rotational_speed_rpm: PositiveInteger
    torque_nm: PositiveNumber
    tool_wear_min: NonNegativeInteger


class PredictionResponse(BaseModel):
    model_id: str
    model_score: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    score_type: Literal["uncalibrated_model_score"]
    threshold: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    alert: bool


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.predictor = Predictor()
    yield
    application.state.predictor = None


app = FastAPI(
    title="Machine Failure Risk API",
    version="1.0.0",
    description=("Score synthetic industrial measurements using a frozen "
        "Random Forest and validation-selected alert threshold. "
        "Scores are uncalibrated model outputs, not established "
        "real-world failure probabilities."),
        lifespan=lifespan)


@app.get("/health")
def health(request: Request):
    predictor = request.app.state.predictor

    if predictor is None:
        raise HTTPException(status_code=503, detail="Model unavailable.")

    return {"status": "ok",
            "model_id": predictor.model_id}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request):
    predictor = request.app.state.predictor

    if predictor is None:
        raise HTTPException(status_code=503, detail="Model unavailable.")

    try:
        return predict_with_logging(predictor,
                                    payload.model_dump(),
                                    channel="api")
    except Exception as error:
        logging.exception("Prediction failed")
        raise HTTPException(status_code=500,
                            detail="Prediction could not be completed.") from error
