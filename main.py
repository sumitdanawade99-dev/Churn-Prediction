from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).with_name("telco-churn.joblib")
Contract = Literal["Month-to-month", "One year", "Two year"]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)
    Contract: Contract


class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    churn_probability: float = Field(ge=0, le=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "*")],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features) -> Prediction:
    try:
        frame = pd.DataFrame([features.model_dump()])
        frame["TotalCharges"] = frame["TotalCharges"].astype(float)
        model = app.state.model
        yes_column = list(model.classes_).index(1)
        score = float(model.predict_proba(frame)[0, yes_column])
        return Prediction(prediction="Yes" if score > 0.5 else "No", churn_probability=score)
    except Exception:
        log.exception("Churn inference failed")
        raise HTTPException(500, "Prediction unavailable")