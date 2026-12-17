"""FastAPI backend: /predict, /retrain, /report."""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel, Field

from model import FraudModel, synthetic_rows

app = FastAPI(title="Fraudulent Transaction Detection")
model = FraudModel()
history: list[dict] = []


class Transaction(BaseModel):
    amount: float = Field(ge=0)
    old_balance_sender: float = Field(ge=0)
    new_balance_sender: float = Field(ge=0)
    old_balance_receiver: float = Field(ge=0)
    new_balance_receiver: float = Field(ge=0)
    is_transfer: int = Field(ge=0, le=1)
    is_cash_out: int = Field(ge=0, le=1)


class RetrainRequest(BaseModel):
    rows: int = Field(default=5000, ge=500, le=50000)
    seed: int = 42


@app.on_event("startup")
def startup() -> None:
    model.train(synthetic_rows())


@app.get("/")
def root() -> dict:
    return {"service": "fraud-detection", "status": "ok"}


@app.post("/predict")
def predict(tx: Transaction) -> dict:
    result = model.predict(tx.model_dump())
    history.append({**tx.model_dump(), **result})
    return result


@app.post("/retrain")
def retrain(req: RetrainRequest) -> dict:
    metrics = model.train(synthetic_rows(req.rows, req.seed))
    return {"retrained": True, "training_rows": model.training_rows, "metrics": metrics}


@app.get("/report")
def report() -> dict:
    fraud = sum(1 for h in history if h["is_fraud"])
    return {
        "model": "RandomForestClassifier",
        "training_rows": model.training_rows,
        "metrics": model.metrics,
        "predictions_made": len(history),
        "fraud_flagged": fraud,
        "note": "Synthetic data. GNN is proposed future work, not implemented.",
    }
