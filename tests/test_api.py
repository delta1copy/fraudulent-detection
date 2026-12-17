import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

NORMAL = {
    "amount": 500.0,
    "old_balance_sender": 10000.0,
    "new_balance_sender": 9500.0,
    "old_balance_receiver": 2000.0,
    "new_balance_receiver": 2500.0,
    "is_transfer": 1,
    "is_cash_out": 0,
}
FRAUD_LIKE = {
    "amount": 9800.0,
    "old_balance_sender": 10000.0,
    "new_balance_sender": 200.0,
    "old_balance_receiver": 2000.0,
    "new_balance_receiver": 2000.0,
    "is_transfer": 1,
    "is_cash_out": 0,
}


def test_root():
    with client:
        r = client.get("/")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_predict_normal_and_fraud():
    with client:
        normal = client.post("/predict", json=NORMAL).json()
        fraud = client.post("/predict", json=FRAUD_LIKE).json()
        assert 0.0 <= normal["fraud_probability"] <= 1.0
        assert fraud["fraud_probability"] > normal["fraud_probability"]


def test_retrain_and_report():
    with client:
        r = client.post("/retrain", json={"rows": 2000, "seed": 7})
        assert r.status_code == 200
        assert r.json()["training_rows"] == 2000
        report = client.get("/report").json()
        assert report["model"] == "RandomForestClassifier"
        assert report["metrics"]["accuracy"] > 0.8
