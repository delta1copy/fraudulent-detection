"""Safe fresh implementation: RandomForest fraud classifier.

Honest scope: this is a RandomForest baseline with adaptive retraining.
A Graph Neural Network is a proposed future extension, not implemented here.
"""
from __future__ import annotations

import csv
import io
import random
from dataclasses import dataclass, field

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

FEATURES = [
    "amount",
    "old_balance_sender",
    "new_balance_sender",
    "old_balance_receiver",
    "new_balance_receiver",
    "is_transfer",
    "is_cash_out",
]


def synthetic_rows(n: int = 5000, seed: int = 42) -> list[dict]:
    """Deterministic synthetic transactions (not real bank data)."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        fraud = 1 if rng.random() < 0.08 else 0
        amount = round(rng.expovariate(1 / 9000) + 10, 2)
        old_sender = round(amount + rng.uniform(0, 50000), 2)
        old_receiver = round(rng.uniform(0, 50000), 2)
        if fraud:
            # Fraud pattern: account drained, receiver balance does not rise.
            amount = round(old_sender * rng.uniform(0.85, 1.0), 2)
            new_sender = round(old_sender - amount, 2)
            new_receiver = old_receiver
        else:
            new_sender = round(old_sender - amount, 2)
            new_receiver = round(old_receiver + amount, 2)
        tx_type = rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT", "CASH_IN"])
        rows.append(
            {
                "amount": amount,
                "old_balance_sender": old_sender,
                "new_balance_sender": max(new_sender, 0.0),
                "old_balance_receiver": old_receiver,
                "new_balance_receiver": new_receiver,
                "is_transfer": 1 if tx_type == "TRANSFER" else 0,
                "is_cash_out": 1 if tx_type == "CASH_OUT" else 0,
                "is_fraud": fraud,
            }
        )
    return rows


def rows_to_csv(rows: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=FEATURES + ["is_fraud"])
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


@dataclass
class FraudModel:
    clf: RandomForestClassifier | None = None
    metrics: dict = field(default_factory=dict)
    training_rows: int = 0

    def train(self, rows: list[dict]) -> dict:
        X = [[float(r[f]) for f in FEATURES] for r in rows]
        y = [int(r["is_fraud"]) for r in rows]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        clf = RandomForestClassifier(
            n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1
        )
        clf.fit(X_train, y_train)
        pred = clf.predict(X_test)
        self.clf = clf
        self.training_rows = len(rows)
        self.metrics = {
            "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            "precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
            "test_rows": len(y_test),
            "fraud_rows_total": int(sum(y)),
        }
        return self.metrics

    def predict(self, tx: dict) -> dict:
        if self.clf is None:
            raise RuntimeError("model not trained")
        x = [[float(tx[f]) for f in FEATURES]]
        proba = float(self.clf.predict_proba(x)[0][1])
        return {
            "is_fraud": bool(proba >= 0.5),
            "fraud_probability": round(proba, 4),
            "risk_level": "HIGH" if proba >= 0.7 else "MEDIUM" if proba >= 0.4 else "LOW",
        }
