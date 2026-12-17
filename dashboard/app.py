"""Simple Dash dashboard reading the backend /report endpoint."""
import os

import requests
from dash import Dash, html

BACKEND = os.environ.get("BACKEND_URL", "http://localhost:8000")
app = Dash(__name__)


def layout():
    try:
        data = requests.get(f"{BACKEND}/report", timeout=5).json()
        body = [
            html.H1("Fraud Detection Report"),
            html.P(f"Model: {data.get('model')}"),
            html.P(f"Training rows: {data.get('training_rows')}"),
            html.P(f"Metrics: {data.get('metrics')}"),
            html.P(f"Predictions: {data.get('predictions_made')}"),
            html.P(f"Fraud flagged: {data.get('fraud_flagged')}"),
        ]
    except Exception as exc:  # backend not up yet
        body = [html.H1("Fraud Detection Report"), html.P(f"Backend unreachable: {exc}")]
    return html.Div(body)


app.layout = layout

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8050)
