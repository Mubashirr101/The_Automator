"""Serve a model trained in the app as a prediction API.

Download a model from the app's Model tab ("Download model"), then:

    python backend/serve_model.py model_price.joblib            # http://127.0.0.1:8000
    python backend/serve_model.py model_price.joblib --port 9000 --host 0.0.0.0

Endpoints
    GET  /          what the model predicts and which columns it needs
    GET  /health    {"status": "ok"}
    POST /predict   rows in, predictions out

POST /predict accepts JSON: one row as an object, a list of rows, or
{"rows": [...]}. Missing columns are treated as missing values.

    curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \\
         -d '{"rows": [{"carat": 0.7, "cut": "Ideal", "color": "G", "clarity": "SI1"}]}'

    {"target": "price", "task": "regression", "predictions": [2517.3]}

Classification models also return "confidence" and "probabilities" per row.

A .joblib file can run code when it is loaded: only serve model files you
made yourself or trust. Set AUTOMATOR_API_TOKEN to require clients to send
"Authorization: Bearer <token>".
"""
import argparse
import hmac
import math
import os
import sys

# the model refers to the app's modules (its preprocessing steps)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
from flask import Flask, jsonify, request  # noqa: E402

from modules import modeltrainer  # noqa: E402

MAX_ROWS = 10_000  # per request


def load_bundle(path):
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise SystemExit(f"{path} isn't a model downloaded from The Automator.")
    if "plan" not in bundle:  # downloaded before the plan was saved: assume every column is as given
        bundle["plan"] = pd.DataFrame({"Kind": "category"}, index=bundle["features"])
    return bundle


def _clean(value):
    # JSON can't hold NaN / numpy types
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def create_app(bundle):
    app = Flask(__name__)
    app.json.sort_keys = False
    token = os.environ.get("AUTOMATOR_API_TOKEN", "")
    result = modeltrainer.TrainingResult.__new__(modeltrainer.TrainingResult)
    result.task, result.plan = bundle["task"], bundle["plan"]
    result.pipeline, result.classes = bundle["pipeline"], bundle["classes"]

    @app.before_request
    def check_token():
        if token and request.path != "/health":
            sent = request.headers.get("Authorization", "").removeprefix("Bearer ").strip()
            if not hmac.compare_digest(sent, token):
                return jsonify(error="missing or wrong token: send Authorization: Bearer <token>"), 401

    @app.get("/")
    def info():
        kinds = bundle["plan"]["Kind"]
        return jsonify(
            target=bundle["target"],
            task=bundle["task"],
            features={str(col): kind for col, kind in kinds.items()},
            classes=[_clean(c) for c in bundle["classes"]] if bundle["classes"] else None,
            usage='POST /predict with {"rows": [{...feature values...}]}',
        )

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        payload = request.get_json(silent=True)
        if payload is None:
            return jsonify(error="send JSON: a row object, a list of rows, or {\"rows\": [...]}"), 400
        rows = payload.get("rows", payload) if isinstance(payload, dict) else payload
        if isinstance(rows, dict):
            rows = [rows]
        if not isinstance(rows, list) or not rows or not all(isinstance(r, dict) for r in rows):
            return jsonify(error="rows must be a non-empty list of objects"), 400
        if len(rows) > MAX_ROWS:
            return jsonify(error=f"at most {MAX_ROWS:,} rows per request"), 413
        frame = pd.DataFrame(rows)
        missing = modeltrainer.missing_columns(result, frame)
        try:
            out = modeltrainer.predict(result, frame)
        except Exception as e:
            return jsonify(error=f"couldn't predict: {e}"), 400
        body = {"target": bundle["target"], "task": bundle["task"],
                "predictions": [_clean(v) for v in out["Prediction"]]}
        if bundle["task"] == "classification":
            body["confidence"] = [round(float(v), 4) for v in out["Confidence"]]
            body["probabilities"] = [
                {str(c): round(float(row[f"P({c})"]), 4) for c in bundle["classes"]}
                for _, row in out.iterrows()
            ]
        if missing:
            body["missing_columns"] = [str(c) for c in missing]
        return jsonify(body)

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve a model from The Automator as a prediction API.")
    parser.add_argument("model", help="a .joblib file from the app's Model tab")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines (default: this one)")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    bundle = load_bundle(args.model)
    print(f"Serving a {bundle['task']} model for {bundle['target']!r} on http://{args.host}:{args.port}")
    create_app(bundle).run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
