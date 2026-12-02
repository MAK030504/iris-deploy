"""Iris prediction API: downloads model from S3 once at process startup."""
import logging
import os
import sys
import tempfile

import boto3
from botocore.exceptions import ClientError
from flask import Flask, jsonify, request

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lab: set MODEL_BUCKET on EC2 via systemd; local dev uses $env:MODEL_BUCKET
MODEL_BUCKET = os.environ.get("MODEL_BUCKET", "ml-iris-model-mak030504")
MODEL_KEY = os.environ.get("MODEL_KEY", "iris_model.pkl")
INSTANCE_ID = os.environ.get("INSTANCE_ID", "local-dev")

CLASS_NAMES = ["setosa", "versicolor", "virginica"]

app = Flask(__name__)
model = None
load_error = None


def _download_model() -> None:
    global model, load_error
    if MODEL_BUCKET == "REPLACE_WITH_YOUR_BUCKET_NAME":
        load_error = "MODEL_BUCKET environment variable is not set"
        logger.error(load_error)
        return

    local_path = os.path.join(tempfile.gettempdir(), "iris_model.pkl")
    try:
        boto3.client("s3").download_file(MODEL_BUCKET, MODEL_KEY, local_path)
    except ClientError as exc:
        load_error = f"S3 download failed: {exc}"
        logger.exception(load_error)
        return
    except OSError as exc:
        load_error = f"Failed to write model file: {exc}"
        logger.exception(load_error)
        return

    try:
        import joblib

        model = joblib.load(local_path)
        logger.info("Model loaded from s3://%s/%s", MODEL_BUCKET, MODEL_KEY)
    except Exception as exc:  # noqa: BLE001 — surface any load failure to /health
        load_error = f"Model load failed: {exc}"
        logger.exception(load_error)


_download_model()


@app.route("/health")
def health():
    if model is None:
        return jsonify(
            {
                "status": "unhealthy",
                "model_loaded": False,
                "instance_id": INSTANCE_ID,
                "error": load_error or "Model not loaded",
            }
        ), 503
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": True,
            "instance_id": INSTANCE_ID,
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": load_error or "Model not loaded"}), 503

    payload = request.get_json(force=True, silent=True)
    if payload is None or not isinstance(payload, dict):
        return jsonify({"error": "Invalid JSON body"}), 400

    features = payload.get("features")
    if not isinstance(features, list) or len(features) != 4:
        return jsonify({"error": "features must be a list of exactly 4 numbers"}), 400

    numeric = []
    for value in features:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return jsonify({"error": "each feature must be numeric"}), 400
        numeric.append(float(value))

    prediction = int(model.predict([numeric])[0])
    return jsonify(
        {
            "prediction": prediction,
            "class": CLASS_NAMES[prediction],
            "features": numeric,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)