"""
SpamShield web server — real SVM + ANN predictions via REST API.
Run: python app.py
Open: http://127.0.0.1:5000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from ml_core import BASE_DIR, get_metrics, load_models, predict_message, train_models

app = Flask(__name__, static_folder=str(BASE_DIR))
_state: dict = {}


def _ensure_models(force: bool = False):
    if force or "artifact" not in _state:
        result = train_models(force=force)
        _state["artifact"] = result["artifact"]
        _state["metrics"] = result.get("metrics", get_metrics())
    return _state


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "spam_detection_ui.html")


@app.route("/api/health")
def health():
    _ensure_models()
    m = _state.get("metrics", {})
    ds = m.get("dataset", {})
    return jsonify({
        "status": "ok",
        "models_loaded": True,
        "dataset_rows": ds.get("rows"),
        "dataset_source": ds.get("source"),
    })


@app.route("/api/metrics")
def metrics():
    _ensure_models()
    return jsonify(_state.get("metrics", get_metrics()))


@app.route("/api/predict", methods=["POST"])
def predict():
    _ensure_models()
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message is required"}), 400

    result = predict_message(message, _state["artifact"])
    return jsonify(result)


@app.route("/api/retrain", methods=["POST"])
def retrain():
    result = train_models(force=True)
    _state["artifact"] = result["artifact"]
    _state["metrics"] = result["metrics"]
    return jsonify({"status": "retrained", "metrics": _state["metrics"]})


def main():
    parser = argparse.ArgumentParser(description="SpamShield ML server")
    parser.add_argument("--train-only", action="store_true", help="Train models and exit")
    parser.add_argument("--retrain", action="store_true", help="Force retrain on startup")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    if args.train_only:
        print("Training models…")
        train_models(force=True)
        print(f"Saved to {BASE_DIR / 'models'}")
        return

    print("Loading / training models (first run may take ~30s)…")
    _ensure_models(force=args.retrain)
    m = _state.get("metrics", {})
    if m:
        svm = m.get("svm", {})
        ann = m.get("ann", {})
        print(f"  SVM accuracy: {svm.get('accuracy', 0):.1%}")
        print(f"  ANN accuracy: {ann.get('accuracy', 0):.1%}")
        print(f"  Dataset: {m.get('dataset', {}).get('source', 'unknown')}")

    print(f"\n  Open in browser: http://{args.host}:{args.port}\n")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
