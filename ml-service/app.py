"""
PSL Win Predictor ML service (Flask).

Internal model service called by the PHP REST API (backend container). The browser never
talks to it directly: Angular -> Nginx -> PHP -> Flask.

    GET  /                  welcome message
    GET  /health            service and model status
    GET  /model             model description and its PSL 2026 test metrics
    GET  /matches/<id>      ball-by-ball chase win probability for one PSL 2026 match
    POST /predict           {"features": {...38 features...}} -> win probability

Model: LightGBM, setting S4 of the paper (IPL + earlier PSL seasons, 30 paper features
+ 7 chase-state features + league flag), exported by ml/export_model.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import pandas as pd
from flask import Flask, jsonify, request

HERE = Path(__file__).resolve().parent
META = json.loads((HERE / "model" / "meta.json").read_text())
FEATURES = META["features"]
BOOSTER = lgb.Booster(model_file=str(HERE / "model" / "model.txt"))   # loaded once per worker
BALLS = pd.read_csv(HERE / "data" / "psl_2026_features.csv")
MATCHES = pd.read_csv(HERE / "data" / "psl_2026_matches.csv")

app = Flask(__name__)


@app.get("/")
def home():
    return jsonify({"message": "PSL Win Predictor Flask ML service",
                    "endpoints": ["/health", "/model", "/matches/<id>", "/predict"]})


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "flask", "model_loaded": True,
                    "model": META["model"]})


@app.get("/model")
def model_info():
    return jsonify({k: META[k] for k in ("model", "setting", "train", "train_rows", "test",
                                         "test_metrics")} | {"n_features": len(FEATURES)})


@app.get("/matches/<int:match_id>")
def match_curve(match_id: int):
    info = MATCHES[MATCHES["id"] == match_id]
    rows = BALLS[BALLS["match_id"] == match_id].sort_values("balls_played")
    if info.empty or rows.empty:
        return jsonify({"error": f"Match {match_id} not found"}), 404
    prob = BOOSTER.predict(rows[FEATURES])
    info = info.iloc[0]
    actual_chase_won = int(rows["result"].iloc[0])
    correct_balls = int(((prob >= 0.5).astype(int) == actual_chase_won).sum())
    curve = [{"ball": int(r.balls_played), "over": int(r.over), "score": int(r.present_score),
              "wickets_left": int(r.wickets_left), "target": int(r.target),
              "runs_needed": int(r.runs_needed), "win_probability": round(float(p), 4)}
             for r, p in zip(rows.itertuples(), prob)]
    return jsonify({
        "match_id": match_id, "date": info["date"], "venue": info["venue"],
        "chasing_team": info["chasing_team"],
        "defending_team": info["team2"] if info["team1"] == info["chasing_team"] else info["team1"],
        "winner": info["winner"], "chase_won": bool(actual_chase_won),
        "balls_predicted_correctly": correct_balls, "balls": len(curve),
        "accuracy_this_match": round(100 * correct_balls / len(curve), 1),
        "curve": curve, "model_service": "flask",
    })


@app.post("/predict")
def predict():
    data = request.get_json(silent=True)
    feats = data.get("features") if isinstance(data, dict) else None
    if not isinstance(feats, dict):
        return jsonify({"error": "Send JSON like {\"features\": {\"runs_needed\": 40, ...}}",
                        "required_features": FEATURES}), 400
    missing = [f for f in FEATURES if f not in feats]
    if missing:
        return jsonify({"error": "Missing features", "missing": missing}), 400
    try:
        row = pd.DataFrame([[float(feats[f]) for f in FEATURES]], columns=FEATURES)
    except (TypeError, ValueError):
        return jsonify({"error": "All feature values must be numbers"}), 400
    p = float(BOOSTER.predict(row)[0])
    return jsonify({"win_probability": round(p, 4),
                    "prediction": "chasing team wins" if p >= 0.5 else "defending team wins",
                    "model_service": "flask"})


if __name__ == "__main__":       # local run: python app.py  (Docker uses gunicorn)
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
