"""Tests for the Flask ML service.  Run from the repository root:  python -m pytest -q ml-service/tests"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import BALLS, FEATURES, MATCHES, META, app  # noqa: E402


@pytest.fixture()
def client():
    app.config["TESTING"] = True
    return app.test_client()


def test_home_and_health(client):
    assert client.get("/").status_code == 200
    body = client.get("/health").get_json()
    assert body["status"] == "ok" and body["service"] == "flask"


def test_model_info(client):
    m = client.get("/model").get_json()
    assert m["n_features"] == 38
    assert m["test_metrics"]["Accuracy"] > 70


def test_match_curve(client):
    mid = int(MATCHES["id"].iloc[0])
    r = client.get(f"/matches/{mid}").get_json()
    assert r["balls"] == len(r["curve"]) > 0
    assert all(0 <= b["win_probability"] <= 1 for b in r["curve"])
    assert r["model_service"] == "flask"


def test_unknown_match(client):
    assert client.get("/matches/1").status_code == 404


def test_curve_reproduces_reported_accuracy(client):
    """All PSL 2026 balls together must give the accuracy stored in meta.json."""
    correct = total = 0
    for mid in MATCHES["id"]:
        r = client.get(f"/matches/{int(mid)}").get_json()
        correct += r["balls_predicted_correctly"]
        total += r["balls"]
    assert total == len(BALLS)
    assert 100 * correct / total == pytest.approx(META["test_metrics"]["Accuracy"], abs=0.01)


def test_predict_manual(client):
    feats = BALLS.iloc[0][FEATURES].to_dict()
    r = client.post("/predict", data=json.dumps({"features": feats}),
                    content_type="application/json").get_json()
    assert 0 <= r["win_probability"] <= 1


@pytest.mark.parametrize("body", [{}, {"features": {"runs_needed": 10}}, {"features": "x"}])
def test_bad_input(client, body):
    r = client.post("/predict", data=json.dumps(body), content_type="application/json")
    assert r.status_code == 400


def test_non_numeric_feature(client):
    feats = {f: 1 for f in FEATURES} | {"runs_needed": "many"}
    r = client.post("/predict", data=json.dumps({"features": feats}), content_type="application/json")
    assert r.status_code == 400
