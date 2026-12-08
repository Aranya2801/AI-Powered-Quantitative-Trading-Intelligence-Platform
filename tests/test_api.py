import json

import pytest
from fastapi.testclient import TestClient

import quantai.api as api


@pytest.fixture
def client(stock_dir, tmp_path, monkeypatch):
    results = tmp_path / "results"
    results.mkdir()
    (results / "latest_regime.json").write_text(json.dumps({"date": "2025-12-19", "p_calm_2state": 0.7}))
    monkeypatch.setattr(api, "DATA_DIR", stock_dir)
    monkeypatch.setattr(api, "RESULTS_DIR", results)
    api._available.cache_clear()
    api._returns.cache_clear()
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "tickers_cached": 3}


def test_optimize(client):
    r = client.post("/portfolio/optimize", json={"tickers": ["aaa", "BBB", "CCC"], "method": "risk_parity"})
    assert r.status_code == 200
    body = r.json()
    assert sum(body["weights"].values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(body["risk_contributions"].values()) == pytest.approx(1.0, abs=1e-5)


def test_optimize_rejects_unknown_ticker_and_method(client):
    assert client.post("/portfolio/optimize", json={"tickers": ["AAA", "ZZZ"]}).status_code == 404
    assert client.post("/portfolio/optimize", json={"tickers": ["AAA", "BBB"], "method": "yolo"}).status_code == 422


def test_regime(client):
    assert client.get("/regime/latest").json()["p_calm_2state"] == 0.7
