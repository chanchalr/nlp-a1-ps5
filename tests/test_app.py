"""Endpoint tests for the Flask app, driving the real /api/check route."""

from __future__ import annotations

import pytest

import app as app_module


@pytest.fixture
def client():
    app_module._checkers.clear()
    return app_module.app.test_client()


def test_api_check__defaults_to_strategy_one(client):
    resp = client.post("/api/check", json={"text": "The docter gave me medecine."})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["corrected_text"] == "The doctor gave me medicine."
    # No knowledge graph is loaded when the flag is absent.
    assert app_module._checkers[False].kg_enhancer is None


def test_api_check__enable_kg_flag_loads_the_graph(client):
    resp = client.post("/api/check", json={"text": "The docter gave me medecine.", "enable_kg": True})
    assert resp.status_code == 200
    # Strategy 2 builds a separate, KG-enabled engine.
    assert app_module._checkers[True].kg_enhancer is not None


def test_get_checker__caches_one_engine_per_strategy(client):
    first = app_module._get_checker(enable_kg=False)
    second = app_module._get_checker(enable_kg=False)
    assert first is second
    assert app_module._get_checker(enable_kg=True) is not first
