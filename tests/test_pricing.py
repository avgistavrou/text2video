"""Cost estimates and live-price failure reasons."""

from __future__ import annotations

import pytest
import requests

from t2v.models import get_video_model
from t2v.pricing import estimate_video_cost, fetch_live_prices, resolve_video_cost


@pytest.mark.parametrize(
    "key,duration,expected",
    [
        ("kling-turbo", 5, 0.35),
        ("wan", 5, 0.10),  # flat per video
        ("ltx2", 5, 0.30),
        ("hailuo", 6, 0.28),
    ],
)
def test_estimate_video_cost(key, duration, expected):
    assert estimate_video_cost(get_video_model(key), duration=duration).cost == pytest.approx(expected)


def test_resolve_video_cost_prefers_live_per_second():
    model = get_video_model("hailuo")  # registry: flat $0.28
    live = {model.i2v_endpoint: {"price": 0.045, "unit": "second"}}
    line = resolve_video_cost(
        model, duration=10, endpoint_id=model.i2v_endpoint, live_prices=live
    )
    assert line.cost == pytest.approx(0.45)  # 0.045 * 10s, not flat 0.28


def test_resolve_video_cost_live_flat_video_unit():
    model = get_video_model("wan")
    live = {model.i2v_endpoint: {"price": 0.10, "unit": "video"}}
    line = resolve_video_cost(
        model, duration=5, endpoint_id=model.i2v_endpoint, live_prices=live
    )
    assert line.cost == pytest.approx(0.10)


def test_resolve_video_cost_falls_back_to_registry():
    model = get_video_model("kling-turbo")
    line = resolve_video_cost(
        model, duration=5, endpoint_id=model.t2v_endpoint, live_prices=None
    )
    assert line.cost == pytest.approx(0.35)


def test_fetch_live_prices_no_key():
    prices, reason = fetch_live_prices("https://x", ["fal-ai/flux/dev"], None)
    assert prices == {}
    assert reason == "no FAL_KEY set"


def test_fetch_live_prices_request_error(monkeypatch):
    def boom(*args, **kwargs):
        raise requests.ConnectionError("nope")

    monkeypatch.setattr(requests, "get", boom)
    prices, reason = fetch_live_prices("https://x", ["fal-ai/flux/dev"], "dummy-key")
    assert prices == {}
    assert reason is not None and "request failed" in reason
