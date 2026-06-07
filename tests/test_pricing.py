"""Cost estimates and live-price failure reasons."""

from __future__ import annotations

import pytest
import requests

from t2v.models import get_video_model
from t2v.pricing import estimate_video_cost, fetch_live_prices


@pytest.mark.parametrize(
    "key,duration,expected",
    [
        ("kling-turbo", 5, 0.35),
        ("wan", 5, 0.50),
        ("ltx2", 5, 0.20),
        ("hailuo", 6, 0.28),
    ],
)
def test_estimate_video_cost(key, duration, expected):
    assert estimate_video_cost(get_video_model(key), duration=duration).cost == pytest.approx(expected)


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
