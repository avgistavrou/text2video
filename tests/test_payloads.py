"""Lock in model-specific payload shapes (param names, duration formats).

These mirror the fal input schemas verified against the model docs, so a future
registry edit that breaks a param name/format fails loudly here instead of at a
paid round-trip.
"""

from __future__ import annotations

from t2v.models import get_image_model, get_video_model
from t2v.pipeline import _build_image_payload, _build_video_payload


def _video(key, *, image_url=None, duration=5):
    return _build_video_payload(
        get_video_model(key), "a prompt", duration, "16:9", image_url
    )


def test_flux_image_uses_image_size():
    p = _build_image_payload(get_image_model("flux-dev"), "cat", "16:9")
    assert p["image_size"] == "landscape_16_9"
    assert "aspect_ratio" not in p


def test_seedream_image_uses_aspect_ratio():
    p = _build_image_payload(get_image_model("seedream"), "cat", "9:16")
    assert p["aspect_ratio"] == "9:16"
    assert "image_size" not in p


def test_kling_turbo_t2v_sends_aspect_and_string_duration():
    p = _video("kling-turbo")
    assert p["duration"] == "5"
    assert p["aspect_ratio"] == "16:9"
    assert "image_url" not in p


def test_kling_turbo_i2v_omits_aspect_and_sets_image_url():
    p = _video("kling-turbo", image_url="https://x/i.png")
    assert p["image_url"] == "https://x/i.png"
    assert p["duration"] == "5"
    assert "aspect_ratio" not in p  # i2v derives aspect from the source image


def test_kling3_pro_uses_start_image_url():
    p = _video("kling3-pro", image_url="https://x/i.png")
    assert p["start_image_url"] == "https://x/i.png"
    assert "image_url" not in p


def test_ltx2_duration_has_seconds_suffix():
    assert _video("ltx2")["duration"] == "5s"


def test_hailuo_duration_is_string_six():
    p = _video("hailuo", duration=6)
    assert p["duration"] == "6"


def test_wan_omits_duration_and_is_resolution_driven():
    p = _video("wan", image_url="https://x/i.png")
    assert "duration" not in p  # turbo endpoints reject it
    assert p["image_url"] == "https://x/i.png"
