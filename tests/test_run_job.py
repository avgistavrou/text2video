"""End-to-end run_job / generate_image_only with fal + network mocked out."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from t2v import download, falclient
from t2v.pipeline import JobSpec, generate_image_only, run_job


@pytest.fixture
def mocked(monkeypatch):
    def fake_run(endpoint, arguments, *, with_logs=True, label=None):
        if label == "image":
            return {"images": [{"url": "https://example.test/img.png"}]}
        return {"video": {"url": "https://example.test/clip.mp4"}}

    def fake_upload(path):
        return "https://example.test/uploaded"

    def fake_download(url, dest, timeout=300.0):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"stub-media")
        return dest

    monkeypatch.setattr(falclient, "run", fake_run)
    monkeypatch.setattr(falclient, "upload_file", fake_upload)
    monkeypatch.setattr(download, "download", fake_download)


def test_generate_image_only(mocked, tmp_path):
    media, sidecar = generate_image_only("flux-dev", "a cinematic cat", "16:9", tmp_path)
    assert media.exists() and media.suffix == ".png"
    assert sidecar.exists()
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert data["prompt"] == "a cinematic cat"
    assert data["type"] == "keyframe"


def test_run_job_keyframe(mocked, tmp_path):
    spec = JobSpec(
        prompt="neon city",
        video_model_key="kling-turbo",
        image_model_key="flux-dev",
        keyframe=True,
        duration=5,
        aspect="16:9",
    )
    res = run_job(spec, tmp_path)
    assert res.video_path.exists() and res.video_path.suffix == ".mp4"
    assert res.image_path is not None and res.image_path.exists()
    assert res.estimated_cost == pytest.approx(0.375)  # 0.35 video + 0.025 keyframe
    assert res.sidecars and all(s.exists() for s in res.sidecars)


def test_run_job_no_keyframe(mocked, tmp_path):
    spec = JobSpec(
        prompt="coffee pour",
        video_model_key="wan",
        image_model_key="flux-dev",
        keyframe=False,
        duration=5,
        aspect="16:9",
    )
    res = run_job(spec, tmp_path)
    assert res.video_path.exists()
    assert res.image_path is None
    assert res.estimated_cost == pytest.approx(0.10)  # wan turbo: flat $0.10/video


def test_run_job_from_image(mocked, tmp_path):
    seed = tmp_path / "seed.png"
    seed.write_bytes(b"x")
    spec = JobSpec(
        prompt="slow dolly",
        video_model_key="kling-turbo",
        image_model_key="flux-dev",
        keyframe=False,
        duration=5,
        aspect="16:9",
        from_image=seed,
    )
    res = run_job(spec, tmp_path)
    assert res.video_path.exists()
    # No keyframe generated; cost is video-only.
    assert res.estimated_cost == pytest.approx(0.35)
