"""Guard against the download/falclient <-> pipeline API desync recurring."""

from __future__ import annotations

import inspect

from t2v import download, falclient


def test_download_exposes_pipeline_api():
    for name in (
        "save_result",
        "timestamp",
        "slugify",
        "extract_image_url",
        "extract_video_url",
        "download",
        "write_sidecar",
    ):
        assert hasattr(download, name), f"download.{name} is missing"


def test_falclient_exposes_pipeline_api():
    assert hasattr(falclient, "upload_file"), "falclient.upload_file is missing"
    assert "label" in inspect.signature(falclient.run).parameters
