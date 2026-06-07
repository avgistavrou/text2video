"""Extract result URLs, download media, and write run-metadata sidecars."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests


def slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (slug[:max_len].rstrip("-")) or "clip"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def extract_video_url(result: dict[str, Any]) -> str:
    """Pull a video URL out of a fal result, tolerating a few shapes."""
    video = result.get("video")
    if isinstance(video, dict) and video.get("url"):
        return video["url"]
    if isinstance(video, str):
        return video
    videos = result.get("videos")
    if isinstance(videos, list) and videos:
        first = videos[0]
        if isinstance(first, dict) and first.get("url"):
            return first["url"]
        if isinstance(first, str):
            return first
    if result.get("url"):
        return result["url"]
    raise KeyError(f"No video URL found in result keys: {list(result)}")


def extract_image_url(result: dict[str, Any]) -> str:
    images = result.get("images")
    if isinstance(images, list) and images:
        first = images[0]
        if isinstance(first, dict) and first.get("url"):
            return first["url"]
        if isinstance(first, str):
            return first
    image = result.get("image")
    if isinstance(image, dict) and image.get("url"):
        return image["url"]
    if isinstance(image, str):
        return image
    raise KeyError(f"No image URL found in result keys: {list(result)}")


def download(url: str, dest: Path, timeout: float = 300.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    fh.write(chunk)
    return dest


def write_sidecar(media_path: Path, metadata: dict[str, Any]) -> Path:
    sidecar = media_path.with_suffix(media_path.suffix + ".json")
    metadata = {"created_at": datetime.now(timezone.utc).isoformat(), **metadata}
    sidecar.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return sidecar


def save_result(
    *,
    url: str,
    output_dir: Path,
    stem: str,
    suffix: str,
    meta: dict[str, Any],
) -> tuple[Path, Path]:
    """Download a result URL to ``output_dir/stem+suffix`` and write its sidecar.

    Returns ``(media_path, sidecar_path)``.
    """
    dest = Path(output_dir) / f"{stem}{suffix}"
    media = download(url, dest)
    sidecar = write_sidecar(media, meta)
    return media, sidecar
