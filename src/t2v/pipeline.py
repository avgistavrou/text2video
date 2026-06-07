"""Orchestrate keyframe -> image-to-video, or direct text-to-video."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import download, falclient
from .models import (
    ImageModel,
    VideoModel,
    get_image_model,
    get_video_model,
    image_size_for,
)
from .pricing import resolve_image_cost, resolve_video_cost


@dataclass
class JobSpec:
    prompt: str
    video_model_key: str
    image_model_key: str
    keyframe: bool = True
    duration: int = 5
    aspect: str = "16:9"
    from_image: Path | None = None

    @property
    def uses_image_to_video(self) -> bool:
        """True when we feed the video model an image (keyframe or --from-image)."""
        return bool(self.from_image) or self.keyframe


@dataclass
class JobResult:
    video_path: Path
    estimated_cost: float
    image_path: Path | None = None
    sidecars: list[Path] = field(default_factory=list)


def _clamp_duration(model: VideoModel, duration: int) -> int:
    if not model.durations:
        return duration
    return min(model.durations, key=lambda d: abs(d - duration))


def estimate(spec: JobSpec, live_prices: dict[str, dict] | None = None) -> float:
    """Estimated USD cost for a job (keyframe + video, or video only).

    When ``live_prices`` is supplied (``{endpoint_id: {...}}`` from
    :func:`pricing.fetch_live_prices`), the relevant endpoints are reconciled
    against live fal pricing; otherwise the static registry is used.
    """
    video_model = get_video_model(spec.video_model_key)
    duration = _clamp_duration(video_model, spec.duration)
    endpoint = video_model.endpoint_for(image_to_video=spec.uses_image_to_video)

    total = resolve_video_cost(
        video_model, duration=duration, endpoint_id=endpoint, live_prices=live_prices
    ).cost

    # A keyframe is only generated when animating and no image was supplied.
    if spec.keyframe and not spec.from_image:
        total += resolve_image_cost(
            get_image_model(spec.image_model_key), live_prices=live_prices
        ).cost
    return round(total, 4)


def _build_image_payload(model: ImageModel, prompt: str, aspect: str) -> dict:
    payload: dict[str, Any] = {"prompt": prompt, "num_images": 1}
    if model.aspect_as_size:
        payload[model.aspect_param] = image_size_for(aspect)
    else:
        payload[model.aspect_param] = aspect
    payload.update(model.extra_params)
    return payload


def _build_video_payload(
    model: VideoModel,
    prompt: str,
    duration: int,
    aspect: str,
    image_url: str | None,
) -> dict:
    payload: dict[str, Any] = {"prompt": prompt, **model.extra_params}
    if image_url is not None:
        payload[model.image_param] = image_url
    # Some endpoints (e.g. Wan turbo) are resolution-driven and reject `duration`.
    if model.sends_duration:
        if model.duration_as_str:
            payload["duration"] = f"{duration}{model.duration_suffix}"
        else:
            payload["duration"] = duration
    # i2v endpoints derive aspect from the source image (Wan i2v defaults
    # aspect_ratio="auto"); only send aspect when the endpoint exposes the param
    # AND we are not supplying an image. NOTE: if a future i2v endpoint ignores
    # the source image's aspect and defaults to 16:9, vertical output would be
    # wrong here — revisit per-model if that surfaces.
    if model.aspect_param and image_url is None:
        payload[model.aspect_param] = aspect
    return payload


def generate_image_only(
    image_model_key: str,
    prompt: str,
    aspect: str,
    out_dir: Path,
    live_prices: dict[str, dict] | None = None,
) -> tuple[Path, Path]:
    """Generate a single keyframe image and save it + a metadata sidecar."""
    model = get_image_model(image_model_key)
    payload = _build_image_payload(model, prompt, aspect)
    result = falclient.run(model.endpoint_id, payload, label="image")
    url = download.extract_image_url(result)
    if not url:
        raise RuntimeError(f"No image URL in fal result: {result!r}")
    stem = f"{download.timestamp()}-{download.slugify(prompt)}-keyframe"
    cost = resolve_image_cost(model, live_prices=live_prices).cost
    media, sidecar = download.save_result(
        url=url,
        output_dir=out_dir,
        stem=stem,
        suffix=".png",
        meta={
            "type": "keyframe",
            "prompt": prompt,
            "model": model.key,
            "endpoint": model.endpoint_id,
            "aspect": aspect,
            "params": payload,
            "estimated_cost_usd": round(cost, 4),
        },
    )
    return media, sidecar


def run_job(
    spec: JobSpec, out_dir: Path, live_prices: dict[str, dict] | None = None
) -> JobResult:
    """Run a job end-to-end and return paths + estimated cost.

    Paths:
      - ``from_image`` set      -> upload + image-to-video
      - ``keyframe`` True       -> Flux keyframe -> image-to-video (default)
      - ``keyframe`` False      -> direct text-to-video
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    video_model = get_video_model(spec.video_model_key)
    duration = _clamp_duration(video_model, spec.duration)

    sidecars: list[Path] = []
    image_path: Path | None = None
    image_url: str | None = None
    est_cost = 0.0

    if spec.from_image is not None:
        image_url = falclient.upload_file(str(spec.from_image))
    elif spec.keyframe:
        image_path, kf_sidecar = generate_image_only(
            spec.image_model_key, spec.prompt, spec.aspect, out_dir, live_prices
        )
        sidecars.append(kf_sidecar)
        est_cost += resolve_image_cost(
            get_image_model(spec.image_model_key), live_prices=live_prices
        ).cost
        image_url = falclient.upload_file(str(image_path))

    image_to_video = image_url is not None
    endpoint = video_model.endpoint_for(image_to_video=image_to_video)
    if endpoint is None:
        mode = "image-to-video" if image_to_video else "text-to-video"
        raise RuntimeError(
            f"Model '{video_model.key}' has no {mode} endpoint. "
            f"Pick another with --model (see `t2v models`)."
        )

    payload = _build_video_payload(video_model, spec.prompt, duration, spec.aspect, image_url)
    result = falclient.run(endpoint, payload, label="video")
    url = download.extract_video_url(result)
    if not url:
        raise RuntimeError(f"No video URL in fal result: {result!r}")

    est_cost += resolve_video_cost(
        video_model, duration=duration, endpoint_id=endpoint, live_prices=live_prices
    ).cost

    stem = f"{download.timestamp()}-{download.slugify(spec.prompt)}"
    media, sidecar = download.save_result(
        url=url,
        output_dir=out_dir,
        stem=stem,
        suffix=".mp4",
        meta={
            "type": "video",
            "prompt": spec.prompt,
            "model": video_model.key,
            "endpoint": endpoint,
            "duration": duration,
            "aspect": spec.aspect,
            "image_to_video": image_to_video,
            "source_image": str(spec.from_image) if spec.from_image else (str(image_path) if image_path else None),
            "params": payload,
            "estimated_cost_usd": round(est_cost, 4),
        },
    )
    sidecars.append(sidecar)

    return JobResult(
        video_path=media,
        estimated_cost=round(est_cost, 4),
        image_path=image_path,
        sidecars=sidecars,
    )
