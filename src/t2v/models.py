"""Model registry: image (keyframe) and video models available on fal.ai.

Endpoint IDs marked ``verify=True`` were best-known at build time but should be
double-checked against https://fal.ai/models (use ``t2v models`` to fetch live
prices, which also surfaces invalid endpoints). The well-confirmed ones default
to ``verify=False``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class PriceMode(str, Enum):
    PER_SECOND = "per_second"          # billed per second of video
    PER_GENERATION = "per_generation"  # flat price per clip
    PER_IMAGE = "per_image"            # flat price per ~1MP image


# Aspect ratio -> (width, height) used for keyframes and cost estimates.
ASPECT_RESOLUTIONS: dict[str, tuple[int, int]] = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (1024, 1024),
    "4:3": (1024, 768),
    "21:9": (1536, 640),
}

# Aspect ratio -> fal image_size keyword used by Flux/Seedream keyframe models.
ASPECT_IMAGE_SIZE: dict[str, str] = {
    "16:9": "landscape_16_9",
    "9:16": "portrait_16_9",
    "1:1": "square_hd",
    "4:3": "landscape_4_3",
    "21:9": "landscape_16_9",
}


@dataclass(frozen=True)
class ImageModel:
    key: str
    label: str
    endpoint_id: str
    price_mode: PriceMode
    price: float
    verify: bool = False
    # Param name for aspect/size, and whether it takes an image_size keyword
    # ("landscape_16_9") vs a raw aspect ratio ("16:9").
    aspect_param: str = "image_size"
    aspect_as_size: bool = True
    extra_params: dict = field(default_factory=dict)


@dataclass(frozen=True)
class VideoModel:
    key: str
    label: str
    price_mode: PriceMode
    price: float
    t2v_endpoint: str | None = None
    i2v_endpoint: str | None = None
    fps: int = 24
    durations: tuple[int, ...] = (5, 10)
    verify: bool = False
    # Some endpoints expect duration as an int, some as a string ("5").
    duration_as_str: bool = False
    # Suffix appended to the duration string, e.g. "s" for LTX ("5s").
    duration_suffix: str = ""
    # Name of the aspect-ratio parameter this endpoint accepts (None = omit it).
    aspect_param: str | None = None
    # Name of the starting-image parameter for image-to-video calls.
    image_param: str = "image_url"
    # Whether the endpoint accepts a `duration` param (some are resolution-only).
    sends_duration: bool = True
    extra_params: dict = field(default_factory=dict)

    def endpoint_for(self, *, image_to_video: bool) -> str | None:
        return self.i2v_endpoint if image_to_video else self.t2v_endpoint


IMAGE_MODELS: dict[str, ImageModel] = {
    "flux-dev": ImageModel(
        key="flux-dev",
        label="FLUX.1 [dev] - balanced cinematic keyframes",
        endpoint_id="fal-ai/flux/dev",
        price_mode=PriceMode.PER_IMAGE,
        price=0.025,
    ),
    "seedream": ImageModel(
        key="seedream",
        label="Seedream V4 - sharp photoreal keyframes",
        endpoint_id="fal-ai/bytedance/seedream/v4/text-to-image",
        price_mode=PriceMode.PER_IMAGE,
        price=0.03,
        aspect_param="aspect_ratio",
        aspect_as_size=False,
    ),
    "flux2-pro": ImageModel(
        key="flux2-pro",
        label="FLUX.2 [pro] - premium keyframes",
        endpoint_id="fal-ai/flux-2-pro",
        price_mode=PriceMode.PER_IMAGE,
        price=0.04,
    ),
}


VIDEO_MODELS: dict[str, VideoModel] = {
    # Balanced default: strong cinematic motion at a mid price.
    "kling-turbo": VideoModel(
        key="kling-turbo",
        label="Kling 2.5 Turbo Pro - balanced cinematic (default)",
        price_mode=PriceMode.PER_SECOND,
        price=0.07,
        t2v_endpoint="fal-ai/kling-video/v2.5-turbo/pro/text-to-video",
        i2v_endpoint="fal-ai/kling-video/v2.5-turbo/pro/image-to-video",
        durations=(5, 10),
        duration_as_str=True,
        aspect_param="aspect_ratio",
    ),
    # Premium tier: top motion/prompt fidelity, higher price.
    "kling3-pro": VideoModel(
        key="kling3-pro",
        label="Kling 3 Pro - premium cinematic",
        price_mode=PriceMode.PER_SECOND,
        price=0.14,
        t2v_endpoint="fal-ai/kling-video/v3/pro/text-to-video",
        i2v_endpoint="fal-ai/kling-video/v3/pro/image-to-video",
        durations=(5, 10),
        duration_as_str=True,
        aspect_param="aspect_ratio",
        image_param="start_image_url",
    ),
    # Tiered flat price: $0.28 per 6s clip, $0.56 per 10s clip (default 6s).
    "hailuo": VideoModel(
        key="hailuo",
        label="Hailuo 02 Standard - fixed price per clip",
        price_mode=PriceMode.PER_GENERATION,
        price=0.28,
        t2v_endpoint="fal-ai/minimax/hailuo-02/standard/text-to-video",
        i2v_endpoint="fal-ai/minimax/hailuo-02/standard/image-to-video",
        durations=(6, 10),
        duration_as_str=True,
    ),
    # Budget open-weight model. Turbo endpoints are flat-priced per video and
    # resolution-driven (no duration param); aspect_ratio defaults to "auto".
    "wan": VideoModel(
        key="wan",
        label="Wan 2.2 A14B Turbo - budget, open weights",
        price_mode=PriceMode.PER_GENERATION,
        price=0.10,
        t2v_endpoint="fal-ai/wan/v2.2-a14b/text-to-video/turbo",
        i2v_endpoint="fal-ai/wan/v2.2-a14b/image-to-video/turbo",
        durations=(5,),
        sends_duration=False,
        aspect_param="aspect_ratio",
    ),
    # Cheapest drafting tier: LTX-2.3 Fast, billed per second (1080p).
    "ltx2": VideoModel(
        key="ltx2",
        label="LTX-2.3 Fast - cheapest drafts",
        price_mode=PriceMode.PER_SECOND,
        price=0.06,
        t2v_endpoint="fal-ai/ltx-2.3/text-to-video/fast",
        i2v_endpoint="fal-ai/ltx-2.3/image-to-video/fast",
        durations=(5, 8),
        duration_as_str=True,
        duration_suffix="s",
    ),
}


def get_video_model(key: str) -> VideoModel:
    try:
        return VIDEO_MODELS[key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown video model '{key}'. Available: {', '.join(VIDEO_MODELS)}"
        ) from exc


def get_image_model(key: str) -> ImageModel:
    try:
        return IMAGE_MODELS[key]
    except KeyError as exc:
        raise KeyError(
            f"Unknown image model '{key}'. Available: {', '.join(IMAGE_MODELS)}"
        ) from exc


def resolution_for(aspect: str) -> tuple[int, int]:
    if aspect not in ASPECT_RESOLUTIONS:
        raise KeyError(
            f"Unknown aspect '{aspect}'. Available: {', '.join(ASPECT_RESOLUTIONS)}"
        )
    return ASPECT_RESOLUTIONS[aspect]


def image_size_for(aspect: str) -> str:
    return ASPECT_IMAGE_SIZE.get(aspect, "landscape_16_9")
