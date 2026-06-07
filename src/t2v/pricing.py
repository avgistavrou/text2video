"""Cost estimation and (optional) live price lookup from fal."""

from __future__ import annotations

from dataclasses import dataclass

import requests

from .models import ImageModel, PriceMode, VideoModel


@dataclass(frozen=True)
class CostLine:
    label: str
    detail: str
    cost: float


def estimate_image_cost(model: ImageModel, num_images: int = 1) -> CostLine:
    cost = model.price * num_images
    return CostLine(
        label=model.label,
        detail=f"{num_images} image(s) @ ${model.price:.4f}",
        cost=cost,
    )


def estimate_video_cost(
    model: VideoModel,
    *,
    duration: int,
    width: int,
    height: int,
) -> CostLine:
    if model.price_mode is PriceMode.PER_SECOND:
        cost = model.price * duration
        detail = f"{duration}s @ ${model.price:.4f}/s"
    elif model.price_mode is PriceMode.PER_GENERATION:
        cost = model.price
        detail = f"flat ${model.price:.4f}/clip"
    elif model.price_mode is PriceMode.PER_MEGAPIXEL:
        megapixels = (width * height * model.fps * duration) / 1_000_000
        cost = model.price * megapixels
        detail = (
            f"{megapixels:.1f} MP "
            f"({width}x{height} x {model.fps}fps x {duration}s) @ ${model.price:.4f}/MP"
        )
    else:  # PER_IMAGE shouldn't apply to video, but stay defensive.
        cost = model.price
        detail = f"flat ${model.price:.4f}"
    return CostLine(label=model.label, detail=detail, cost=cost)


def fetch_live_prices(
    pricing_url: str,
    endpoint_ids: list[str],
    fal_key: str | None,
    timeout: float = 15.0,
) -> dict[str, dict]:
    """Best-effort live price lookup. Returns {endpoint_id: {price, unit}}.

    Never raises: on any failure returns an empty dict so callers fall back to
    the static registry prices.
    """
    if not endpoint_ids:
        return {}
    headers = {"Authorization": f"Key {fal_key}"} if fal_key else {}
    params = [("endpoint_id", eid) for eid in endpoint_ids]
    try:
        resp = requests.get(pricing_url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError):
        return {}

    out: dict[str, dict] = {}
    for item in payload.get("prices", []):
        eid = item.get("endpoint_id")
        if eid:
            out[eid] = {
                "price": item.get("unit_price"),
                "unit": item.get("unit"),
                "currency": item.get("currency", "USD"),
            }
    return out
