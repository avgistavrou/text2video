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


def estimate_video_cost(model: VideoModel, *, duration: int) -> CostLine:
    if model.price_mode is PriceMode.PER_SECOND:
        cost = model.price * duration
        detail = f"{duration}s @ ${model.price:.4f}/s"
    elif model.price_mode is PriceMode.PER_GENERATION:
        cost = model.price
        detail = f"flat ${model.price:.4f}/clip"
    else:  # PER_IMAGE shouldn't apply to video, but stay defensive.
        cost = model.price
        detail = f"flat ${model.price:.4f}"
    return CostLine(label=model.label, detail=detail, cost=cost)


_PER_SECOND_UNITS = {"second", "seconds", "video_second", "video second"}
_FLAT_UNITS = {"video", "videos", "generation", "request", "compute"}
_IMAGE_UNITS = {"image", "images", "megapixel", "megapixels"}


def _cost_from_live(unit: str | None, price: float, duration: int) -> float:
    """Compute a cost from a live (unit_price, unit) pair."""
    key = (unit or "").strip().lower()
    if key in _PER_SECOND_UNITS:
        return price * duration
    # video / generation / image / unknown -> treat as flat per call.
    return price


def resolve_video_cost(
    model: VideoModel,
    *,
    duration: int,
    endpoint_id: str | None = None,
    live_prices: dict[str, dict] | None = None,
) -> CostLine:
    """Live price for ``endpoint_id`` when available, else the registry estimate."""
    if live_prices and endpoint_id:
        entry = live_prices.get(endpoint_id)
        if entry and entry.get("price") is not None:
            price = float(entry["price"])
            unit = entry.get("unit")
            cost = _cost_from_live(unit, price, duration)
            return CostLine(
                label=model.label,
                detail=f"live ${price:.4f}/{unit or 'call'}",
                cost=cost,
            )
    return estimate_video_cost(model, duration=duration)


def resolve_image_cost(
    model: ImageModel,
    *,
    live_prices: dict[str, dict] | None = None,
    num_images: int = 1,
) -> CostLine:
    if live_prices:
        entry = live_prices.get(model.endpoint_id)
        if entry and entry.get("price") is not None:
            price = float(entry["price"])
            unit = entry.get("unit")
            return CostLine(
                label=model.label,
                detail=f"live ${price:.4f}/{unit or 'image'} x{num_images}",
                cost=price * num_images,
            )
    return estimate_image_cost(model, num_images=num_images)


def fetch_live_prices(
    pricing_url: str,
    endpoint_ids: list[str],
    fal_key: str | None,
    timeout: float = 15.0,
) -> tuple[dict[str, dict], str | None]:
    """Best-effort live price lookup.

    Returns ``(prices, error_reason)``. ``prices`` is ``{endpoint_id: {...}}``;
    ``error_reason`` is ``None`` on success or a short human-readable string so
    callers can distinguish "no key" / "endpoint moved" / "no data" from a
    genuine empty result.
    """
    if not endpoint_ids:
        return {}, "no endpoints requested"
    if not fal_key:
        return {}, "no FAL_KEY set"
    headers = {"Authorization": f"Key {fal_key}"}
    params = [("endpoint_id", eid) for eid in endpoint_ids]
    try:
        resp = requests.get(pricing_url, params=params, headers=headers, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        return {}, f"HTTP {status} from {pricing_url} (an Admin-scoped key may be required)"
    except requests.RequestException as exc:
        return {}, f"request failed: {exc}"
    except ValueError:
        return {}, "response was not valid JSON"

    out: dict[str, dict] = {}
    for item in payload.get("prices", []):
        eid = item.get("endpoint_id")
        if eid:
            out[eid] = {
                "price": item.get("unit_price"),
                "unit": item.get("unit"),
                "currency": item.get("currency", "USD"),
            }
    if not out:
        return {}, "no prices returned for the requested endpoints"
    return out, None
