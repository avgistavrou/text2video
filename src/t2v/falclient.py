"""Thin wrapper around fal_client.subscribe with progress logging."""

from __future__ import annotations

from typing import Any

from rich.console import Console

console = Console()


class FalError(RuntimeError):
    pass


def _on_queue_update(update: Any) -> None:
    import fal_client

    if isinstance(update, fal_client.InProgress):
        for log in getattr(update, "logs", None) or []:
            msg = log.get("message") if isinstance(log, dict) else str(log)
            if msg:
                console.log(f"[dim]fal[/dim] {msg}")


def run(endpoint_id: str, arguments: dict, *, with_logs: bool = True) -> dict:
    """Call a fal endpoint synchronously and return the result dict."""
    try:
        import fal_client
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise FalError("fal-client is not installed. Run: pip install fal-client") from exc

    try:
        result = fal_client.subscribe(
            endpoint_id,
            arguments=arguments,
            with_logs=with_logs,
            on_queue_update=_on_queue_update if with_logs else None,
        )
    except Exception as exc:  # fal raises various error types
        raise FalError(f"fal call to '{endpoint_id}' failed: {exc}") from exc

    if not isinstance(result, dict):
        raise FalError(f"Unexpected result type from '{endpoint_id}': {type(result)}")
    return result


def upload_image(path: str) -> str:
    """Upload a local image to fal storage and return its URL (for i2v)."""
    try:
        import fal_client
    except ImportError as exc:  # pragma: no cover
        raise FalError("fal-client is not installed. Run: pip install fal-client") from exc

    try:
        return fal_client.upload_file(path)
    except Exception as exc:
        raise FalError(f"Failed to upload image '{path}': {exc}") from exc
