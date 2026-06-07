"""Thin wrapper around fal_client.subscribe with progress logging."""

from __future__ import annotations

from typing import Any

from rich.console import Console

console = Console()


class FalError(RuntimeError):
    pass


def _make_on_queue_update(label: str | None):
    prefix = f"fal:{label}" if label else "fal"

    def _on_queue_update(update: Any) -> None:
        import fal_client

        if isinstance(update, fal_client.InProgress):
            for log in getattr(update, "logs", None) or []:
                msg = log.get("message") if isinstance(log, dict) else str(log)
                if msg:
                    console.log(f"[dim]{prefix}[/dim] {msg}")

    return _on_queue_update


def run(
    endpoint_id: str,
    arguments: dict,
    *,
    with_logs: bool = True,
    label: str | None = None,
) -> dict:
    """Call a fal endpoint synchronously and return the result dict.

    ``label`` is used only to tag progress/error output (e.g. "image", "video").
    """
    try:
        import fal_client
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise FalError("fal-client is not installed. Run: pip install fal-client") from exc

    what = f"{label} call to '{endpoint_id}'" if label else f"call to '{endpoint_id}'"
    try:
        result = fal_client.subscribe(
            endpoint_id,
            arguments=arguments,
            with_logs=with_logs,
            on_queue_update=_make_on_queue_update(label) if with_logs else None,
        )
    except Exception as exc:  # fal raises various error types
        raise FalError(f"fal {what} failed: {exc}") from exc

    if not isinstance(result, dict):
        raise FalError(f"Unexpected result type from {what}: {type(result)}")
    return result


def upload_file(path: str) -> str:
    """Upload a local file (e.g. a keyframe image) to fal storage; return its URL."""
    try:
        import fal_client
    except ImportError as exc:  # pragma: no cover
        raise FalError("fal-client is not installed. Run: pip install fal-client") from exc

    try:
        return fal_client.upload_file(path)
    except Exception as exc:
        raise FalError(f"Failed to upload file '{path}': {exc}") from exc
