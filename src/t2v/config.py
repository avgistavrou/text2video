"""Environment + runtime settings."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

# Load .env from CWD (and parents) once. Real environment variables win.
load_dotenv(override=False)

# Pipeline defaults (overridable per-command via CLI flags).
DEFAULT_DURATION = 5
DEFAULT_VIDEO_MODEL = "kling-turbo"
DEFAULT_IMAGE_MODEL = "flux-dev"
DEFAULT_ASPECT = "16:9"
DEFAULT_MAX_COST = 0.50
DEFAULT_OUTPUT_DIR = "outputs"
# fal Platform API for model pricing. Note: may require an Admin-scoped key.
DEFAULT_PRICING_URL = "https://api.fal.ai/v1/models/pricing"


@dataclass(frozen=True)
class Settings:
    fal_key: str | None
    output_dir: Path
    pricing_url: str

    @property
    def has_key(self) -> bool:
        return bool(self.fal_key)


def load_settings() -> Settings:
    """Read settings from the environment. Never raises on a missing key."""
    return Settings(
        fal_key=os.environ.get("FAL_KEY") or None,
        output_dir=Path(os.environ.get("T2V_OUTPUT_DIR", DEFAULT_OUTPUT_DIR)),
        pricing_url=os.environ.get("T2V_PRICING_URL", DEFAULT_PRICING_URL),
    )


def ensure_fal_env(settings: Settings) -> None:
    """Make sure fal_client can read FAL_KEY from the environment."""
    if settings.fal_key:
        os.environ.setdefault("FAL_KEY", settings.fal_key)


# --- ffmpeg / ffprobe discovery -------------------------------------------
# They may be installed but not on PATH (e.g. via winget). Resolution order:
#   1. T2V_FFMPEG / T2V_FFPROBE env override
#   2. PATH (shutil.which)
#   3. known winget install location (Gyan.FFmpeg)

_WINGET_FFMPEG_GLOB = (
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "Microsoft"
    / "WinGet"
    / "Packages"
)


def _find_binary(name: str, env_var: str) -> str | None:
    override = os.environ.get(env_var)
    if override and Path(override).exists():
        return override

    found = shutil.which(name)
    if found:
        return found

    exe = f"{name}.exe" if os.name == "nt" else name
    if _WINGET_FFMPEG_GLOB.exists():
        matches = sorted(_WINGET_FFMPEG_GLOB.glob(f"*FFmpeg*/**/bin/{exe}"))
        if matches:
            return str(matches[-1])
    return None


def find_ffmpeg() -> str:
    binary = _find_binary("ffmpeg", "T2V_FFMPEG")
    if binary is None:
        raise FileNotFoundError(
            "ffmpeg not found. Install it (e.g. `winget install Gyan.FFmpeg`) "
            "or set T2V_FFMPEG to the ffmpeg executable path."
        )
    return binary


def find_ffprobe() -> str:
    binary = _find_binary("ffprobe", "T2V_FFPROBE")
    if binary is None:
        raise FileNotFoundError(
            "ffprobe not found. Install ffmpeg (e.g. `winget install Gyan.FFmpeg`) "
            "or set T2V_FFPROBE to the ffprobe executable path."
        )
    return binary
