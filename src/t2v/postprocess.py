"""Local ffmpeg post-processing: stitch clips into one reel.

Uses the ffmpeg filter graph (not the concat demuxer) so clips with differing
resolution/fps/codec are normalised to a single target before joining.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

from rich.console import Console

from .config import find_ffmpeg, find_ffprobe

console = Console()

# A hard cut (plain concat); anything else is treated as an xfade transition.
NO_TRANSITION = "none"
DEFAULT_FPS = 24


class FFmpegError(RuntimeError):
    pass


@dataclass(frozen=True)
class ClipInfo:
    path: Path
    width: int
    height: int
    fps: float
    duration: float


def _parse_fps(rate: str | None) -> float:
    if not rate or rate in ("0/0", "N/A"):
        return float(DEFAULT_FPS)
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            den_f = float(den)
            return float(num) / den_f if den_f else float(DEFAULT_FPS)
        except ValueError:
            return float(DEFAULT_FPS)
    try:
        return float(rate)
    except ValueError:
        return float(DEFAULT_FPS)


def probe(path: Path) -> ClipInfo:
    """Return width, height, fps and duration for a clip's first video stream."""
    ffprobe = find_ffprobe()
    cmd = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,duration",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe failed for {path}:\n{proc.stderr.strip()}")
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise FFmpegError(f"No video stream found in {path}")
    stream = streams[0]
    duration = stream.get("duration") or data.get("format", {}).get("duration")
    try:
        duration_f = float(duration) if duration is not None else 0.0
    except ValueError:
        duration_f = 0.0
    return ClipInfo(
        path=path,
        width=int(stream.get("width") or 0),
        height=int(stream.get("height") or 0),
        fps=_parse_fps(stream.get("r_frame_rate")),
        duration=duration_f,
    )


def _normalise_chain(idx: int, width: int, height: int, fps: float, label: str) -> str:
    return (
        f"[{idx}:v]scale={width}:{height}:force_original_aspect_ratio=decrease,"
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps={fps:g},"
        f"format=yuv420p[{label}]"
    )


def _build_concat_filter(n: int, width: int, height: int, fps: float) -> str:
    parts = [_normalise_chain(i, width, height, fps, f"v{i}") for i in range(n)]
    joined = "".join(f"[v{i}]" for i in range(n))
    parts.append(f"{joined}concat=n={n}:v=1:a=0[outv]")
    return ";".join(parts)


def _build_xfade_filter(
    clips: list[ClipInfo], width: int, height: int, fps: float, transition: str, xfade: float
) -> str:
    n = len(clips)
    parts = [_normalise_chain(i, width, height, fps, f"v{i}") for i in range(n)]
    prev = "v0"
    acc = clips[0].duration
    for t in range(1, n):
        offset = max(acc - xfade, 0.0)
        out_label = "outv" if t == n - 1 else f"vx{t}"
        parts.append(
            f"[{prev}][v{t}]xfade=transition={transition}:"
            f"duration={xfade:g}:offset={offset:.3f}[{out_label}]"
        )
        prev = out_label
        acc += clips[t].duration - xfade
    return ";".join(parts)


def stitch(
    clip_paths: list[Path],
    out: Path,
    *,
    transition: str = NO_TRANSITION,
    xfade_duration: float = 0.5,
    width: int | None = None,
    height: int | None = None,
    fps: float | None = None,
) -> Path:
    """Join clips into one mp4. ``transition`` is ``none`` (hard cut) or an
    ffmpeg xfade name (e.g. ``fade``, ``dissolve``, ``slideleft``)."""
    if not clip_paths:
        raise FFmpegError("No clips provided to stitch.")
    for p in clip_paths:
        if not p.exists():
            raise FFmpegError(f"Clip not found: {p}")

    ffmpeg = find_ffmpeg()
    clips = [probe(p) for p in clip_paths]

    target_w = width or clips[0].width or 1280
    target_h = height or clips[0].height or 720
    target_fps = fps or clips[0].fps or DEFAULT_FPS

    use_xfade = transition != NO_TRANSITION and len(clips) >= 2
    if use_xfade:
        shortest = min(c.duration for c in clips)
        if xfade_duration >= shortest and shortest > 0:
            new_x = round(shortest / 2, 2)
            console.print(
                f"[yellow]xfade {xfade_duration}s >= shortest clip {shortest:.2f}s; "
                f"reducing to {new_x}s.[/yellow]"
            )
            xfade_duration = new_x
        filtergraph = _build_xfade_filter(
            clips, target_w, target_h, target_fps, transition, xfade_duration
        )
        map_label = "[outv]"
    elif len(clips) == 1:
        console.print("[yellow]Only one clip: normalising and re-encoding (no join).[/yellow]")
        filtergraph = _normalise_chain(0, target_w, target_h, target_fps, "outv")
        map_label = "[outv]"
    else:
        filtergraph = _build_concat_filter(len(clips), target_w, target_h, target_fps)
        map_label = "[outv]"

    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg, "-y"]
    for p in clip_paths:
        cmd += ["-i", str(p)]
    cmd += [
        "-filter_complex", filtergraph,
        "-map", map_label,
        "-an",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "medium",
        "-movflags", "+faststart",
        str(out),
    ]

    mode = f"xfade '{transition}' {xfade_duration:g}s" if use_xfade else "hard cut"
    console.print(
        f"[cyan]Stitching[/cyan] {len(clips)} clip(s) -> {out} "
        f"({target_w}x{target_h} @ {target_fps:g}fps, {mode}) ..."
    )
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
        raise FFmpegError(f"ffmpeg stitch failed:\n{tail}")
    console.print(f"[bold green]Reel saved[/bold green] -> {out}")
    return out
