"""Typer CLI: gen, image, batch, models, estimate."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import NoReturn

import typer
import yaml
from rich.console import Console
from rich.table import Table

from . import config
from .models import IMAGE_MODELS, VIDEO_MODELS, get_image_model
from .pipeline import JobSpec, estimate, generate_image_only, run_job
from .pricing import estimate_image_cost, fetch_live_prices

app = typer.Typer(
    add_completion=False,
    help="Turn text prompts into cinematic short mp4s via fal.ai pay-per-use models.",
    no_args_is_help=True,
)
console = Console()


def _require_key() -> config.Settings:
    settings = config.load_settings()
    if not settings.has_key:
        console.print(
            "[red]No FAL_KEY found.[/red] Copy .env.example to .env and set FAL_KEY, "
            "or `set FAL_KEY=...` in your shell. Get one at https://fal.ai/dashboard/keys"
        )
        raise typer.Exit(code=1)
    config.ensure_fal_env(settings)
    return settings


def _fail(msg: str) -> NoReturn:
    """Print an error and abort. Raises, so it can't silently no-op if misused."""
    console.print(f"[red]{msg}[/red]")
    raise typer.Exit(code=1)


def _confirm_cost(est: float, max_cost: float, *, yes: bool, label: str) -> None:
    console.print(f"[yellow]Estimated cost[/yellow] for {label}: [bold]${est:.3f}[/bold]")
    if est > max_cost:
        console.print(
            f"[red]Aborted:[/red] estimate ${est:.3f} exceeds --max-cost ${max_cost:.3f}. "
            "Raise --max-cost to proceed."
        )
        raise typer.Exit(code=1)
    if not yes and not typer.confirm("Proceed and spend on fal?", default=True):
        raise typer.Exit(code=0)


@app.command()
def gen(
    prompt: str = typer.Argument(..., help="Text prompt describing the clip."),
    duration: int = typer.Option(config.DEFAULT_DURATION, "--duration", "-d", help="Clip length (s)."),
    model: str = typer.Option(config.DEFAULT_VIDEO_MODEL, "--model", "-m", help="Video model key (see `t2v models`)."),
    image_model: str = typer.Option(config.DEFAULT_IMAGE_MODEL, "--image-model", help="Keyframe model key."),
    keyframe: bool = typer.Option(True, "--keyframe/--no-keyframe", help="Generate a Flux keyframe then animate (image-to-video) vs direct text-to-video."),
    aspect: str = typer.Option(config.DEFAULT_ASPECT, "--aspect", "-a", help="Aspect ratio, e.g. 16:9, 9:16, 1:1."),
    from_image: Path = typer.Option(None, "--from-image", help="Animate an existing image instead of generating a keyframe.", exists=True, dir_okay=False),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory (default from settings)."),
    max_cost: float = typer.Option(config.DEFAULT_MAX_COST, "--max-cost", help="Abort if the estimate exceeds this (USD)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the cost confirmation prompt."),
) -> None:
    """Generate a single clip from a prompt."""
    settings = _require_key()
    out_dir = out or settings.output_dir
    spec = JobSpec(
        prompt=prompt,
        video_model_key=model,
        image_model_key=image_model,
        keyframe=keyframe,
        duration=duration,
        aspect=aspect,
        from_image=from_image,
    )
    try:
        est = estimate(spec)
    except KeyError as exc:
        _fail(str(exc))
    _confirm_cost(est, max_cost, yes=yes, label=f"'{prompt[:50]}'")
    result = run_job(spec, out_dir)
    console.print(f"[bold green]Done.[/bold green] {result.video_path}")


@app.command()
def image(
    prompt: str = typer.Argument(..., help="Text prompt for a keyframe image."),
    image_model: str = typer.Option(config.DEFAULT_IMAGE_MODEL, "--image-model", "-m", help="Keyframe model key."),
    aspect: str = typer.Option(config.DEFAULT_ASPECT, "--aspect", "-a", help="Aspect ratio."),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    max_cost: float = typer.Option(config.DEFAULT_MAX_COST, "--max-cost", help="Abort if estimate exceeds this (USD)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    """Generate just a keyframe image (cheap), to approve before animating with `gen --from-image`."""
    settings = _require_key()
    out_dir = out or settings.output_dir
    try:
        est = estimate_image_cost(get_image_model(image_model)).cost
    except KeyError as exc:
        _fail(str(exc))
    _confirm_cost(est, max_cost, yes=yes, label="keyframe")
    path, _ = generate_image_only(image_model, prompt, aspect, out_dir)
    console.print(f"[bold green]Done.[/bold green] {path}")
    console.print(f"Animate it: [dim]t2v gen --from-image {path} \"<motion prompt>\"[/dim]")


@app.command()
def batch(
    file: Path = typer.Argument(..., help="YAML file with `defaults` and `clips`.", exists=True, dir_okay=False),
    out: Path = typer.Option(None, "--out", "-o", help="Output directory."),
    max_cost: float = typer.Option(10.0, "--max-cost", help="Abort the whole batch if total estimate exceeds this (USD)."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
    stitch_reel: bool = typer.Option(False, "--stitch", help="After generating, stitch all clips into one reel (local ffmpeg)."),
    transition: str = typer.Option("none", "--transition", "-t", help="Reel transition when --stitch: 'none' or an xfade name (fade, dissolve, ...)."),
    xfade: float = typer.Option(0.5, "--xfade", help="Crossfade seconds for the reel (when --transition != none)."),
) -> None:
    """Generate many clips from a YAML batch file."""
    settings = _require_key()
    out_dir = out or settings.output_dir
    data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
    defaults = data.get("defaults", {})
    clips = data.get("clips", [])
    if not clips:
        console.print("[red]No `clips` found in the batch file.[/red]")
        raise typer.Exit(code=1)

    specs: list[JobSpec] = []
    for clip in clips:
        merged = {**defaults, **clip}
        specs.append(
            JobSpec(
                prompt=merged["prompt"],
                video_model_key=merged.get("video_model", config.DEFAULT_VIDEO_MODEL),
                image_model_key=merged.get("image_model", config.DEFAULT_IMAGE_MODEL),
                keyframe=bool(merged.get("keyframe", True)),
                duration=int(merged.get("duration", config.DEFAULT_DURATION)),
                aspect=str(merged.get("aspect", config.DEFAULT_ASPECT)),
            )
        )

    try:
        total = sum(estimate(s) for s in specs)
    except KeyError as exc:
        _fail(str(exc))
    table = Table(title="Batch plan")
    table.add_column("#", justify="right")
    table.add_column("Model")
    table.add_column("Dur")
    table.add_column("Est $", justify="right")
    table.add_column("Prompt")
    for i, s in enumerate(specs, 1):
        table.add_row(str(i), s.video_model_key, f"{s.duration}s", f"${estimate(s):.3f}", s.prompt[:50])
    console.print(table)
    _confirm_cost(total, max_cost, yes=yes, label=f"{len(specs)} clips")

    results = []
    for i, s in enumerate(specs, 1):
        console.rule(f"[bold]Clip {i}/{len(specs)}")
        try:
            results.append(run_job(s, out_dir))
        except Exception as exc:  # keep going on individual failures
            console.print(f"[red]Clip {i} failed:[/red] {exc}")

    spent = sum(r.estimated_cost for r in results)
    console.print(
        f"[bold green]Batch done.[/bold green] {len(results)}/{len(specs)} clips, "
        f"~${spent:.3f} estimated."
    )

    if stitch_reel:
        if len(results) < 2:
            console.print("[yellow]Skipping --stitch: need at least 2 generated clips.[/yellow]")
            return
        from . import postprocess

        reel = out_dir / f"reel_{datetime.now():%Y%m%d-%H%M%S}.mp4"
        try:
            postprocess.stitch(
                [r.video_path for r in results],
                reel,
                transition=transition,
                xfade_duration=xfade,
            )
        except (postprocess.FFmpegError, FileNotFoundError) as exc:
            console.print(f"[red]Stitch failed:[/red] {exc}")


@app.command()
def models(
    live: bool = typer.Option(False, "--live", help="Fetch live prices from fal (needs FAL_KEY)."),
) -> None:
    """List available image and video models with prices."""
    settings = config.load_settings()
    live_prices: dict[str, dict] = {}
    if live:
        config.ensure_fal_env(settings)
        endpoint_ids = [m.endpoint_id for m in IMAGE_MODELS.values()]
        for m in VIDEO_MODELS.values():
            endpoint_ids += [e for e in (m.t2v_endpoint, m.i2v_endpoint) if e]
        live_prices, reason = fetch_live_prices(
            settings.pricing_url, endpoint_ids, settings.fal_key
        )
        if reason:
            console.print(
                f"[yellow]Live prices unavailable ({reason}); showing registry prices.[/yellow]"
            )

    vtable = Table(title="Video models")
    vtable.add_column("Key")
    vtable.add_column("Price")
    vtable.add_column("Modes")
    vtable.add_column("Durations")
    vtable.add_column("Notes")
    for m in VIDEO_MODELS.values():
        modes = ", ".join(x for x, e in (("t2v", m.t2v_endpoint), ("i2v", m.i2v_endpoint)) if e)
        price = f"${m.price}/{m.price_mode.value.replace('per_', '')}"
        live = live_prices.get(m.i2v_endpoint or m.t2v_endpoint or "")
        if live and live.get("price") is not None:
            price = f"${live['price']}/{live.get('unit', '?')} (live)"
        notes = "verify endpoint" if m.verify else ""
        vtable.add_row(m.key, price, modes, ",".join(map(str, m.durations)), notes)
    console.print(vtable)

    itable = Table(title="Keyframe (image) models")
    itable.add_column("Key")
    itable.add_column("Price")
    itable.add_column("Notes")
    for m in IMAGE_MODELS.values():
        price = f"${m.price}/image"
        live = live_prices.get(m.endpoint_id)
        if live and live.get("price") is not None:
            price = f"${live['price']}/{live.get('unit', '?')} (live)"
        itable.add_row(m.key, price, "verify endpoint" if m.verify else "")
    console.print(itable)


def _parse_resolution(value: str | None) -> tuple[int | None, int | None]:
    if not value:
        return None, None
    sep = "x" if "x" in value.lower() else (":" if ":" in value else None)
    if sep is None:
        _fail(f"Invalid --resolution '{value}'. Use WxH, e.g. 1920x1080.")
    try:
        w, h = (int(x) for x in value.lower().split("x" if sep == "x" else ":", 1))
    except ValueError:
        _fail(f"Invalid --resolution '{value}'. Use WxH, e.g. 1920x1080.")
    return w, h


@app.command()
def stitch(
    clips: list[Path] = typer.Argument(None, help="Clip paths in order. Or use --dir."),
    out: Path = typer.Option(None, "--out", "-o", help="Output mp4 (default: outputs/reel_<timestamp>.mp4)."),
    from_dir: Path = typer.Option(None, "--dir", help="Directory to collect clips from (sorted by name).", exists=True, file_okay=False),
    pattern: str = typer.Option("*.mp4", "--pattern", help="Glob used with --dir."),
    transition: str = typer.Option("none", "--transition", "-t", help="'none' for hard cuts, or an ffmpeg xfade name (fade, dissolve, slideleft, wipeleft, ...)."),
    xfade: float = typer.Option(0.5, "--xfade", help="Crossfade duration in seconds (when --transition != none)."),
    resolution: str = typer.Option(None, "--resolution", help="Target WxH, e.g. 1920x1080 (default: first clip)."),
    fps: float = typer.Option(None, "--fps", help="Target fps (default: first clip)."),
) -> None:
    """Join multiple clips into one reel with ffmpeg (local, no fal key needed)."""
    from . import postprocess

    paths: list[Path] = list(clips or [])
    if from_dir is not None:
        paths += sorted(from_dir.glob(pattern))
    if not paths:
        _fail("No clips given. Pass clip paths or --dir <folder> [--pattern '*.mp4'].")

    width, height = _parse_resolution(resolution)
    out_path = out or (config.load_settings().output_dir / f"reel_{datetime.now():%Y%m%d-%H%M%S}.mp4")
    try:
        result = postprocess.stitch(
            paths,
            out_path,
            transition=transition,
            xfade_duration=xfade,
            width=width,
            height=height,
            fps=fps,
        )
    except (postprocess.FFmpegError, FileNotFoundError) as exc:
        _fail(str(exc))
    console.print(f"[bold green]Done.[/bold green] {result}")


def estimate_cmd(
    prompt: str = typer.Argument("(dry run)", help="Prompt (unused for cost, for context only)."),
    duration: int = typer.Option(config.DEFAULT_DURATION, "--duration", "-d"),
    model: str = typer.Option(config.DEFAULT_VIDEO_MODEL, "--model", "-m"),
    image_model: str = typer.Option(config.DEFAULT_IMAGE_MODEL, "--image-model"),
    keyframe: bool = typer.Option(True, "--keyframe/--no-keyframe"),
    aspect: str = typer.Option(config.DEFAULT_ASPECT, "--aspect", "-a"),
) -> None:
    """Print the estimated cost for a job without spending anything."""
    spec = JobSpec(
        prompt=prompt,
        video_model_key=model,
        image_model_key=image_model,
        keyframe=keyframe,
        duration=duration,
        aspect=aspect,
    )
    try:
        est = estimate(spec)
    except KeyError as exc:
        _fail(str(exc))
    pipeline = "keyframe -> image-to-video" if keyframe else "direct text-to-video"
    console.print(
        f"[bold]Estimate:[/bold] ${est:.3f}  "
        f"({model}, {duration}s, {aspect}, {pipeline})"
    )


# Expose `estimate` as the CLI command name without shadowing the imported fn.
app.command(name="estimate")(estimate_cmd)


if __name__ == "__main__":
    app()
