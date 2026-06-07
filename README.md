# text2video

A small Python CLI that turns text prompts into cinematic short `mp4`s using
[fal.ai](https://fal.ai) pay-per-use models. Prompts in, clips out.

It copies the approach behind tools like Higgsfield: **text -> keyframe image
(Flux) -> image-to-video (Kling/Hailuo/Wan)**, which gives you control over the
composition before motion is applied. You can also go direct text-to-video.

Built this way because realistic modern video models need 12-24GB+ of VRAM to
run locally; renting them per-second via fal is far cheaper than a Higgsfield
subscription for moderate use (~$0.35-0.40 per balanced cinematic 5s clip), and
you only pay for what you generate.

## Install

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS/Linux
pip install -e .
```

## Get a fal key

1. Sign up at https://fal.ai and create a key at https://fal.ai/dashboard/keys
2. Copy `.env.example` to `.env` and set `FAL_KEY=...`
   (or `set FAL_KEY=...` in your shell).
3. Add credit to your fal account — billing is per generation.

## Usage

```bash
# Default: Flux keyframe -> Kling 2.5 Turbo Pro image-to-video, 5s, 16:9
t2v gen "cinematic low-angle shot of a vintage car drifting on a rain-slicked street at dusk, neon reflections, 35mm film grain"

# Direct text-to-video (skip the keyframe), cheaper/faster
t2v gen "macro shot of coffee pouring into a glass, swirling cream, soft light" --no-keyframe -m wan

# Vertical short for social
t2v gen "astronaut walking across a red desert, golden hour, slow push-in" -a 9:16 -d 6
# Note: --aspect sets the keyframe size; in image-to-video the model derives the
# output aspect from that keyframe (the aspect param isn't re-sent). If you skip
# the keyframe (--no-keyframe / --from-image) the aspect is passed to the video
# model directly where supported.

# Iterate a keyframe first (cheap), then animate the one you like
t2v image "neon-lit alley in the rain, cyberpunk, cinematic"
t2v gen --from-image outputs/2026..._keyframe.png "slow dolly forward, rain falling, flickering signs"

# Batch from YAML (add --stitch to auto-join the clips into one reel)
t2v batch prompts.example.yaml
t2v batch prompts.example.yaml --stitch --transition fade

# See models + prices (add --live to fetch current fal prices)
t2v models
t2v models --live

# Cost dry-run, spends nothing
t2v estimate "anything" -m kling3-pro -d 10
```

Every clip writes a `.mp4` plus a `.mp4.json` sidecar recording the prompt,
model, params, endpoints and estimated cost, so you can track spend.

## Cost safety

- Each command prints an estimate and asks to confirm before calling fal.
- `--max-cost` aborts if the estimate exceeds your cap (default $0.50 for a
  single clip, $10 for a batch). `--yes` skips the confirmation.
- Estimates reconcile against **live fal prices** by default when a `FAL_KEY`
  is set (`--no-live-price` to use the static registry; `models --live` shows
  the live numbers). Without live data the static registry is an approximation
  and can drift from billing — notably models with tiered/per-second pricing
  (e.g. Hailuo charges more for 10s than 6s). The `estimated_cost_usd` sidecar
  field reflects whichever source was used, so treat it as an estimate.

## Stitching clips

Join several clips into one reel locally with ffmpeg (no fal key, no cost).
Clips with different resolution/fps are auto-normalised to the first clip
(or to `--resolution`/`--fps`).

```bash
# Hard cuts, explicit order
t2v stitch a.mp4 b.mp4 c.mp4 -o reel.mp4

# Everything in a folder (sorted by name), with crossfades
t2v stitch --dir outputs --pattern "*.mp4" -o reel.mp4 --transition fade --xfade 0.5

# Force a target format (e.g. 1080p vertical at 30fps)
t2v stitch --dir outputs -o reel.mp4 --resolution 1080x1920 --fps 30
```

- `--transition` is `none` (hard cut, default) or any ffmpeg xfade name:
  `fade`, `dissolve`, `slideleft`, `wipeleft`, `circleopen`, etc.
- `--xfade` is the crossfade length in seconds (auto-reduced if longer than the
  shortest clip).
- Audio is dropped (clips are often inconsistent).
- `t2v batch --stitch [--transition fade]` runs this automatically on the batch
  output, in generation order.

Requires ffmpeg on PATH, or installed via `winget install Gyan.FFmpeg` (it's
auto-discovered), or point `T2V_FFMPEG`/`T2V_FFPROBE` at the binaries.

## Models

Video (see `t2v models` for the live list):

- `kling-turbo` - Kling 2.5 Turbo Pro, $0.07/s. Balanced cinematic default.
- `kling3-pro` - Kling 3 Pro, $0.224/s. Premium quality.
- `hailuo` - Hailuo 2.3, flat price per clip.
- `wan` - Wan 2.2, $0.10/s. Budget, open weights.
- `ltx2` - LTX-2, megapixel-billed. Cheapest for rough drafts.

Keyframe (image): `flux-dev` (default), `seedream`, `flux2-pro`.

### A note on endpoint IDs

fal updates model endpoints over time. The well-confirmed ones (`flux-dev`,
`kling-turbo`, `wan`, `hailuo`) are verified; models flagged `verify endpoint`
in `t2v models` (e.g. `kling3-pro`, `ltx2`, `seedream`, `flux2-pro`) were
best-known at build time — confirm them at https://fal.ai/models if a call
fails, and update `src/t2v/models.py`.

## Why not run locally?

A 6GB laptop GPU can't run the good realistic video models at usable
quality/speed. The lightweight ones that fit trade away the cinematic realism.
fal's pay-per-use API sidesteps the hardware problem entirely.

## Project layout

```
src/t2v/
  config.py     env + defaults
  models.py     model registry (endpoints, prices, aspect handling)
  pricing.py    cost estimation + optional live price lookup
  falclient.py  fal_client.subscribe wrapper + image upload
  download.py   result-URL extraction, download, metadata sidecars
  pipeline.py   keyframe -> i2v and direct t2v orchestration
  postprocess.py ffmpeg stitch (concat + xfade), ffprobe helpers
  cli.py        Typer CLI: gen, image, batch, models, estimate, stitch
```
