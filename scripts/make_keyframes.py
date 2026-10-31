"""Key-frame strips and side-by-side GIFs from the stable-protocol rollouts (#30).

``uv run python scripts/make_keyframes.py --seed 1000000 --seed 1000003``

Reads the GIFs and trajectory CSVs that ``scripts/render_rollouts.py`` writes to
``deliverables/media/stable/`` and builds, per test seed:

* ``keyframes-seed<seed>.png``: one row per model, four frames per row (start, approach, first
  loose touch, end of the rollout) with the time and speed under each frame, so a PDF can
  show what the GIFs show; ``lot-seed<seed>.png`` is the scenario before the first action;
* ``comparison-seed<seed>.gif``: the models played side by side on the same scenario, shorter
  episodes frozen on their last frame.

``--models`` picks the rows in order (default: PPO 3M, SAC+HER, strict-scene SAC+HER).
"""

import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

TITLES = {
    "ppo-3m": "PPO, 3M steps",
    "sac-her": "SAC+HER, 50k",
    "sac-plain": "SAC, 50k",
    "ddpg-her": "DDPG+HER, 50k",
    "ddpg-plain": "DDPG, 50k",
    "sac-her-strict": "SAC+HER,|strict scene",
    "sac-plain-strict": "SAC,|strict scene",
    "sac-her-random-start": "SAC+HER,|random starts",
    "sac-her-strict-laptop": "SAC+HER,|strict scene|(laptop)",
}
CAPTION = 22  # caption bar render_rollouts.py puts above every frame
CROP = (50, CAPTION + 2, 550, CAPTION + 298)  # the lot with its walls, no caption bar
OUTCOME = {"collision": "crash", "success": "parked (stable)", "timeout": "timeout (100 s)"}


def font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def title(model: str, lines: bool = True) -> str:
    text = TITLES.get(model, model)
    return text.replace("|", "\n" if lines else " ")


def frames_of(gif: Path) -> list[Image.Image]:
    image = Image.open(gif)
    frames = []
    for index in range(image.n_frames):
        image.seek(index)
        frames.append(image.convert("RGB").crop(CROP))
    return frames


def key_steps(trajectory: pd.DataFrame) -> list[tuple[int, str]]:
    """(step, event) of the start, the approach, the first loose touch and the end."""
    last = len(trajectory) - 1
    touch = trajectory["first_touch_step"].iloc[0]
    if pd.isna(touch):
        # Never touched the goal region: take the closest approach instead.
        distance = (trajectory["x"] - trajectory["goal_x"]) ** 2 + (
            trajectory["y"] - trajectory["goal_y"]
        ) ** 2
        touch, touch_event = int(distance.idxmin()), "closest approach"
    else:
        touch, touch_event = int(touch), "first touch"
    end_event = OUTCOME[trajectory["outcome"].iloc[0]]
    steps = [(0, "start"), (touch // 2, "approach"), (touch, touch_event), (last, end_event)]
    seen: set[int] = set()
    unique = []
    for step, event in steps:
        if step not in seen:
            unique.append((step, event))
            seen.add(step)
    return unique


def strip(
    media: Path, models: list[str], seed: int, output: Path, scale: float, suffix: str = ""
) -> None:
    label_width, text_height, gap = 150, 30, 6
    rows = []
    for model in models:
        frames = frames_of(media / f"{model}-seed{seed}.gif")
        trajectory = pd.read_csv(media / f"{model}-seed{seed}.csv")
        if len(frames) != len(trajectory):
            raise ValueError(f"{model} seed {seed}: {len(frames)} frames, {len(trajectory)} steps")
        rows.append((model, frames, trajectory, key_steps(trajectory)))
    columns = max(len(steps) for *_, steps in rows)
    width, height = rows[0][1][0].size
    width, height = int(width * scale), int(height * scale)
    canvas = Image.new(
        "RGB",
        (label_width + columns * (width + gap), len(rows) * (height + text_height + gap)),
        "white",
    )
    draw = ImageDraw.Draw(canvas)
    title_font, caption_font = font(15), font(12)
    for row, (model, frames, trajectory, steps) in enumerate(rows):
        top = row * (height + text_height + gap)
        text = title(model)
        offset = 9 * (text.count("\n") + 1)
        draw.text((6, top + height // 2 - offset), text, fill="black", font=title_font)
        for column, (step, event) in enumerate(steps):
            left = label_width + column * (width + gap)
            canvas.paste(frames[step].resize((width, height), Image.LANCZOS), (left, top))
            speed = trajectory["speed"].iloc[step]
            caption = f"{event}   t = {step / 5:.1f} s   {speed:.1f} m/s"
            draw.text((left + 2, top + height + 6), caption, fill="black", font=caption_font)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"keyframes{suffix}-seed{seed}.png"
    canvas.save(path)
    print(path)
    lot = output / f"lot-seed{seed}.png"  # the scenario before the first action
    rows[0][1][0].save(lot)
    print(lot)


def comparison(media: Path, models: list[str], seed: int, output: Path, columns: int) -> None:
    title_height, gap = 24, 4
    clips = [frames_of(media / f"{model}-seed{seed}.gif") for model in models]
    length = max(len(clip) for clip in clips)
    width, height = clips[0][0].size
    rows = -(-len(models) // columns)
    size = (columns * (width + gap), rows * (height + title_height + gap))
    title_font = font(15)
    images = []
    for index in range(length):
        canvas = Image.new("RGB", size, "white")
        draw = ImageDraw.Draw(canvas)
        for position, (model, clip) in enumerate(zip(models, clips, strict=True)):
            left = (position % columns) * (width + gap)
            top = (position // columns) * (height + title_height + gap)
            frame = clip[min(index, len(clip) - 1)]
            clock = f"   {index / 5:.1f} s" if index < len(clip) else "   (ended)"
            label = title(model, lines=False) + clock
            draw.text((left + 4, top + 4), label, fill="black", font=title_font)
            canvas.paste(frame, (left, top + title_height))
        images.append(canvas)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"comparison-seed{seed}.gif"
    images[0].save(path, save_all=True, append_images=images[1:], duration=200, loop=0)
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--media", type=Path, default=Path("deliverables/media/stable"))
    parser.add_argument("--output", type=Path, default=Path("deliverables/figures"))
    parser.add_argument("--gif-output", type=Path, default=Path("deliverables/media"))
    parser.add_argument("--seed", type=int, action="append", help="test seed; repeatable")
    parser.add_argument(
        "--models", default="ppo-3m,sac-her,sac-her-strict", help="comma-separated labels"
    )
    parser.add_argument("--columns", type=int, default=3, help="models per row in the GIF")
    parser.add_argument("--scale", type=float, default=0.5, help="frame scale in the strip")
    parser.add_argument("--suffix", default="", help="inserted into the strip's file name")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    models = args.models.split(",")
    for seed in args.seed or [1_000_000]:
        strip(args.media, models, seed, args.output, args.scale, args.suffix)
        if not args.no_gif:
            comparison(args.media, models, seed, args.gif_output, args.columns)


if __name__ == "__main__":
    main()
