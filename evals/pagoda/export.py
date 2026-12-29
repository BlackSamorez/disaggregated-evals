"""Audit a sweep and export metrics and silent Chromium replays for completed trials."""

import argparse
import csv
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from monitor import DONE, LABELS
from report import lines, report, write_csv


def render(run, destination):
    history = run / "history"
    frames = [r for r in lines(history / "events.jsonl") if r["event"] == "frame"]
    if not frames:
        return 0
    arm, effort = run.name.split("-")
    start = next(
        r["timestamp"]
        for r in lines(run / "events.jsonl")
        if r["event"] == "agent_start"
    )
    used = {r["turn"]: r["used"] for r in lines(run / "turns.jsonl")}
    font = ImageFont.load_default(size=20)
    canvas = Image.new("RGB", (1280, 768))
    draw = ImageDraw.Draw(canvas)
    # Keep the entire browser viewport. The timing strip sits below it.
    with TemporaryDirectory(dir=destination) as tmp:
        video = Path(tmp) / "replay.mp4"
        encoder = imageio_ffmpeg.write_frames(
            str(video),
            canvas.size,
            fps=2,
            codec="libx264",
            quality=None,
            ffmpeg_log_level="error",
            output_params=[
                "-vf",
                "fps=24",
                "-threads",
                "2",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
            ],
        )
        encoder.send(None)
        try:
            for frame in frames:
                path = history / f"frames/{frame['frame']:07d}.png"
                if (
                    not path.resolve().is_relative_to(history.resolve())
                    or path != history / frame["path"]
                ):
                    raise ValueError(f"{run.name}: invalid frame path")
                turn = frame["turn"]
                elapsed = round(frame["timestamp"] - start)
                caption = (
                    f"{LABELS[arm]}   /   {effort}     |     {elapsed // 60}:{elapsed % 60:02} elapsed"
                    f"     |     Turn {turn}     |     {used[turn]:,} tokens     |     Revision {frame['revision']}"
                )
                with Image.open(path, formats=["PNG"]) as image:
                    if image.size != (1280, 720):
                        raise ValueError(f"{run.name}: unexpected viewport")
                    canvas.paste(image, (0, 0))
                draw.rectangle((0, 720, 1280, 768), fill="#101620")
                draw.text((20, 733), caption, font=font, fill="white")
                draw.text(
                    (1258, 733),
                    "Gaps compressed",
                    font=font,
                    fill="#acc6f5",
                    anchor="ra",
                )
                encoder.send(canvas.tobytes())
        finally:
            encoder.close()
        count, _ = imageio_ffmpeg.count_frames_and_secs(str(video))
        if count != len(frames) * 12:
            raise ValueError(
                f"{run.name}: encoded {count} video frames from {len(frames)} captures"
            )
        video.replace(destination / f"{run.name}.mp4")
    return len(frames)


def export(root, destination):
    queue = json.loads((root / "queue.json").read_text())
    for arm, effort in queue["queue"]:
        if arm not in LABELS or effort not in ("low", "medium", "xhigh"):
            raise ValueError("unexpected trial name")
    rows = report(root, audit=True, export=True)
    if not rows:
        return
    destination.mkdir(parents=True, exist_ok=True)
    for row in rows:
        run = root / row["trial"]
        if row["status"] not in DONE:
            raise ValueError(f"{run.name}: unexpected result")
        last = row.pop("frame")
        video = destination / f"{run.name}.mp4"
        if not video.exists():
            render(run, destination)
        row["video"] = video.name if video.exists() else ""
        row["preview"] = ""
        if last:
            if not re.fullmatch(r"history/frames/[0-9]{7}\.png", last):
                raise ValueError(f"{run.name}: invalid preview name")
            preview = destination / f"{run.name}.png"
            shutil.copyfile(run / last, preview)
            row["preview"] = preview.name
    write_csv(destination / "summary.csv", rows)
    # Keep a fixed schema. New private log fields must stay private by default.
    keys = (
        "trial turn images prompt new_input generated used max_tokens finish count_s request_s model_s "
        "first_delta_s omitted_from_next_request cache_n prompt_n prompt_ms predicted_n predicted_ms draft_n draft_n_accepted"
    ).split()
    with (root / "turns.csv").open() as f:
        turns = [{k: t[k] for k in keys} for t in csv.DictReader(f)]
    for turn in turns:
        turn["prompt_delta"] = turn.pop("new_input")
    if any(
        t["finish"] not in ("stop", "length", "tool_calls", "function_call")
        for t in turns
    ):
        raise ValueError("unexpected finish reason")
    write_csv(destination / "turns.csv", turns)
    if (root / "pairs.csv").exists():
        shutil.copyfile(root / "pairs.csv", destination / "pairs.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    export(args.root, args.destination)
