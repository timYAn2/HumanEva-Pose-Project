"""Build a private three-frame comparison and review the CSV against metrics."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from scoring import audit


def render(out):
    run = out / "original"
    metrics = json.loads((run / "metrics.json").read_text())
    audit(run / "points.csv", metrics)
    with (out / "frames.csv").open() as f:
        mapping = {int(row["video_frame0"]): row for row in csv.DictReader(f)}
    with (run / "points.csv").open() as f:
        rows = list(csv.DictReader(f))
    misses = Counter(
        row["joint"].split("_")[1] for row in rows if row["eligible"] == "1" and row["hit"] == "0"
    )
    samples = json.loads((out / "alignment.json").read_text())["samples"]
    plan = json.loads((out / "plan.json").read_text())
    font = ImageFont.load_default(size=19)
    heading = ImageFont.load_default(size=26)
    canvas = Image.new("RGB", (1312, 120 + len(samples) * 510), "#111c28")
    draw = ImageDraw.Draw(canvas)
    label = f"{plan['subject']} / {plan['action']} {plan['trial']} / {plan['camera']} / {plan['split']}   |   {plan['role']}"
    draw.text((14, 12), label, font=heading, fill="white")
    draw.text((14, 55), "Projected HumanEva15 ground truth", font=font, fill="#9de1ea")
    draw.text((662, 55), "MediaPipe Full   /   original coordinates", font=font, fill="#bed4ff")
    for i, n in enumerate(samples):
        row = mapping[n]
        y = 90 + i * 510
        draw.text(
            (14, y),
            f"Video {n}  (0-based)     /     {row['timestamp_ms']} ms     /     synchronized frame {row['synchronized_frame1']}  (1-based)     /     mocap sample {float(row['mocap_sample1']):.3f}",
            font=font,
            fill="white",
        )
        for x, path in [(12, out / f"gt_{n}.png"), (660, run / f"pred_{n}.png")]:
            if path.exists():
                with Image.open(path) as im:
                    canvas.paste(im, (x, y + 26))
            else:
                draw.text((x, y + 40), "Unavailable", font=font, fill="white")
    canvas.save(out / "comparison.png")
    print("Eligible misses by joint group:", dict(misses))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    render(parser.parse_args().out)
