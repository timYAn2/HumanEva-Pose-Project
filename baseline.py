"""Original video, Pose Landmarker Full, unmodified coordinates."""

import argparse
import csv
import hashlib
import json
import platform
import shlex
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import distributions
from pathlib import Path
from time import perf_counter

import numpy as np

from reference import (
    JOINTS,
    choose_window,
    load_reference,
    source_timing,
    validate_name,
)
from scoring import audit, evaluate

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / ".mm811-human-review/pose-overlays/pose_landmarker_full.task"
MODEL_SHA = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def overlay(file, rgb, points, label):
    from PIL import Image, ImageDraw

    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im)
    colors = ("#00ffff", "#ff8c33")
    for k, color in zip((0, 3), colors):
        for i, j in [
            (k, k + 1),
            (k + 1, k + 2),
            (k, k + 6),
            (k + 6, k + 7),
            (k + 7, k + 8),
        ]:
            if np.isfinite(points[[i, j]]).all():
                draw.line([tuple(points[i]), tuple(points[j])], fill=color, width=2)
        for x, y in points[[k, k + 1, k + 2, k + 6, k + 7, k + 8]]:
            if np.isfinite([x, y]).all():
                draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline="black")
    draw.rectangle((0, 0, im.width, 20), fill="black")
    draw.text((6, 3), label + "    anatomical L cyan / R orange", fill="white")
    im.save(file)


def decode(video, first, count, out):
    """Honor display order for packed Xvid and PTS for ordinary CFR inputs."""
    import av

    decoded = {}
    errors = []
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        fps = stream.average_rate
        if (
            (stream.width, stream.height) != (640, 480)
            or not fps
            or abs(float(fps) - 60) > 0.1
        ):
            raise ValueError(
                f"Expected original 640x480 ~60 Hz color AVI, got {stream.width}x{stream.height} {fps}"
            )
        info = {
            "fps": str(fps),
            "width": stream.width,
            "height": stream.height,
            "codec": stream.codec_context.name,
            "time_base": str(stream.time_base),
            "start_pts": stream.start_time,
            "pyav": av.__version__,
            "ffmpeg": av.library_versions,
        }
        if stream.start_time not in (None, 0):
            raise ValueError(
                "Nonzero AVI time origin requires independent synchronization"
            )
        # VideoPose3D enumerates FFmpeg -vsync 0 output. Packed Xvid has
        # non-monotonic PTS. Use the decoder's output order, independently
        # checking every frame against the first output DTS and time grid.
        packed = (
            stream.codec_context.codec_tag == "XVID"
            and stream.codec_context.has_b_frames
        )
        info["index_basis"] = "FFmpeg display order (-vsync 0)" if packed else "CFR PTS"
        origin_dts = None
        previous = -1
        for packet in src.demux(stream):
            try:
                pictures = packet.decode()
            except av.error.InvalidDataError as exc:
                if packed:
                    raise ValueError(
                        "Broken Xvid packet. Display order is ambiguous"
                    ) from exc
                errors.append([packet.pts, str(exc)])
                continue
            for image in pictures:
                if packed:
                    if origin_dts is None:
                        origin_dts = image.dts
                        info["first_output_dts"] = origin_dts
                    if image.dts is None:
                        raise ValueError(
                            "Missing Xvid DTS before end of requested window"
                        )
                    position = (image.dts - origin_dts) * image.time_base * fps
                    if round(position) != previous + 1:
                        raise ValueError("Gap in Xvid decode timeline")
                else:
                    if image.pts is None:
                        raise ValueError("Missing PTS")
                    position = image.pts * image.time_base * fps
                n = round(position)
                if abs(position - n) > 0.01 or n <= previous:
                    raise ValueError(
                        f"Non-CFR or reordered presentation timestamp {position}"
                    )
                previous = n
                if n >= first + count:
                    break
                if n < first or image.is_corrupt:
                    continue
                rgb = image.to_ndarray(format="rgb24")
                if rgb.shape != (480, 640, 3):
                    raise ValueError("Resolution changed")
                file = out / "rgb" / f"{n}.npy"
                np.save(file, rgb)
                yuv_digest = (
                    hashlib.sha256(
                        image.to_ndarray(format="yuv420p").tobytes()
                    ).hexdigest()
                    if packed
                    else ""
                )
                decoded[n] = (image.pts, image.dts, sha(file), yuv_digest)
            if previous >= first + count - 1:
                break
    if not decoded:
        raise ValueError("No decoded frames in planned range")
    info["decoder_errors"] = errors
    return info, fps, decoded


def align(a):
    out = a.out
    validate_name(a.video, a.subject, f"{a.action} 1 ({a.camera})")
    if a.video.suffix.lower() != ".avi":
        raise ValueError("Use the original AVI")
    start, stop, sync, xy, chunks = load_reference(a)
    mocap_rows, sync_info = source_timing(a.gt, start, stop, sync, a.camera)
    origin = start + sync - 1
    row = choose_window(
        xy, chunks, a.count, None if a.first is None else a.first - origin
    )
    first = origin + row
    plan = {
        "subject": a.subject,
        "action": a.action,
        "trial": 1,
        "split": a.split,
        "camera": a.camera,
        "synchronization_source": "VideoPose3D/data/prepare_data_humaneva.py index, sync_data, camera order and 2D slice",
        "projection_source": "ConvertHumanEva.m ExtractPose15, project2d in camera pixels"
        if not a.fixture
        else "synthetic",
        "role": "pilot" if not a.fixture else "synthetic-test",
        "source_group": f"{a.subject}/{a.action} 1",
        "scope": "HumanEva-I humaneva15",
        "split_start": start,
        "split_stop_exclusive": stop,
        "sync_1based": sync,
        "official_timing": sync_info,
        "rule": "video_frame0 = annotation_index + sync_1based - 1",
        "selection": "first full GT run" if a.first is None else "explicit range",
        "first_frame0": first,
        "last_frame0": first + a.count - 1,
        "count": a.count,
        "joints": JOINTS,
        "sources": [
            {"path": str(p.resolve()), "sha256": sha(p)}
            for p in [a.video, a.gt, a.mapping]
            if p
        ],
    }
    out.mkdir(parents=True, exist_ok=False)
    (out / "rgb").mkdir()
    save(out / "plan.json", plan)
    info, fps, decoded = decode(a.video, first, a.count, out)
    if info["index_basis"].startswith("FFmpeg"):
        # Independent decode of the same file, retaining each displayed frame.
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(a.video),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-enc_time_base",
            "1/1000000",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "framehash",
            "-hash",
            "sha256",
            "-",
        ]
        report = subprocess.check_output(cmd, text=True)
        hashes = [
            line.split(",")[-1].strip()
            for line in report.splitlines()
            if not line.startswith("#") and line.strip()
        ]
        if not all(
            n < len(hashes) and hashes[n] == record[3] for n, record in decoded.items()
        ):
            raise ValueError("FFmpeg and PyAV disagree on source frame identity")
        (out / "ffmpeg.framehash").write_text(report)
        info.update(
            verify_command=shlex.join(cmd),
            display_frames=len(hashes),
            ffmpeg_matched_frames=len(decoded),
            framehash_sha256=sha(out / "ffmpeg.framehash"),
        )
    gt = xy[row : row + a.count]
    np.save(out / "gt.npy", gt)
    frames = []
    samples = {first, first + a.count // 2, first + a.count - 1}
    for i, points in enumerate(gt):
        n = first + i
        pts, dts, digest, yuv = decoded.get(n, ("", "", "", ""))
        valid = np.isfinite(points).all(axis=1)
        frames.append(
            {
                "video_frame0": n,
                "video_frame1": n + 1,
                "timestamp_ms": round(1000 * n / fps),
                "pts": pts,
                "dts": dts,
                "yuv420p_sha256": yuv,
                "annotation_index": start + row + i,
                "synchronized_frame1": start + row + i + 1,
                "mocap_sample1": mocap_rows.get(row + i),
                "split_row0": row + i,
                "mat_row1": row + i + 1,
                "chunk": chunks[row + i],
                "camera": a.camera,
                "valid_points": int(valid.sum()),
                "annotation_valid": int(valid.all()),
                "decoded": int(n in decoded),
                "rgb_sha256": digest,
            }
        )
        if n in samples and n in decoded:
            inside = (
                valid
                & (points[:, 0] >= 0)
                & (points[:, 0] < 640)
                & (points[:, 1] >= 0)
                & (points[:, 1] < 480)
            )
            if valid.any() and not inside.any():
                raise ValueError("Sample GT outside source image")
            overlay(
                out / f"gt_{n}.png",
                np.load(out / "rgb" / f"{n}.npy"),
                points,
                f"GT {a.camera}  frame0 {n}  annotation {start + row + i}",
            )
    table(out / "frames.csv", frames)
    freeze = {name: sha(out / name) for name in ("plan.json", "frames.csv", "gt.npy")}
    save(
        out / "alignment.json",
        dict(
            **info,
            hashes=freeze,
            samples=sorted(samples),
            missing_samples=sorted(samples - decoded.keys()),
        ),
    )
    print(plan, info, "decoded", len(decoded))


def inputs(out):
    info = json.loads((out / "alignment.json").read_text())
    for name, digest in info["hashes"].items():
        if sha(out / name) != digest:
            raise ValueError(f"Changed input {name}")
    with (out / "frames.csv").open() as f:
        return info, list(csv.DictReader(f))


def infer(a, *, destination=None, transform=None):
    import mediapipe as mp
    from mediapipe.tasks.python.vision.pose_landmarker import PoseLandmark

    out = a.out
    info, frames = inputs(out)
    if sha(a.model) != MODEL_SHA or mp.__version__ != "0.10.32":
        raise ValueError("Unexpected model or MediaPipe version")
    for joint, (_, idx) in JOINTS.items():
        if PoseLandmark[joint.upper()].value != idx:
            raise ValueError(f"Mapping mismatch at {joint}")
    delegate = mp.tasks.BaseOptions.Delegate.CPU
    settings = {
        "num_poses": 1,
        "min_pose_detection_confidence": 0.5,
        "min_pose_presence_confidence": 0.5,
        "min_tracking_confidence": 0.5,
    }
    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(a.model), delegate=delegate
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        **settings,
    )
    run = destination if destination is not None else out / "original"
    run.mkdir(exist_ok=False)
    pred = np.full((len(frames), len(JOINTS), 2), np.nan)
    poses = np.zeros(len(frames), dtype=bool)
    calls = []
    last = -1
    print("MediaPipe", mp.__version__, "VIDEO", delegate.name, MODEL_SHA, flush=True)
    with mp.tasks.vision.PoseLandmarker.create_from_options(opts) as model:
        for i, f in enumerate(frames):
            n, ms = int(f["video_frame0"]), int(f["timestamp_ms"])
            record = {
                "video_frame0": n,
                "timestamp_ms": ms,
                "submitted": int(f["decoded"]),
                "pose": 0,
                "call_s": None,
            }
            if destination is not None:
                record.update(preprocess_s=None, input_sha256=None)
            calls.append(record)
            if not record["submitted"]:
                continue
            file = out / "rgb" / f"{n}.npy"
            if sha(file) != f["rgb_sha256"] or ms <= last:
                raise ValueError(f"Input or timestamp mismatch at {n}")
            rgb = np.load(file)
            if destination is not None:
                record["preprocess_s"] = 0.0
                if transform is not None:
                    t = perf_counter()
                    rgb = transform(rgb)
                    record["preprocess_s"] = perf_counter() - t
                record["input_sha256"] = hashlib.sha256(rgb.tobytes()).hexdigest()
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            t = perf_counter()
            result = model.detect_for_video(image, ms)
            record["call_s"] = perf_counter() - t
            last = ms
            if result.pose_landmarks:
                poses[i] = True
                record["pose"] = 1
                landmarks = result.pose_landmarks[0]
                for j, (_, m) in enumerate(JOINTS.values()):
                    p = landmarks[m]
                    pred[i, j] = p.x * info["width"], p.y * info["height"]
            if n in info["samples"]:
                label = "Raw prediction" if poses[i] else "No pose"
                overlay(run / f"pred_{n}.png", rgb, pred[i], f"{label}  frame0 {n}")
    table(run / "calls.csv", calls)
    np.savez(run / "predictions.npz", pred=pred, poses=poses)
    meta = dict(
        mediapipe=mp.__version__,
        model=str(a.model.resolve()),
        sha256=MODEL_SHA,
        delegate=delegate.name,
        mode="VIDEO",
        **settings,
        alignment_sha256=sha(out / "alignment.json"),
        predictions_sha256=sha(run / "predictions.npz"),
        calls_sha256=sha(run / "calls.csv"),
        inference_seconds=sum(c["call_s"] or 0 for c in calls),
    )
    save(run / "inference.json", meta)
    print(meta)
    return pred, poses, calls


def score(a):
    run = a.out / "original"
    _, frames = inputs(a.out)
    meta = json.loads((run / "inference.json").read_text())
    if meta["alignment_sha256"] != sha(a.out / "alignment.json") or meta[
        "predictions_sha256"
    ] != sha(run / "predictions.npz"):
        raise ValueError("Prediction or alignment changed")
    if meta["calls_sha256"] != sha(run / "calls.csv"):
        raise ValueError("Call record changed")
    with (run / "calls.csv").open() as f:
        calls = list(csv.DictReader(f))
    with np.load(run / "predictions.npz") as data:
        for frame, call, pose in zip(frames, calls, data["poses"], strict=True):
            if (
                frame["video_frame0"] != call["video_frame0"]
                or frame["timestamp_ms"] != call["timestamp_ms"]
                or frame["decoded"] != call["submitted"]
                or int(call["pose"]) != int(pose)
                or bool(call["call_s"]) != bool(int(call["submitted"]))
            ):
                raise ValueError("Frame and model call disagree")
        metrics, rows = evaluate(
            frames, np.load(a.out / "gt.npy"), data["pred"], data["poses"]
        )
    table(run / "points.csv", rows)
    save(run / "audit.json", audit(run / "points.csv", metrics))
    metrics["role"] = json.loads((a.out / "plan.json").read_text())["role"]
    save(run / "metrics.json", metrics)
    print({k: v for k, v in metrics.items() if k != "by_joint"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn in (align, infer, score):
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        p.add_argument("out", type=Path)
        if fn == align:
            p.add_argument("--video", required=True, type=Path)
            p.add_argument("--gt", required=True, type=Path)
            p.add_argument("--mapping", type=Path)
            p.add_argument("--subject", choices=["S1", "S2", "S3"], default="S2")
            p.add_argument(
                "--action", choices=["Walking", "Jog", "Box"], default="Walking"
            )
            p.add_argument("--camera", choices=["C1", "C2", "C3"], default="C1")
            p.add_argument("--split", choices=["Train", "Validate"], default="Validate")
            p.add_argument("--count", type=int, default=300)
            p.add_argument("--first", type=int, help="Original video index, zero based")
            p.add_argument(
                "--fixture", action="store_true", help="Mark synthetic smoke test"
            )
        elif fn == infer:
            p.add_argument("--model", type=Path, default=MODEL)
    a = parser.parse_args()
    if getattr(a, "count", 1) <= 0:
        parser.error("Count must be positive")
    t = perf_counter()
    log = {
        "start_utc": datetime.now(UTC).isoformat(),
        "host": platform.node(),
        "system": platform.platform(),
        "python": sys.version,
        "cwd": str(Path.cwd()),
        "command": shlex.join([sys.executable, *sys.argv]),
        "packages": {d.metadata["Name"]: d.version for d in distributions()},
        "code": {p.name: sha(p) for p in HERE.glob("*.py")},
    }
    if shutil.which("nvidia-smi"):
        log["gpu"] = subprocess.getoutput(
            "nvidia-smi --query-gpu=name,driver_version --format=csv"
        )
    a.fn(a)
    log["wall_seconds"] = perf_counter() - t
    save(a.out / (a.fn.__name__ + ".log.json"), log)
    print(a.fn.__name__, log["wall_seconds"], "s")


if __name__ == "__main__":
    main()
