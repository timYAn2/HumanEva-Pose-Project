"""Paired, offline 3 x 3 pilot on the immutable baseline manifest."""

import argparse
import itertools
import platform
import shlex
import sys
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.signal import butter, savgol_filter, sosfiltfilt

import baseline as base
from scoring import audit, evaluate

INPUTS = ("original", "clahe", "glcae")
OUTPUTS = ("raw", "butterworth", "savgol")
CFG = {
    "clip": 2.0,
    "tiles": 8,
    "bilateral": [5, 15, 2],
    "lambdas": [0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
    "sigma": 0.2,
    "pyramid_reductions": 4,
    "cutoff_hz": 6.0,
    "order": 4,
    "window": 11,
    "degree": 2,
}


def global_map(gray):
    # Tian and Cohen (ICCVW 2017), Eqs. 6, 9, 10. First minimum on a fixed grid.
    h = np.bincount(gray.ravel(), minlength=256) / gray.size
    levels = np.flatnonzero(h)

    def candidate(lam):
        lut = np.floor(255 * np.cumsum((h + lam / 256) / (1 + lam)) + 0.5).astype(
            np.uint8
        )
        starts = np.r_[0, np.flatnonzero(np.diff(lut[levels])) + 1]
        ends = np.r_[starts[1:] - 1, len(levels) - 1]
        return int(max(levels[ends] - levels[starts])), lam, lut

    return min(candidate(lam) for lam in CFG["lambdas"])[2]


def recolor(rgb, y, target):
    # Eq. 4, endpoint-safe for black and white.
    gain = np.where(
        target <= y,
        target / np.maximum(y, 1e-6),
        (255 - target) / np.maximum(255 - y, 1e-6),
    )
    return (rgb - y[..., None]) * gain[..., None] + target[..., None]


def weight(y):
    x = y / 255
    contrast = np.abs(cv2.Laplacian(x, cv2.CV_32F))
    exposure = np.exp(-0.5 * ((x - 0.5) / CFG["sigma"]) ** 2)
    return np.minimum(contrast, exposure)


def fuse(g, l, w):
    # Laplacian image pyramids and a Gaussian weight pyramid.
    def up(x, like):
        return cv2.pyrUp(x, dstsize=like.shape[1::-1])

    bands = []
    for _ in range(CFG["pyramid_reductions"]):
        a, b = cv2.pyrDown(g), cv2.pyrDown(l)
        bands.append(
            (g - up(a, g)) * w[..., None] + (l - up(b, l)) * (1 - w[..., None])
        )
        g, l, w = a, b, cv2.pyrDown(w)
    x = g * w[..., None] + l * (1 - w[..., None])
    for band in reversed(bands):
        x = up(x, band) + band
    return x


def enhance(rgb, method, clahe):
    if method == "original":
        return rgb
    if method == "clahe":
        ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
        ycc[:, :, 0] = clahe.apply(ycc[:, :, 0])
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2RGB)
    elif method == "glcae":
        lo, hi = int(rgb.min()), int(rgb.max())
        if hi == lo:
            return rgb.copy()
        x = (rgb.astype(np.float32) - lo) * (255 / (hi - lo))
        y = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
        gray = np.rint(y).astype(np.uint8)
        g = global_map(gray)[gray].astype(np.float32)
        l = clahe.apply(gray).astype(np.float32)
        a, b = weight(g), weight(l)
        w = np.divide(a, a + b, out=np.full_like(a, 0.5), where=(a + b) > 0)
        out = np.clip(
            np.rint(fuse(recolor(x, y, g), recolor(x, y, l), w)), 0, 255
        ).astype(np.uint8)
    else:
        raise ValueError(method)
    return cv2.bilateralFilter(out, *CFG["bilateral"])


def segments(valid, links):
    idx = np.flatnonzero(valid)
    if len(idx):
        split = (np.diff(idx) != 1) | ~links[idx[:-1]]
        yield from np.split(idx, np.flatnonzero(split) + 1)


def filtered(pred, links, method, fps):
    if method == "raw":
        return pred
    if method not in OUTPUTS:
        raise ValueError(method)
    out = pred.copy()
    sos = butter(CFG["order"], CFG["cutoff_hz"], fs=fps, output="sos")
    pad = 3 * (2 * len(sos) + 1)
    for j in range(pred.shape[1]):
        for idx in segments(np.isfinite(pred[:, j]).all(axis=1), links):
            xy = pred[idx, j]
            if method == "butterworth" and len(idx) > pad:
                out[idx, j] = sosfiltfilt(sos, xy, axis=0, padlen=pad)
            elif method == "savgol" and len(idx) >= CFG["window"]:
                out[idx, j] = savgol_filter(
                    xy, CFG["window"], CFG["degree"], axis=0, mode="interp"
                )
    return out


def motion(gt, pred, shared, links, fps):
    def norm(x):
        return np.linalg.norm(x, axis=-1)

    def mean(x):
        return float(x.mean()) if x.size else None

    keep = shared[:-1] & shared[1:] & links[:, None]
    triple = keep[:-1] & keep[1:]
    v, u = np.diff(pred, axis=0), np.diff(gt, axis=0)
    a, b = np.diff(v, axis=0), np.diff(u, axis=0)
    peaks = []
    for j in range(gt.shape[1]):
        for idx in segments(shared[:, j], links):
            if len(idx) >= 3:
                peak = lambda x, idx=idx, j=j: int(np.argmax(norm(x[idx[:-1], j])))
                peaks.append(abs(peak(v) - peak(u)))
    return {
        "velocity_pairs": int(keep.sum()),
        "accel_triples": int(triple.sum()),
        "velocity_error_px_frame": mean(norm(v - u)[keep]),
        "speed_error_px_frame": mean(np.abs(norm(v) - norm(u))[keep]),
        "accel_error_px_frame2": mean(norm(a - b)[triple]),
        "jitter_px_frame2": mean(norm(a)[triple]),
        "peak_segments": len(peaks),
        "peak_speed_mae_ms": mean(np.asarray(peaks) * 1000 / fps),
    }


def run(src, dest, model):
    cv2.setNumThreads(1)
    info, frames = base.inputs(src)
    fps = float(Fraction(info["fps"]))
    gt = np.load(src / "gt.npy")
    links = np.array(
        [
            int(b["video_frame0"]) == int(a["video_frame0"]) + 1
            and a["chunk"] == b["chunk"]
            and bool(a["chunk"])
            for a, b in itertools.pairwise(frames)
        ],
        dtype=bool,
    )
    dest.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    meta = {
        "start_utc": datetime.now(UTC).isoformat(),
        "command": shlex.join(sys.argv),
        "host": platform.node(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "settings": CFG,
        "inputs": INPUTS,
        "outputs": OUTPUTS,
        "fps": fps,
        "model_sha256": base.sha(model),
        "alignment_sha256": base.sha(src / "alignment.json"),
        "code": {p.name: base.sha(p) for p in Path(__file__).parent.glob("*.py")},
    }
    base.save(dest / "protocol.json", meta)
    raw = {}
    for method in INPUTS:
        clahe = cv2.createCLAHE(CFG["clip"], (CFG["tiles"],) * 2)
        transform = (
            None
            if method == "original"
            else lambda rgb, method=method, clahe=clahe: enhance(rgb, method, clahe)
        )
        print("Input", method, flush=True)
        raw[method] = base.infer(
            SimpleNamespace(out=src, model=model),
            destination=dest / method,
            transform=transform,
        )
    shared = np.isfinite(gt).all(axis=-1)
    for p, _, _ in raw.values():
        shared &= np.isfinite(p).all(axis=-1)
    summary = []
    for method, (p, poses, calls) in raw.items():
        n = sum(c["submitted"] for c in calls)
        if not n:
            raise ValueError("No frames submitted")
        pre = sum(c["preprocess_s"] or 0 for c in calls)
        inf = sum(c["call_s"] or 0 for c in calls)
        for filt in OUTPUTS:
            cell = dest / method / filt
            cell.mkdir()
            t = perf_counter()
            xy = filtered(p, links, filt, fps)
            post = perf_counter() - t if filt != "raw" else 0.0
            if not np.array_equal(np.isfinite(p), np.isfinite(xy)):
                raise ValueError("Filter changed keypoint availability")
            m, rows = evaluate(frames, gt, xy, poses)
            base.table(cell / "points.csv", rows)
            base.save(cell / "audit.json", audit(cell / "points.csv", m))
            common, _ = evaluate(
                frames, gt, np.where(shared[..., None], xy, np.nan), poses
            )
            m.update(motion(gt, xy, shared, links, fps))
            m.update(
                input=method,
                output=filt,
                common_points=common["pixel_points"],
                common_px=common["mean_px"],
                common_normalized=common["mean_normalized"],
                pre_ms=pre * 1000 / n,
                infer_ms=inf * 1000 / n,
                post_ms=post * 1000 / n,
                compute_ms=(pre + inf + post) * 1000 / n,
                compute_fps=n / (pre + inf + post),
            )
            base.save(cell / "metrics.json", m)
            summary.append({k: v for k, v in m.items() if k != "by_joint"})
    for row in summary:
        row["delta_pck_pp"] = 100 * (row["pck_020"] - summary[0]["pck_020"])
    base.table(dest / "summary.csv", summary)
    base.save(dest / "summary.json", summary)
    base.save(dest / "elapsed.json", {"wall_s": perf_counter() - start})
    print("Completed", len(summary), "cells in", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--model", type=Path, default=base.MODEL)
    args = parser.parse_args()
    run(args.source, args.destination, args.model)
