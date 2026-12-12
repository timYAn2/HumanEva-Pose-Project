"""Compute point rows, then independently audit the CSV from raw coordinates."""

import csv
import math
from collections import defaultdict

import numpy as np

from reference import JOINTS


def number(x):
    return float(x) if np.isfinite(x) else None


def ratio(n, d):
    return n / d if d else None


def summary(errors, norm, eligible, hits):
    return {
        "hits": int(hits.sum()),
        "denominator": int(eligible.sum()),
        "pck_020": ratio(int(hits.sum()), int(eligible.sum())),
        "pixel_points": int(np.isfinite(errors).sum()),
        "mean_px": number(np.nanmean(errors)) if np.isfinite(errors).any() else None,
        "normalized_points": int(np.isfinite(norm).sum()),
        "mean_normalized": number(np.nanmean(norm)) if np.isfinite(norm).any() else None,
    }


def evaluate(frames, gt, pred, poses):
    sent = np.array([bool(int(f["decoded"])) for f in frames])
    if gt.shape != pred.shape or gt.shape != (len(frames), len(JOINTS), 2):
        raise ValueError("Frame and joint dimensions disagree")
    if poses.shape != sent.shape or np.any(poses & ~sent) or np.isfinite(pred[~poses]).any():
        raise ValueError("Pose and frame status disagree")
    gt_ok = np.isfinite(gt).all(axis=-1)
    pred_ok = np.isfinite(pred).all(axis=-1)
    indices = list(JOINTS)

    def center(part):
        return gt[:, [indices.index(side + "_" + part) for side in ("left", "right")]].mean(axis=1)

    scale = np.linalg.norm(center("shoulder") - center("hip"), axis=-1)
    scale[~np.isfinite(scale) | (scale <= 0)] = np.nan
    eligible = gt_ok & np.isfinite(scale[:, None])
    errors = np.full(eligible.shape, np.nan)
    paired = gt_ok & pred_ok
    errors[paired] = np.linalg.norm(pred[paired] - gt[paired], axis=-1)
    norm = errors / scale[:, None]
    hits = eligible & (errors <= 0.2 * scale[:, None])
    arrays = errors, norm, eligible, hits
    metrics = dict(
        planned=len(frames),
        decoded=int(sent.sum()),
        decode_failed=int((~sent).sum()),
        submitted=int(sent.sum()),
        with_pose=int(poses.sum()),
        no_pose=int((sent & ~poses).sum()),
        detection_rate=ratio(int(poses.sum()), int(sent.sum())),
        invalid_annotation_frames=int((~gt_ok.any(axis=1)).sum()),
        partial_annotation_frames=int((gt_ok.any(axis=1) & ~gt_ok.all(axis=1)).sum()),
        invalid_annotation_points=int((~gt_ok).sum()),
        invalid_scale_frames=int(np.isnan(scale).sum()),
        **summary(*arrays),
        by_joint={j: summary(*(a[:, k] for a in arrays)) for k, j in enumerate(JOINTS)},
    )
    rows = []
    for i, frame in enumerate(frames):
        for k, (joint, (h, m)) in enumerate(JOINTS.items()):
            rows.append(
                dict(
                    **frame,
                    submitted=int(sent[i]),
                    pose=int(poses[i]),
                    joint=joint,
                    he15=h,
                    mp33=m,
                    gt_x=number(gt[i, k, 0]),
                    gt_y=number(gt[i, k, 1]),
                    pred_x=number(pred[i, k, 0]),
                    pred_y=number(pred[i, k, 1]),
                    gt_valid=int(gt_ok[i, k]),
                    pred_valid=int(pred_ok[i, k]),
                    torso_px=number(scale[i]),
                    error_px=number(errors[i, k]),
                    normalized=number(norm[i, k]),
                    eligible=int(eligible[i, k]),
                    hit=int(hits[i, k]),
                )
            )
    return metrics, rows


def audit(path, expected):
    """Separate scalar implementation. Ignore all derived point columns."""
    groups = defaultdict(dict)
    with path.open() as f:
        for r in csv.DictReader(f):
            frame = groups[int(r["video_frame0"])]
            if r["joint"] in frame:
                raise ValueError("Duplicate joint")
            frame[r["joint"]] = r
    hits = denom = submitted = detected = 0
    errors, norms = [], []
    for frame in groups.values():
        if frame.keys() != JOINTS.keys():
            raise ValueError("Incomplete frame")
        ((sent, pose),) = {(int(r["submitted"]), int(r["pose"])) for r in frame.values()}
        submitted += sent
        detected += pose

        def pair(r, prefix):
            x, y = r[prefix + "_x"], r[prefix + "_y"]
            return (float(x), float(y)) if x and y else None

        gt = {j: pair(r, "gt") for j, r in frame.items()}
        torso = [gt[s + "_" + p] for p in ("shoulder", "hip") for s in ("left", "right")]
        scale = 0
        if all(torso):
            scale = math.hypot(*[(a + b - c - d) / 2 for a, b, c, d in zip(*torso)])
        for j, r in frame.items():
            if not gt[j]:
                continue
            denom += int(scale > 0)
            point = pair(r, "pred")
            if point:
                d = math.dist(point, gt[j])
                errors.append(d)
                if scale:
                    norms.append(d / scale)
                    hits += int(d <= 0.2 * scale)
    checks = {
        "planned": len(groups),
        "submitted": submitted,
        "with_pose": detected,
        "detection_rate": ratio(detected, submitted),
        "denominator": denom,
        "hits": hits,
        "pck_020": ratio(hits, denom),
        "pixel_points": len(errors),
        "normalized_points": len(norms),
        "mean_px": ratio(math.fsum(errors), len(errors)),
        "mean_normalized": ratio(math.fsum(norms), len(norms)),
    }
    for key, x in checks.items():
        y = expected[key]
        if x != y and (x is None or y is None or not math.isclose(x, y, abs_tol=1e-10)):
            raise ValueError(f"Audit failed for {key}: {x} vs {y}")
    return checks
