"""Temporal convention: VideoPose3D/data/prepare_data_humaneva.py, trial 1."""

import csv
import itertools

import numpy as np

# Validate starts at index 5. Each tuple has Train start, Train stop and
# sync_data for C1/C2/C3 (one based). Stops are exclusive.
INDEX = {
    "S1": {
        "Walking": (590, 1203, (82, 81, 82)),
        "Jog": (367, 740, (51, 51, 50)),
        "Box": (385, 789, (57, 57, 56)),
    },
    "S2": {
        "Walking": (438, 876, (115, 115, 114)),
        "Jog": (398, 795, (100, 100, 99)),
        "Box": (382, 734, (119, 119, 117)),
    },
    "S3": {
        "Walking": (448, 939, (80, 80, 80)),
        "Jog": (401, 842, (65, 65, 65)),
        "Box": (512, 1021, (1, 1, 1)),
    },
}

# ConvertHumanEva.m ExtractPose15 minus one, MediaPipe PoseLandmark enum.
JOINTS = {
    "left_shoulder": (2, 11),
    "left_elbow": (3, 13),
    "left_wrist": (4, 15),
    "right_shoulder": (5, 12),
    "right_elbow": (6, 14),
    "right_wrist": (7, 16),
    "left_hip": (8, 23),
    "left_knee": (9, 25),
    "left_ankle": (10, 27),
    "right_hip": (11, 24),
    "right_knee": (12, 26),
    "right_ankle": (13, 28),
}


def bounds(subject, action, split, camera):
    middle, end, sync = INDEX[subject][action]
    start, stop = (5, middle) if split == "Validate" else (middle, end)
    return start, stop, sync[int(camera[1]) - 1]


def validate_name(path, subject, stem):
    if subject not in path.parts[:-1] or path.stem.replace("_", " ") != stem:
        raise ValueError(f"Expected {subject}/.../{stem}, got {path}")


def from_mat(path, subject, action, split, length, cam):
    from scipy.io import loadmat

    validate_name(path, subject, action + " 1")
    if path.parent.name != subject or path.parent.parent.name != split:
        raise ValueError("Expected converted_15j/<split>/<subject>/<action>_1.mat")
    mat = loadmat(path, variable_names=["poses_2d", "poses_3d"])
    xy, xyz = mat["poses_2d"], mat["poses_3d"]
    if xy.shape != (3, length, 15, 2) or xyz.shape != (length, 15, 3):
        raise ValueError("Unexpected split length or joint layout")
    valid = np.isfinite(xyz).all(axis=(1, 2))
    result = xy[cam].astype(float)
    result[~valid] = np.nan
    # Number ALL runs, even invalid ones, exactly as in prepare_data_humaneva.
    chunks = []
    for i, (ok, group) in enumerate(itertools.groupby(valid)):
        chunks.extend([f"{action} 1 chunk{i}" if ok else ""] * len(list(group)))
    return result, chunks


def from_npz(path, subject, action, split, start, stop, cam, mapping):
    # Standard VideoPose3D dicts are pickled. Only use trusted local exports.
    if path.name != "data_2d_humaneva15_gt.npz":
        raise ValueError("Expected the projected GT archive, never a detection archive")
    with np.load(path, allow_pickle=True) as archive:
        meta = archive["metadata"].item()
        if meta["layout_name"] != "humaneva15" or meta["num_joints"] != 15:
            raise ValueError("Wrong GT layout")
        seq = archive["positions_2d"].item()[split + "/" + subject]
    prefix = action + " 1 chunk"
    data = {k: v[cam] for k, v in seq.items() if k.startswith(prefix)}
    if mapping:
        with mapping.open() as f:
            spans = [
                (r["chunk"], int(r["start"]), int(r["stop"]))
                for r in csv.DictReader(f)
                if (r["subject"], r["split"], r["action"]) == (subject, split, action + " 1")
            ]
    elif set(data) == {prefix + "0"} and len(data[prefix + "0"]) == stop - start:
        spans = [(prefix + "0", start, stop)]
    else:
        raise ValueError(
            "Unresolved chunk origins. Supply the MAT or original valid chunk mapping."
        )
    if not data or len(spans) != len(data) or {s[0] for s in spans} != set(data):
        raise ValueError("GT and mapping disagree")
    result = np.full((stop - start, 15, 2), np.nan)
    chunks = [""] * (stop - start)
    prev = start
    for name, lo, hi in sorted(spans, key=lambda x: x[1]):
        if not prev <= lo < hi <= stop or data[name].shape != (hi - lo, 15, 2):
            raise ValueError("Overlapping or inconsistent GT ranges")
        result[lo - start : hi - start] = data[name]
        chunks[lo - start : hi - start] = [name] * (hi - lo)
        prev = hi
    return result, chunks


def load_reference(args):
    start, stop, sync = bounds(args.subject, args.action, args.split, args.camera)
    cam = int(args.camera[1]) - 1
    if args.gt.suffix == ".mat":
        if args.mapping:
            raise ValueError("MAT already includes original split rows")
        xy, chunks = from_mat(args.gt, args.subject, args.action, args.split, stop - start, cam)
    else:
        xy, chunks = from_npz(
            args.gt, args.subject, args.action, args.split, start, stop, cam, args.mapping
        )
    xy = xy[:, [h for h, _ in JOINTS.values()]]
    finite = xy[np.isfinite(xy).all(axis=-1)]
    if not len(finite) or np.max(np.abs(finite)) <= 2:
        raise ValueError("Missing projected GT or normalized coordinates")
    return start, stop, sync, xy, chunks


def choose_window(xy, chunks, count, requested=None):
    """Choose the earliest complete GT run. Explicit windows retain gaps."""
    if requested is not None:
        if not 0 <= requested <= len(xy) - count:
            raise ValueError("Requested window exceeds split")
        return requested
    run = 0
    for i, ok in enumerate(np.isfinite(xy).all(axis=(1, 2))):
        if i and chunks[i] != chunks[i - 1]:
            run = 0
        run = run + 1 if ok and chunks[i] else 0
        if run == count:
            return i + 1 - count
    raise ValueError("No complete GT run of requested length in this split")


def source_timing(path, start, stop, sync, camera):
    """Cross-check the optional official OFS-derived arrays from project_s2.m."""
    if path.suffix != ".mat":
        return {}, {}
    from scipy.io import loadmat

    names = ["frames1", "video0", "mocap1", "base", "rate", "sync1", "ofs"]
    mat = loadmat(path, variable_names=names, squeeze_me=True)
    if not set(names).intersection(mat):
        return {}, {}
    if not all(n in mat for n in names):
        raise ValueError("Incomplete synchronization trace")
    cam = int(camera[1]) - 1
    original = np.arange(start, stop)
    ofs = mat["ofs"]
    if ofs.shape != (7, 3) or np.any(~np.isfinite(ofs)) or np.any(ofs[:, 2] <= 0):
        raise ValueError("Expected 7 valid OFS records")
    offsets = ofs[:, 0] + (ofs[0, 1] - ofs[:, 1]) / ofs[:, 2]
    rate = float(ofs[:, 2].mean())
    t0 = ofs[0, 1] - (offsets.min() - 1) * rate
    shifted = offsets - offsets.min() + 1 + max(0, 1 - t0) / rate
    base = max(1, float(t0))
    frames = base + original * rate
    if not (
        np.array_equal(mat["frames1"], original + 1)
        and np.array_equal(mat["video0"][:, cam], original + sync - 1)
        and np.array_equal(np.floor(shifted + 0.5), mat["sync1"])
        and mat["sync1"][cam] == sync
        and np.isclose(rate, mat["rate"], rtol=0, atol=1e-10)
        and np.isclose(base, mat["base"], rtol=0, atol=1e-10)
        and np.allclose(frames, mat["mocap1"], rtol=0, atol=1e-9)
    ):
        raise ValueError("OFS, MAT and expected source indices disagree")
    details = {
        "camera_order": ["C1", "C2", "C3", "BW1", "BW2", "BW3", "BW4"],
        "ofs": ofs.tolist(),
        "image_offsets_1based": mat["sync1"].tolist(),
        "mocap_base1": base,
        "mocap_step": rate,
    }
    return dict(enumerate(frames.tolist())), details
