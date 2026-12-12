"""Independent paired checks for the complete S2 pilot and aggregate export."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from baseline import sha, table
from matrix import INPUTS, OUTPUTS
from scoring import audit


def verify(root):
    protocol = json.loads((root / "protocol.json").read_text())
    totals = json.loads((root / "summary.json").read_text())
    keys = [(i, o) for i in INPUTS for o in OUTPUTS]
    if [(m["input"], m["output"]) for m in totals] != keys:
        raise ValueError("Expected exactly nine cells in protocol order")
    paired = []
    joints = []
    for i, m in enumerate(totals):
        inp, out = m["input"], m["output"]
        d = root / inp / out
        meta = json.loads((d.parent / "inference.json").read_text())
        if (
            meta["alignment_sha256"] != protocol["alignment_sha256"]
            or meta["sha256"] != protocol["model_sha256"]
        ):
            raise ValueError("Input identity changed")
        for file in ["predictions.npz", "calls.csv"]:
            if sha(d.parent / file) != meta[file.split(".")[0] + "_sha256"]:
                raise ValueError("Input prediction or timings changed")
        metrics = json.loads((d / "metrics.json").read_text())
        if any(m[k] != v for k, v in metrics.items() if k != "by_joint"):
            raise ValueError("Summary disagrees with cell")
        audit(d / "points.csv", m)
        with (d / "points.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        identity = [
            tuple(
                r[k]
                for k in (
                    "video_frame0",
                    "timestamp_ms",
                    "joint",
                    "gt_x",
                    "gt_y",
                    "eligible",
                    "chunk",
                )
            )
            for r in rows
        ]
        if i == 0:
            reference = identity
        if identity != reference or len(rows) != 3600 or m["common_points"] != 3600:
            raise ValueError("Expected complete paired pilot")

        def xy(prefix, rows=rows):
            return np.array(
                [(r[prefix + "_x"], r[prefix + "_y"]) for r in rows], float
            ).reshape(300, 12, 2)

        p, g = xy("pred"), xy("gt")
        scale = np.linalg.norm((g[:, 0] + g[:, 3] - g[:, 6] - g[:, 9]) / 2, axis=-1)
        hit = np.linalg.norm(p - g, axis=-1) <= 0.2 * scale[:, None]
        if i == 0:
            base = hit
        if hit.sum() != m["hits"] or not np.isclose(
            m["delta_pck_pp"], 100 * (hit.mean() - base.mean())
        ):
            raise ValueError("Paired PCK mismatch")
        for k, field in [(1, "velocity_error_px_frame"), (2, "accel_error_px_frame2")]:
            err = np.linalg.norm(np.diff(p - g, n=k, axis=0), axis=-1).mean()
            np.testing.assert_allclose(err, m[field], atol=1e-10)
        paired.append(
            {
                "input": inp,
                "output": out,
                "gained": int((hit & ~base).sum()),
                "lost": int((~hit & base).sum()),
                "net": int(hit.sum() - base.sum()),
            }
        )
        for j, (name, values) in enumerate(metrics["by_joint"].items()):
            if name != rows[j]["joint"] or values["hits"] != int(hit[:, j].sum()):
                raise ValueError("Joint mismatch")
            joints.append(dict(input=inp, output=out, joint=name, **values))
    table(root / "paired.csv", paired)
    table(root / "joints.csv", joints)
    print(
        "PASS 9 x 3600 rows, common GT, hits, distances, poses, motion and 108 joint summaries"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    verify(parser.parse_args().root)
