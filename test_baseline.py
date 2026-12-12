import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from baseline import align, inputs, table
from reference import (
    JOINTS,
    bounds,
    choose_window,
    from_npz,
    source_timing,
    validate_name,
)
from scoring import audit, evaluate
from smoke import fixture


class Scores(unittest.TestCase):
    def setUp(self):
        self.frames = [{"decoded": 1, "video_frame0": 119}]
        self.gt = np.zeros((1, 12, 2))
        self.gt[0, 6:, 1] = 100
        self.gt[0, [0, 6], 0] = -20
        self.gt[0, [3, 9], 0] = 20

    def check(self, pred, poses=(True,)):
        m, rows = evaluate(self.frames, self.gt, pred, np.array(poses))
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "points.csv"
            table(file, rows)
            audit(file, m)
            with self.assertRaises(ValueError):
                audit(file, dict(m, hits=m["hits"] + 1))
        return m

    def test_perfect(self):
        m = self.check(self.gt.copy())
        self.assertEqual((m["hits"], m["denominator"], m["pixel_points"]), (12, 12, 12))
        self.assertEqual((m["mean_px"], m["mean_normalized"], m["detection_rate"]), (0, 0, 1))

    def test_miss(self):
        m = self.check(np.full_like(self.gt, np.nan), (False,))
        self.assertEqual((m["hits"], m["denominator"], m["pixel_points"]), (0, 12, 0))
        self.assertEqual((m["detection_rate"], m["no_pose"], m["mean_px"]), (0, 1, None))

    def test_edge_missing_and_nan(self):
        pred = self.gt.copy()
        pred[0, 0, 0] += 20
        pred[0, 2, 0] += 20.001
        pred[0, 3, 0] = np.inf
        self.gt[0, 4] = np.nan
        m = self.check(pred)
        self.assertEqual((m["hits"], m["denominator"], m["pixel_points"]), (9, 11, 10))
        self.assertAlmostEqual(m["mean_px"], 4.0001)
        self.assertAlmostEqual(m["mean_normalized"], 0.040001)
        self.assertEqual(m["by_joint"]["left_shoulder"]["hits"], 1)

    def test_decode_failure_and_invalid_gt(self):
        self.gt = self.gt.repeat(3, axis=0)
        self.gt[1] = np.nan
        self.frames.extend(
            [{"decoded": 1, "video_frame0": 120}, {"decoded": 0, "video_frame0": 121}]
        )
        pred = self.gt.copy()
        pred[2] = np.nan
        m = self.check(pred, (True, False, False))
        self.assertEqual(
            (m["submitted"], m["decode_failed"], m["no_pose"], m["with_pose"]), (2, 1, 1, 1)
        )
        self.assertEqual(
            (m["detection_rate"], m["pck_020"], m["invalid_annotation_frames"]), (0.5, 0.5, 1)
        )

    def test_zero_scale(self):
        self.gt[0, 6:] = self.gt[0, :6]
        m = self.check(self.gt)
        self.assertEqual((m["denominator"], m["pixel_points"], m["normalized_points"]), (0, 12, 0))
        self.assertIsNone(m["pck_020"])
        self.assertIsNone(m["mean_normalized"])


class Alignment(unittest.TestCase):
    def test_official_timing_and_one_frame_shift(self):
        from scipy.io import savemat

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.mat"
            offsets = np.array([115, 115, 114, 1, 2, 2, 2])
            trace = {
                "ofs": np.column_stack((offsets, np.ones(7), np.full(7, 2))),
                "base": 1.0,
                "rate": 2.0,
                "frames1": np.arange(6, 9),
                "video0": np.arange(5, 8)[:, None] + offsets[None, :3] - 1,
                "mocap1": np.arange(11, 16, 2),
                "sync1": offsets,
            }
            savemat(path, trace)
            self.assertEqual(source_timing(path, 5, 8, 115, "C1")[0][0], 11.0)
            trace["video0"][1, 0] += 1
            savemat(path, trace)
            with self.assertRaises(ValueError):
                source_timing(path, 5, 8, 115, "C1")

    def test_indices_and_identity(self):
        self.assertEqual(bounds("S2", "Walking", "Validate", "C1"), (5, 438, 115))
        self.assertEqual(bounds("S2", "Walking", "Train", "C3"), (438, 876, 114))
        self.assertEqual(
            list(JOINTS.values()),
            list(zip(range(2, 14), [11, 13, 15, 12, 14, 16, 23, 25, 27, 24, 26, 28])),
        )
        with self.assertRaises(ValueError):
            validate_name(Path("S1/Walking_1_(C1).avi"), "S2", "Walking 1 (C1)")

    def test_complete_npz_pilot(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data_2d_humaneva15_gt.npz"
            runs = {"Walking 1 chunk0": [np.full((433, 15, 2), c) for c in [110, 220, 330]]}
            np.savez(
                path,
                metadata={"layout_name": "humaneva15", "num_joints": 15},
                positions_2d={"Validate/S2": runs},
            )
            xy, chunks = from_npz(path, "S2", "Walking", "Validate", 5, 438, 0, None)
            offset = choose_window(xy, chunks, 300)
            start, _, sync = bounds("S2", "Walking", "Validate", "C1")
            first = start + sync - 1 + offset
            self.assertEqual((xy[0, 0, 0], first, first + 299), (110, 119, 418))

    def test_npz_must_resolve_gaps(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "data_2d_humaneva15_gt.npz"
            runs = {
                f"Walking 1 chunk{i}": [np.full((2, 15, 2), c + i * 10) for c in [1, 2, 3]]
                for i in [0, 2]
            }
            np.savez(
                path,
                metadata={"layout_name": "humaneva15", "num_joints": 15},
                positions_2d={"Validate/S2": runs},
            )
            args = (path, "S2", "Walking", "Validate", 5, 10, 2)
            with self.assertRaises(ValueError):
                from_npz(*args, None)
            with self.assertRaises(ValueError):
                from_npz(Path("data_2d_humaneva15_detectron_pt_coco.npz"), *args[1:], None)
            mapping = Path(d) / "map.csv"
            mapping.write_text(
                "subject,split,action,chunk,start,stop\nS2,Validate,Walking 1,Walking 1 chunk0,5,7\nS2,Validate,Walking 1,Walking 1 chunk2,8,10\n"
            )
            xy, chunks = from_npz(*args, mapping)
            self.assertEqual((xy[1, 0, 0], xy[3, 0, 0]), (3, 23))
            self.assertTrue(np.isnan(xy[2]).all())
            with self.assertRaises(ValueError):
                choose_window(xy, chunks, 3)
            self.assertEqual(choose_window(xy, chunks, 3, 1), 1)

    def test_mat_frame_mapping_freeze(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            video, gt = fixture(root)
            out = root / "test"
            a = SimpleNamespace(
                out=out,
                video=video,
                gt=gt,
                mapping=None,
                subject="S2",
                action="Walking",
                split="Validate",
                camera="C1",
                first=None,
                count=10,
                fixture=True,
            )
            align(a)
            info, frames = inputs(out)
            self.assertEqual(info["samples"], [121, 126, 130])
            self.assertEqual(
                [
                    frames[0][x]
                    for x in (
                        "video_frame0",
                        "video_frame1",
                        "pts",
                        "annotation_index",
                        "mat_row1",
                        "timestamp_ms",
                        "chunk",
                    )
                ],
                ["121", "122", "121", "7", "3", "2017", "Walking 1 chunk2"],
            )
            self.assertEqual(frames[-1]["pts"], "130")
            self.assertEqual(json.loads((out / "plan.json").read_text())["role"], "synthetic-test")
            with (out / "frames.csv").open("a") as f:
                f.write("changed")
            with self.assertRaises(ValueError):
                inputs(out)


if __name__ == "__main__":
    unittest.main()
