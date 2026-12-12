"""Local integration test only. No HumanEva video, GT, or benchmark results."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import av
import numpy as np
from PIL import Image
from scipy.io import savemat

HERE = Path(__file__).resolve().parent


def fixture(root):
    video = root / "S2/Image_Data/Walking_1_(C1).avi"
    mat = root / "converted_15j/Validate/S2/Walking_1.mat"
    video.parent.mkdir(parents=True)
    mat.parent.mkdir(parents=True)
    photo = HERE.parent / ".mm811-human-review/photo-comparison/embedded-Im8.png"
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    with av.open(str(video), "w") as writer:
        stream = writer.add_stream("ffv1", rate=60)
        stream.width, stream.height, stream.pix_fmt = 640, 480, "yuv420p"
        for i in range(131):
            if i == 122 and photo.exists():
                pixels[40:440] = np.asarray(Image.open(photo).convert("RGB").resize((640, 400)))
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                writer.mux(packet)
        for packet in stream.encode():
            writer.mux(packet)
    xy = np.full((3, 433, 15, 2), 100.0)
    xy[:, :, [8, 11], 1] = 200
    xyz = np.ones((433, 15, 3))
    xyz[1] = np.nan
    xy[:, 1] = np.nan
    savemat(mat, {"poses_2d": xy, "poses_3d": xyz})
    return video, mat


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        video, mat = fixture(root)
        out = root / "smoke"

        def cli(step, *args):
            subprocess.run([sys.executable, HERE / "baseline.py", step, out, *args], check=True)

        cli("align", "--video", video, "--gt", mat, "--count", "12", "--first", "119", "--fixture")
        cli(
            "infer",
            "--model",
            sys.argv[1]
            if len(sys.argv) > 1
            else HERE.parent / ".mm811-human-review/pose-overlays/pose_landmarker_full.task",
        )
        cli("score")
        metrics = json.loads((out / "original/metrics.json").read_text())
        assert metrics["role"] == "synthetic-test"
        assert metrics["submitted"] == 12 and metrics["denominator"] == 132
        assert metrics["no_pose"] >= 1 and metrics["invalid_annotation_frames"] == 1
        assert all(
            len(list(out.glob(pattern))) == 3 for pattern in ["gt_*.png", "original/pred_*.png"]
        )
        assert (out / "original/audit.json").is_file()
        print("PASS synthetic test only: decode, VIDEO, missing GT, misses, overlays, point audit")
