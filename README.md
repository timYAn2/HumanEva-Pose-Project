# HumanEva Pose Project

**MM811 · 3 × 3 pilot · 12 December 2026**

On this five-second walking clip, filtering the original video coordinates reduced motion error. Savitzky–Golay had the highest PCK, with **15 gains and 12 losses** against the unfiltered baseline. Butterworth lowered mean acceleration error by **65.6%**, from 0.7934 to 0.2728 px/frame². Both image treatments reduced PCK and added computation. These observations cover one source sequence only.

![PCK changes, acceleration error and compute for nine settings](results/comparison.png)

## Results

Each row uses 300/300 detected frames, 3,600 eligible joints and 3,600 finite prediction pairs. Decode failures, missing poses and invalid annotations were all zero. Both image treatments include the same mild bilateral denoising.

| Video | Coordinates | Hits | PCK@0.20 | Mean px | Mean torso units | Accel. error (px/frame²) | Compute (ms/frame) |
|---|---|---:|---:|---:|---:|---:|---:|
| Original | Raw | 3349 | 93.03% | 9.621 | 0.10841 | 0.7934 | 15.42 |
| Original | Butterworth | 3350 | 93.06% | 9.596 | 0.10814 | 0.2728 | 15.43 |
| Original | Savitzky–Golay | 3352 | 93.11% | 9.592 | 0.10810 | 0.3050 | 15.43 |
| CLAHE | Raw | 3326 | 92.39% | 9.669 | 0.10901 | 0.8996 | 20.29 |
| CLAHE | Butterworth | 3335 | 92.64% | 9.641 | 0.10872 | 0.2751 | 20.30 |
| CLAHE | Savitzky–Golay | 3334 | 92.61% | 9.637 | 0.10867 | 0.3148 | 20.30 |
| GLCAE | Raw | 3330 | 92.50% | 9.658 | 0.10897 | 0.8598 | 47.64 |
| GLCAE | Butterworth | 3339 | 92.75% | 9.631 | 0.10869 | 0.2732 | 47.65 |
| GLCAE | Savitzky–Golay | 3341 | 92.81% | 9.628 | 0.10865 | 0.3112 | 47.65 |

Acceleration error is the mean Euclidean difference of predicted and reference second differences in px/frame². Lower is better.

Compute time per frame includes preprocessing, model calls and offline coordinate filtering. It excludes decoding, initialization, hashing, file I/O and scoring. The three inference passes ran sequentially on Linux x86-64, Python 3.12.3, using XNNPACK CPU on a host with two RTX 4080 SUPER cards. The matrix took 29.03 s from cached input through scoring and CSV export. Compute FPS is a throughput estimate. Both filters require future frames.

[All metrics](results/summary.csv) · [JSON](results/summary.json) · [Joint results](results/joints.csv) · [Paired hit changes](results/paired.csv) · [Run settings and hashes](results/protocol.json)

## Protocol

- HumanEva-I, humaneva15, S2 / Walking 1 / Validate / C1. Original 640 × 480 AVI, 5000000/83263 fps, frames 119–418 inclusive, zero-based. Seven corrected OFS streams give a one-based C1 offset of 115. Synchronized frames 6–305 are one-based. The first 300 complete frames were fixed before baseline inference. Independent FFmpeg and PyAV checks matched 300/300 displayed YUV frames. The projected mocap overlays were checked at frames 119, 269 and 418. See the [joint conversion](https://github.com/facebookresearch/VideoPose3D/blob/main/data/ConvertHumanEva.m) and [split mapping](https://github.com/facebookresearch/VideoPose3D/blob/main/data/prepare_data_humaneva.py).
- One new MediaPipe Pose Landmarker Full instance per input. VIDEO mode, one pose, detection, presence and tracking thresholds all 0.5. All three output treatments share each input's raw predictions. The raw baseline point table matched the prior server run byte for byte.
- CLAHE acts on Y in YCrCb with clip limit 2 and an 8 × 8 tile grid. Our [Tian and Cohen GLCAE](https://www.ceremade.dauphine.fr/~cohen/mypapers/QiChongTianICCV2017Workshop_CPCV.pdf) implementation stretches RGB, applies hue-preserving global histogram mapping and local CLAHE, then blends via Laplacian pyramids. We chose four pyramid reductions and the smallest minimum-distortion lambda in the fixed grid in [matrix.py](matrix.py). The brightness sigma is 0.2. Both enhancements end with OpenCV bilateral filtering (diameter 5, color sigma 15, spatial sigma 2). The pilot settings were fixed before the matrix run without a parameter sweep.
- Offline forward–backward Butterworth uses a fourth-order design in second-order sections designed at 6 Hz and the measured frame rate. Savitzky–Golay uses 11 frames and degree 2 with interpolated edges. Filter x and y separately within valid runs. Break on missing points and chunk boundaries. Keep original estimates on runs too short for the filter. Never fill missing detections.
- The 12 joints are bilateral shoulders, elbows, wrists, hips, knees and ankles. PCK uses a radius of 0.20 times the distance from the reference shoulder midpoint to the hip midpoint. Missing predictions count as misses on eligible labels. Distance means use finite pairs, with a positive finite scale required for normalized values. Detection counts poses per submitted frame.
- Motion metrics use common valid points with 3,588 adjacent pairs and 3,576 consecutive triples. Velocity error compares first-difference vectors. Speed error compares their magnitudes. Jitter is mean predicted second-difference magnitude, which also captures genuine motion. Peak timing compares the strongest speed peaks per joint over each valid segment. Repeated walking cycles can put these peaks on different strides, so peak separation cannot measure filter latency reliably.
- This is a development pilot. Reserve all views and splits of S2 Walking 1 for development. Future tuning and held-out comparisons require separate source sequences. The small PCK differences on correlated frames do not establish a general advantage.

## Reproduce

Use Python 3.12, FFmpeg CLI 6.1 or newer and the [licensed HumanEva downloads](https://humaneva.is.tue.mpg.de/download.php). Keep the AVI, projected reference and generated trajectories private. Only code and aggregate measurements are included here.

```bash
umask 077
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
mkdir -p private
curl -fL https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task -o private/full.task
```

If starting with the official Linux CD7 and CD9 TAR volumes, corrected OFS ZIP and release code ZIP, place them under Downloads. The projection used Octave 10.3.0 and the official v1.1 beta tools. The verification pass bypasses the marker lookup cache for three samples.

```bash
unzip -oq "$HOME/Downloads/Release_Code_v1_1_beta.zip" -d private
python extract_s2.py "$HOME/Downloads" private/HE
octave-cli -qf --eval "args={fullfile(pwd,'private/HE'),fullfile(pwd,'private/Release_Code_v1_1_beta'),fullfile(pwd,'private/pilot')}; project_s2(args{:}); project_s2(args{:},true)"
```

Alternatively point the alignment command at an existing original AVI and corresponding projected MAT. Use fresh output directories. Check the manifest and GT overlays before inference. The model SHA-256 is enforced in code.

```bash
python baseline.py align runs/pilot-s2-walking1-c1 \
  --video 'private/HE/S2/Image_Data/Walking_1_(C1).avi' \
  --gt private/pilot/converted_15j/Validate/S2/Walking_1.mat --first 119 --count 300
# Review gt_119.png, gt_269.png, gt_418.png and frames.csv here.
python matrix.py runs/pilot-s2-walking1-c1 runs/matrix-repeat --model private/full.task
python verify_matrix.py runs/matrix-repeat
python plot_matrix.py runs/matrix-repeat
```

The verification script targets this complete 300-frame pilot. It checks the common reference, prediction and call hashes, point scores, velocity and acceleration errors, and exports paired and joint summaries. The main scorer also handles missing points. Hardware, library builds and RGB conversion can affect exact coordinates and timings. Regenerate the published chart with `python plot_matrix.py results`.
