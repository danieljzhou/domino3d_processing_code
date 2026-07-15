# 3D Domino Processing Pipeline

This folder is the student-facing version of the domino 3D reconstruction code.
It is organized as a numbered stage-based pipeline with dataset settings in
`dataset.yaml`, so a new trial should not require editing Python source files.

## Folder Layout

```text
v3_student/
  README.md
  requirements.txt
  1_calibrate_intrinsics.py
  2_click_scene_landmarks.py
  3_solve_scene_extrinsics.py
  4_track_dominoes.py
  5_reconstruct_3d.py
  6_plot_velocity.py
  run_pipeline.py
  helpers/
    config.py
    geometry.py
    script_args.py
    color_utils.py
  datasets/
    2026-06-11_13-31-54/
      dataset.yaml
```

Only the numbered stage scripts and `run_pipeline.py` sit at the top level; everything
else they share lives in `helpers/`: `config.py` loads dataset settings, `geometry.py`
defines the shared domino box model (dimensions, corner names, edges/faces) that
stages 3-6 all import, and `script_args.py` handles the common `--dataset` flag.

## Dataset Setup

Copy the example dataset folder and edit `dataset.yaml`:

```yaml
name: 2026-06-11_13-31-54
data_root: /Users/aiqizhang/Desktop/Summer_2026/domino/DCE_2026/data
raw_dir: raw
cam0_serial: "23186676"
cam1_serial: "22045455"
n_dominoes: 10
n_color_classes: 3
spacing_mm: 30.0
domino:
  thickness_mm: 7.5
  width_mm: 24.0
  height_mm: 48.0
frame_range:
  start: 0
  end: 1200
  step: 1
calibration:
  intrinsics_file: /Users/aiqizhang/Desktop/Summer_2026/domino/DCE_2026/data/calib/stereo_calibration.npz
  chessboard_inner_corners: [7, 4]
  square_mm: 20.0
bayer: RGGB
```

The raw frame files are expected at:

```text
<data_root>/<name>/<raw_dir>/cam0_<serial>_frame_000000.npy
<data_root>/<name>/<raw_dir>/cam1_<serial>_frame_000000.npy
```

## Running the Pipeline

From this folder:

```bash
python run_pipeline.py --dataset datasets/2026-06-11_13-31-54
```

`run_pipeline.py` runs each numbered stage in order (as a subprocess) and stops
with the next command to run when a manual step is needed.

## Stages

**1. Intrinsic calibration**

```bash
python 1_calibrate_intrinsics.py
```

Creates `stereo_calibration.npz`. The intrinsics are used by the experiment pipeline. The checkerboard stereo `R,T` are diagnostic only, since the camera rig moved after calibration.

**2. Click frame-zero scene landmarks** (manual, one-time)

```bash
python 2_click_scene_landmarks.py --dataset datasets/2026-06-11_13-31-54
```

Click the visible box corners for each domino in both camera views. Writes `<session>/keyframes.py`.

**3. Solve scene extrinsics**

```bash
python 3_solve_scene_extrinsics.py --dataset datasets/2026-06-11_13-31-54
```

Uses the frame-zero domino chain in the actual experiment footage (a known-size object) to recover the camera pair's relative pose. Writes:

```text
<session>/scene_extrinsics.npz
<session>/scene_fit_cam0.png
<session>/scene_fit_cam1.png
```

Check the printed recovered height, spacing, and baseline straightness before trusting the result.

**4. Track dominoes**

```bash
python 4_track_dominoes.py --dataset datasets/2026-06-11_13-31-54
```

KLT-tracks the frame-zero corners through every frame and fits each domino's full 6-DOF pose per frame. Writes:

```text
<session>/domino_poses.csv
<session>/track_cam0.mp4
<session>/track_cam1.mp4
```

**5. Reconstruct in 3D**

```bash
python 5_reconstruct_3d.py --dataset datasets/2026-06-11_13-31-54
```

Renders the tracked poses as solid 3D boxes from a novel viewpoint (proof the reconstruction is genuinely 3D, not a repainted camera view). Writes:

```text
<session>/reconstruction_3d.csv
<session>/reconstruction_3d.mp4
```

**6. Plot velocities**

```bash
python 6_plot_velocity.py --dataset datasets/2026-06-11_13-31-54
```

LOESS-smooths and differentiates the poses into per-domino linear/angular velocity, so the topple wave is visible as a moving peak. Writes:

```text
<session>/velocity_6dof.csv
<session>/velocity_6dof.png
```

## Coordinate Convention

```text
x = along the domino chain
y = track depth / toward the camera
z = upward
```

The reconstruction is pose-based: the tracker estimates full 6-DOF domino poses from stereo corner tracking, and `5_reconstruct_3d.py` renders those rigid-box poses in 3D. It is not a point-by-point triangulation video.


