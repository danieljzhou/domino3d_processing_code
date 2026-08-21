"""
Driver for the domino 3D processing pipeline.

Runs stages 3-6 (extrinsics, tracking, reconstruction, velocity) in order,
each as its own subprocess, checking its expected output file exists
before moving on. Stages 1-2 (intrinsic calibration, frame-zero corner
labeling) require manual setup and are not run automatically; if missing,
this prints the command to run and stops.

Typical use:

    python run_pipeline.py --dataset datasets/2026-06-11_13-31-54
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

from helpers import config as cfg

HERE = os.path.dirname(os.path.abspath(__file__))


def log(message):
    """Print a section header, to visually separate one pipeline stage's output from the next."""
    print(f"\n========== {message} ==========")


def has_frame0_corners(sess):
    """Return whether this trial already has frame-zero corner labels, in keyframes.py or legacy scene_landmarks.py."""
    kf = os.path.join(sess, "keyframes.py")
    if os.path.exists(kf):
        try:
            ns = {}
            with open(kf, "r") as f:
                exec(f.read(), ns)
            if any(r[0] == cfg.FRAME_LO for r in ns.get("KEYFRAMES", [])):
                return True
        except Exception:
            pass
    return os.path.exists(os.path.join(sess, "scene_landmarks.py"))


def require_file(path, message, command=None):
    """Return whether `path` exists; if not, print `message` and, if given, the command that would create it."""
    if os.path.exists(path):
        return True
    print(message)
    if command:
        print("\nRun:")
        print(f"  {command}")
    return False


def run_stage(script, dataset_args):
    """Run one numbered stage script as its own subprocess (not imported, since its name starts with a digit); raises on failure."""
    result = subprocess.run([sys.executable, os.path.join(HERE, script), *dataset_args])
    if result.returncode != 0:
        raise SystemExit(f"{script} failed (exit {result.returncode})")


def main(argv=None):
    """Run every pipeline stage for one dataset, in order, stopping at the first missing prerequisite."""
    parser = argparse.ArgumentParser(description="Run the 3D domino student processing pipeline.")
    parser.add_argument("--dataset", default=None, help="Dataset folder containing dataset.yaml.")
    parser.add_argument("--skip-plots", action="store_true", help="Run reconstruction but skip the velocity plot.")
    args = parser.parse_args(argv)

    cfg.set_dataset(args.dataset)
    dataset_path = args.dataset or cfg.DATASET_DIR
    dataset_args = ["--dataset", dataset_path]
    sess = cfg.session_dir()
    (l0, s0), (l1, s1) = cfg.cams()

    log(f"dataset {cfg.ACTIVE}")
    print(f"session: {sess}")
    print(f"raw:     {cfg.RAW_DIR}")
    print(f"cam0={s0}  cam1={s1}  dominoes={cfg.N_DOMINOES}  spacing={cfg.SPACING_MM:g} mm")

    if not require_file(
        cfg.INTRINSICS_NPZ,
        f"Intrinsic calibration is missing: {cfg.INTRINSICS_NPZ}",
        "python 1_calibrate_intrinsics.py",
    ):
        return 1

    if not has_frame0_corners(sess):
        log("missing frame-zero landmarks")
        print("Click frame-0 corners in both cameras before solving extrinsics or tracking.")
        print("\nRun:")
        print(f"  python 2_click_scene_landmarks.py --dataset {dataset_path}")
        return 1

    log("scene extrinsics")
    run_stage("3_solve_scene_extrinsics.py", dataset_args)

    if not require_file(
        os.path.join(sess, "scene_extrinsics.npz"),
        "Scene extrinsics were not created.",
        f"python 3_solve_scene_extrinsics.py --dataset {dataset_path}",
    ):
        return 1

    log("tracking")
    run_stage("4_track_dominoes.py", dataset_args)

    if not require_file(
        os.path.join(sess, "domino_poses.csv"),
        "Tracking did not create domino_poses.csv.",
        f"python 4_track_dominoes.py --dataset {dataset_path}",
    ):
        return 1

    log("3D reconstruction")
    run_stage("5_reconstruct_3d.py", dataset_args)

    if not args.skip_plots:
        log("velocity plot")
        run_stage("6_plot_velocity.py", dataset_args)

    log("done")
    print(f"{sess}/reconstruction_3d.mp4")
    print(f"{sess}/track_cam0.mp4")
    print(f"{sess}/track_cam1.mp4")
    print(f"{sess}/velocity_6dof.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
