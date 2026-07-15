"""
Stage 1 - Intrinsic calibration from checkerboard images.

This is the first stage of the processing pipeline. It recovers each
camera's intrinsic matrix K and radial distortion coefficients (k1, k2)
from images of a planar checkerboard, following the calibration method
described in the lab manual (Section 2.2.2): corners are detected in
several images of the board at different orientations, and OpenCV's
calibrateCamera() solves for the camera parameters that minimize the
total reprojection error across all detected corners in all views. The
board in use has 7x4 inner corners with 20 mm squares.

Checkerboard corner detection is the least reliable step in this
procedure, since the raw frames are dim and comparatively low resolution
(720x360). To make detection robust, several contrast-enhanced and
gamma-corrected copies of each image are generated, and OpenCV's
findChessboardCornersSB detector is tried against each copy in turn; a
copy in which the detector fails outright is simply skipped in favor of
the next one, rather than treated as a calibration failure.

A stereo baseline (R, T) between the two cameras is also estimated here,
from checkerboard views the two cameras shared in time, and written to
the output file alongside the intrinsics. This baseline should be treated
as a diagnostic quantity only: the checkerboard photographs were taken in
a separate session from the domino trials, and nothing guarantees that
the camera rig held the exact same geometry in between. The extrinsic
geometry actually used for 3D reconstruction is instead recovered from
the domino chain itself, in 3_solve_scene_extrinsics.py.

Output: <CALIB>/stereo_calibration.npz, containing K0, D0, K1, D1, R, T,
and the RMS reprojection error of each camera and of the stereo pair.
"""
import os

# On several macOS configurations, OpenCV's OpenCL (GPU acceleration) backend is
# unable to compile or bind its kernels and prints a stream of benign "OpenCL
# error" and "can't create cl_mem handle" messages the first time an affected
# function (GaussianBlur, warpAffine, and others used below) is called; OpenCV
# falls back to its CPU implementation automatically and the result is
# unaffected. The OpenCL runtime is probed the moment cv2 is imported, so it
# must be disabled beforehand with this environment variable: calling
# cv2.ocl.setUseOpenCL(False) after import is too late to prevent the probe.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import argparse
import cv2
import glob
import numpy as np

CALIB = "/Users/aiqizhang/Desktop/Summer_2026/domino/DCE_2026/data/calib"

# Cameras are identified by their USB serial number rather than by the cam0/cam1
# folder label, because that label is not guaranteed to refer to the same
# physical camera across different recording sessions. For the trials this
# pipeline processes, serial 22045455 is camera 0 and serial 23186676 is camera 1.
SERIAL0 = "22045455"   # experiment cam0
SERIAL1 = "23186676"   # experiment cam1

# The three calibration sessions to pool corner detections from. Each serial's
# image subfolder within a session is located by matching the serial number
# against the subfolder name; see serial_dir() below.
SESSIONS = ["2026-06-04_11-46-30", "2026-06-04_11-47-52", "2026-06-04_12-10-53"]

CHESSBOARD = (7, 4)      # number of inner corners; the physical board has 8x5 squares
SQUARE = 20.0            # edge length of one checkerboard square, in millimetres


def serial_dir(session, serial):
    """Return the path to the subfolder of `session` whose name contains `serial`.

    Returns None if no matching subfolder is found, which occurs when a
    given camera was not present, or not recording, during that session.
    """
    import os
    base = os.path.join(CALIB, session)
    for d in os.listdir(base):
        if serial in d and os.path.isdir(os.path.join(base, d)):
            return os.path.join(base, d)
    return None

# Checkerboard corner positions in the board's own coordinate frame (the plane
# Z = 0 of Section 2.2.2 in the lab manual), in the row-major order that
# OpenCV's corner detectors return them in. These are the same for every
# detected view, since every view observes the same physical board.
objp = np.zeros((np.prod(CHESSBOARD), 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD[0], 0:CHESSBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE

# A bank of CLAHE (contrast-limited adaptive histogram equalization) filters,
# at two clip limits and three tile sizes, used as alternative preprocessing
# passes when the checkerboard cannot be found in the unmodified image.
_clahe = [cv2.createCLAHE(clipLimit=cl, tileGridSize=(ts, ts))
          for cl in (2.0, 4.0) for ts in (4, 8, 16)]


def _variants(g):
    """Return a list of preprocessed copies of grayscale image `g` to attempt detection on.

    The list begins with the unmodified image, followed by each of the
    CLAHE variants defined in _clahe, followed by four gamma-corrected
    copies (two darkened, two brightened). detect_corners() below tries
    these in order and stops at the first one in which the checkerboard
    is successfully found.
    """
    out = [g] + [c.apply(g) for c in _clahe]
    for gamma in (0.5, 0.6, 1.6, 2.2):
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
        out.append(cv2.LUT(g, lut))
    return out


def detect_corners(path):
    """Detect the checkerboard in one image and return its subpixel corner coordinates.

    Each preprocessed variant of the image produced by _variants() is
    tried in turn with OpenCV's findChessboardCornersSB detector, which
    is the more accurate of the two detectors available but does not
    always succeed on these frames. If none of the variants succeed with
    it, a second pass falls back to the older findChessboardCorners
    detector followed by explicit subpixel corner refinement
    (cornerSubPix). Returns (corners, image_size); corners is None if
    neither detector succeeded on any variant.
    """
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    for img in _variants(g):
        ok, c = cv2.findChessboardCornersSB(
            img, CHESSBOARD,
            cv2.CALIB_CB_EXHAUSTIVE + cv2.CALIB_CB_ACCURACY + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            return c.astype(np.float32), g.shape[::-1]
        ok, c = cv2.findChessboardCorners(
            img, CHESSBOARD,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            c = cv2.cornerSubPix(
                g, c, (11, 11), (-1, -1),
                (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            return c.astype(np.float32), g.shape[::-1]
    return None, g.shape[::-1]


def detect_folder(folder):
    """Detect the checkerboard in every frame_NNN.png image within `folder`.

    Returns a dictionary mapping frame index to detected corners, together
    with the image size. If `folder` is None (the requested camera serial
    had no corresponding subfolder in this session), an empty dictionary
    is returned immediately.

    A missed detection can take on the order of a second, since every
    preprocessed variant is tried against both detectors before the image
    is given up on (see detect_corners()); with several dozen images per
    folder, this step can take a few minutes with no other output in
    between. Progress is therefore printed periodically, not only to
    reassure whoever is running the script that it has not stalled, but
    also to show the running hit rate, which is itself a useful check on
    the quality of the calibration images. Each update is printed on its
    own line rather than overwritten in place, since in-place, single-line
    progress relies on carriage-return handling that is not reliable in
    every terminal, IDE console, or redirected log file.
    """
    import os, re
    corners, size = {}, None
    if folder is None:
        return corners, size
    paths = sorted(glob.glob(folder + "/frame_*.png"))
    label = os.path.basename(folder)
    report_every = max(1, len(paths) // 6)
    for n, p in enumerate(paths, start=1):
        m = re.search(r"frame_(\d+)\.png", os.path.basename(p))
        idx = int(m.group(1))
        c, size = detect_corners(p)
        if c is not None:
            corners[idx] = c
        if n % report_every == 0 or n == len(paths):
            print(f"  [{label}] {n}/{len(paths)} images checked, "
                  f"{len(corners)} board detections so far")
    return corners, size


def calibrate_one(imgpoints, size, name):
    """Run single-camera intrinsic calibration over a pooled set of detected views.

    `imgpoints` is a list of per-view detected corner arrays. The
    corresponding object points are the same checkerboard geometry
    (`objp`) repeated once per view, since every view observes the
    identical physical board; only its pose relative to the camera
    differs from one view to the next, and that pose is solved for
    internally by cv2.calibrateCamera() and discarded here, since only
    the intrinsic parameters are of interest at this stage. Prints the
    resulting intrinsic matrix, distortion coefficients, and RMS
    reprojection error, and returns (K, D, rms).
    """
    objpoints = [objp for _ in imgpoints]
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
    print(f"[{name}] intrinsics from {len(imgpoints)} pooled views  RMS reproj = {rms:.4f} px")
    print(f"[{name}] K=\n{K}\n[{name}] D={D.ravel()}")
    return K, D, rms


def main():
    """Detect the checkerboard across all calibration sessions, then calibrate.

    Intrinsics are calibrated from every detected view pooled across all
    sessions, since a camera's internal parameters do not depend on where
    or when it was pointed. Stereo extrinsics, by contrast, do depend on
    the physical arrangement of the two cameras, which is not guaranteed
    to be unchanged between sessions; extrinsics are therefore computed
    independently for each session, and only the best-conditioned result
    (lowest reprojection error) is kept, strictly as a diagnostic
    reference rather than as a value to be used downstream.
    """
    global CALIB, SERIAL0, SERIAL1, SESSIONS
    parser = argparse.ArgumentParser(description="Calibrate camera intrinsics from checkerboard images.")
    parser.add_argument("--calib-dir", default=CALIB, help="Folder containing calibration sessions.")
    parser.add_argument("--serial0", default=SERIAL0, help="Serial number to save as camera 0.")
    parser.add_argument("--serial1", default=SERIAL1, help="Serial number to save as camera 1.")
    parser.add_argument("--sessions", nargs="*", default=SESSIONS, help="Calibration session folder names.")
    args = parser.parse_args()
    CALIB = args.calib_dir
    SERIAL0 = args.serial0
    SERIAL1 = args.serial1
    SESSIONS = args.sessions

    # Detect the checkerboard in every image of every session, one camera serial
    # at a time. det0[s] and det1[s] hold, for session s, the {frame_index: corners}
    # detections for serial0 and serial1 respectively; "shared" frames (both
    # cameras saw the board at once) are what stereo calibration needs below.
    det0, det1, size = {}, {}, None
    for s in SESSIONS:
        d0, sz = detect_folder(serial_dir(s, SERIAL0)); size = sz or size
        d1, sz = detect_folder(serial_dir(s, SERIAL1)); size = sz or size
        det0[s], det1[s] = d0, d1
        shared = sorted(set(d0) & set(d1))
        print(f"[{s}] serial0={len(d0)} serial1={len(d1)} shared={len(shared)} {shared}")

    # Intrinsic calibration pools every detected view for a given serial across
    # all sessions, since intrinsics do not depend on the sessions being
    # geometrically consistent with one another.
    pool0 = [c for s in SESSIONS for c in det0[s].values()]
    pool1 = [c for s in SESSIONS for c in det1[s].values()]
    print(f"\nPooled intrinsics: serial0 has {len(pool0)} usable views, serial1 has {len(pool1)}")
    K0, D0, rms0 = calibrate_one(pool0, size, "cam0/serial0")
    K1, D1, rms1 = calibrate_one(pool1, size, "cam1/serial1")

    # Stereo extrinsics cannot be pooled the same way: if the rig was disturbed
    # between sessions, the translation T recovered from each session will
    # disagree with the others. Extrinsics are therefore solved independently
    # per session, and only the best-conditioned result (lowest reprojection
    # error) is kept below, for diagnostic purposes only.
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-6)
    best = None  # (rms, R, T, session, n)
    for s in SESSIONS:
        sh = sorted(set(det0[s]) & set(det1[s]))
        if len(sh) < 3:
            print(f"[stereo] {s}: only {len(sh)} shared views, skipping")
            continue
        rms, *_, R, T, E, F = cv2.stereoCalibrate(
            [objp] * len(sh), [det0[s][i] for i in sh], [det1[s][i] for i in sh],
            K0, D0, K1, D1, size, criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
        ang = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
        print(f"[stereo] {s}: {len(sh)} pairs  RMS={rms:.2f}px  relrot={ang:.1f}deg  T={np.round(T.ravel(),1)}")
        if best is None or rms < best[0]:
            best = (rms, R, T, s, len(sh))

    if best is None:
        print("No session had enough shared views to attempt stereo calibration.")
        return
    rms_stereo, R, T, s_best, n_best = best
    print(f"\n[stereo] best session = {s_best} ({n_best} pairs, RMS={rms_stereo:.2f}px)")
    print("Note: this stereo baseline disagrees between sessions and postdates the")
    print("domino trials, so it should not be treated as accurate for the experiment")
    print("geometry. Scene extrinsics for the experiment are solved separately, from")
    print("the domino chain itself, in 3_solve_scene_extrinsics.py.")

    out = CALIB + "/stereo_calibration.npz"
    np.savez(out, K0=K0, D0=D0, K1=K1, D1=D1, R=R, T=T,
             rms_cam0=rms0, rms_cam1=rms1, rms_stereo=rms_stereo,
             serial0=SERIAL0, serial1=SERIAL1, best_session=s_best)
    print(f"\nSaved intrinsics (reliable) and best-session extrinsics (diagnostic only) to {out}")


if __name__ == "__main__":
    main()
