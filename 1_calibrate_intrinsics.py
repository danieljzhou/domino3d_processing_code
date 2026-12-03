"""
Stage 1 - Intrinsic calibration from checkerboard images.

Detects checkerboard corners in calibration photos and solves each camera's
intrinsic matrix (K) and distortion coefficients (D) with OpenCV. Also estimates
a stereo baseline (R, T) as a diagnostic only -- the real scene extrinsics used
for reconstruction come from 3_solve_scene_extrinsics.py instead.

Output: <CALIB>/stereo_calibration.npz (K0, D0, K1, D1, R, T, reprojection errors)
"""
import os

# Must be set before `import cv2` to silence harmless macOS OpenCL warnings.
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")

import argparse
import cv2
import glob
import numpy as np

CALIB = "C:/Users/opdan/PycharmProjects/PHY424/domino/data/calib"

# Cameras are identified by USB serial number, not the cam0/cam1 folder label,
# since that label isn't guaranteed to match the same physical camera across sessions.
SERIAL0 = "22045455"   # experiment cam0
SERIAL1 = "23186676"   # experiment cam1

# Calibration sessions to pool corner detections from.
SESSIONS = ["2026-11-20_11-58-41", "2026-11-20_12-09-24", "2026-11-20_12-10-56",
            "2026-11-20_12-13-33", "2026-11-20_12-14-48"]

CHESSBOARD = (7, 4)      # number of inner corners; the physical board has 8x5 squares
SQUARE = 20.0            # edge length of one checkerboard square, in millimetres


def serial_dir(session, serial):
    """Return the subfolder of `session` matching `serial`, or None if not found."""
    import os
    base = os.path.join(CALIB, session)
    for d in os.listdir(base):
        if serial in d and os.path.isdir(os.path.join(base, d)):
            return os.path.join(base, d)
    return None

# Checkerboard corner positions in the board's own coordinate frame (Z = 0),
# in the order OpenCV's corner detectors return them in.
objp = np.zeros((np.prod(CHESSBOARD), 3), np.float32)
objp[:, :2] = np.mgrid[0:CHESSBOARD[0], 0:CHESSBOARD[1]].T.reshape(-1, 2)
objp *= SQUARE

# Bank of CLAHE filters (two clip limits x three tile sizes), used as alternative
# preprocessing passes when the checkerboard isn't found in the unmodified image.
_clahe = [cv2.createCLAHE(clipLimit=cl, tileGridSize=(ts, ts))
          for cl in (2.0, 4.0) for ts in (4, 8, 16)]


def _variants(g):
    """Return preprocessed copies of grayscale image `g` (raw, CLAHE, gamma-corrected) to try detection on."""
    out = [g] + [c.apply(g) for c in _clahe]
    for gamma in (0.5, 0.6, 1.6, 2.2):
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
        out.append(cv2.LUT(g, lut))
    return out


def detect_corners(path):
    """Detect the checkerboard in one image; return (corners, image_size), corners=None on failure."""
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
    """Detect the checkerboard in every frame_NNN.png in `folder`; return {frame_index: corners} and image size."""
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
    """Run single-camera intrinsic calibration over pooled detected views; print and return (K, D, rms)."""
    objpoints = [objp for _ in imgpoints]
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, size, None, None)
    print(f"[{name}] intrinsics from {len(imgpoints)} pooled views  RMS reproj = {rms:.4f} px")
    print(f"[{name}] K=\n{K}\n[{name}] D={D.ravel()}")
    return K, D, rms


def main():
    """Detect the checkerboard across all calibration sessions, then calibrate intrinsics and (diagnostic) stereo extrinsics."""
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

    # det0[s]/det1[s]: {frame_index: corners} per session for each serial; "shared"
    # frames (both cameras saw the board) are what stereo calibration needs below.
    det0, det1, size = {}, {}, None
    for s in SESSIONS:
        d0, sz = detect_folder(serial_dir(s, SERIAL0)); size = sz or size
        d1, sz = detect_folder(serial_dir(s, SERIAL1)); size = sz or size
        det0[s], det1[s] = d0, d1
        shared = sorted(set(d0) & set(d1))
        print(f"[{s}] serial0={len(d0)} serial1={len(d1)} shared={len(shared)} {shared}")

    # Intrinsics pool every detected view for a serial across all sessions.
    pool0 = [c for s in SESSIONS for c in det0[s].values()]
    pool1 = [c for s in SESSIONS for c in det1[s].values()]
    print(f"\nPooled intrinsics: serial0 has {len(pool0)} usable views, serial1 has {len(pool1)}")
    K0, D0, rms0 = calibrate_one(pool0, size, "cam0/serial0")
    K1, D1, rms1 = calibrate_one(pool1, size, "cam1/serial1")

    # Stereo extrinsics are solved per session (rig may shift between sessions);
    # only the best-conditioned (lowest RMS) result is kept, diagnostic only.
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
