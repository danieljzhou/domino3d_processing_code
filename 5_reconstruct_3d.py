"""
Stage 5 - Render the tracked poses as a 3D reconstruction.

Turns domino_poses.csv (the per-frame, per-domino 6-DOF poses produced by
4_track_dominoes.py) into two outputs:

    reconstruction_3d.csv  per frame and domino, the centre-of-mass
                            position (x, y, z) and the tilt, yaw, pitch,
                            and roll angles of its orientation.
    reconstruction_3d.mp4  the chain rendered as solid 3D boxes, viewed
                            from a novel viewpoint that neither camera
                            had. This is deliberate: a view no camera
                            recorded is direct visual evidence that the
                            reconstruction is genuinely three-dimensional,
                            rather than, for example, one camera's own
                            footage with an overlay drawn on top.

No triangulation happens here. By this stage, 4_track_dominoes.py has
already fused both camera views into a single, full 6-DOF pose per domino
per frame, expressed in the chain's world frame (x along the chain, y
across the track depth, z upward); this script only needs to realise
those poses geometrically, as solid boxes painted back-to-front, from a
chosen viewing angle.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`; see 1_calibrate_intrinsics.py for why

import csv
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from helpers import config as cfg
from helpers.script_args import apply_dataset_arg

apply_dataset_arg(cfg)
from helpers.geometry import S, T, W, H, LOCAL, FACES, COM_LOCAL

SESSION = cfg.session_dir()
POSES = SESSION + "/domino_poses.csv"
N = cfg.N_DOMINOES

PALETTE = [(80, 200, 120), (60, 180, 250), (200, 120, 220)]  # cycles per domino


def load_poses():
    """Load domino_poses.csv into {frame: {domino: pose}}, plus the sorted list of frames present.

    Each pose is a length-6 array: a rotation vector (3 components)
    followed by a translation (3 components), both in the chain frame.
    """
    rows = [r for r in csv.reader(open(POSES)) if r and r[0] != "frame"]
    data = {}
    for r in rows:
        f, d = int(r[0]), int(r[1])
        data.setdefault(f, {})[d] = np.array([float(x) for x in r[2:8]])
    return data, sorted(data)


def pose_corners(p):
    """Return a domino's eight box corners and rotation matrix in the chain frame, at pose `p`.

    Applies the pose's rotation and translation to the domino's fixed
    local-frame corners (LOCAL, from helpers.geometry).
    """
    R = cv2.Rodrigues(p[:3].reshape(3, 1))[0]
    return (LOCAL @ R.T) + p[3:], R


def view_R(az_deg, el_deg):
    """Return the rotation matrix for a rendering viewpoint at the given azimuth and elevation.

    Composes a rotation about the vertical (z) axis by `az_deg` with a
    rotation about the horizontal (x) axis by `el_deg`. Used by proj()
    in main() to choose the rendering viewpoint independently of either
    recording camera's actual pose.
    """
    az, el = np.radians(az_deg), np.radians(el_deg)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    return Rx @ Rz


def main(az=35, el=22, size=(1000, 640), fps=30):
    """Render the tracked poses to a novel-viewpoint 3D video, and write the per-frame reconstruction table.

    `az` and `el` set the azimuth and elevation of the rendering
    viewpoint, in degrees; the defaults were chosen to give a clear
    view of the falling chain without foreshortening it too severely.
    Every domino's faces are collected each frame and painted
    back-to-front by projected depth (the painter's algorithm), which
    is sufficient here since domino boxes are convex and only mutual
    occlusion between dominoes, not self-occlusion, needs resolving.
    """
    data, frames = load_poses()
    dominoes = sorted({d for f in data.values() for d in f})
    center = np.array([(N - 1) * S / 2, W / 2, H / 2], float)
    Rv = view_R(az, el)
    # Choose a scale and screen offset that fit the whole chain within the canvas,
    # regardless of the number of dominoes or the spacing between them.
    span = max((N - 1) * S, H) * 1.2
    scale = min(size) / span * 0.9
    off = np.array([size[0] / 2, size[1] * 0.62])

    def proj(P3):
        pv = (P3 - center) @ Rv.T
        scr = pv[:, :2] * np.array([scale, -scale]) + off
        return scr, pv[:, 2]      # screen xy, depth (used for the back-to-front painter's-algorithm sort)

    vw = cv2.VideoWriter(SESSION + "/reconstruction_3d.mp4",
                         cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    out_rows = []
    for f in frames:
        canvas = np.full((size[1], size[0], 3), 30, np.uint8)
        # a ground-plane grid at z = 0, drawn purely for visual spatial reference
        for gx in np.linspace(-20, (N - 1) * S + 20, 12):
            g = np.array([[gx, -10, 0], [gx, W + 20, 0]]); s, _ = proj(g)
            cv2.line(canvas, tuple(s[0].astype(int)), tuple(s[1].astype(int)), (60, 60, 60), 1)
        # Collect every domino's faces for this frame; they are all painted together,
        # back-to-front by projected depth, once every domino has been collected.
        facelist = []
        for d in dominoes:
            if d not in data[f]:
                continue
            C, R = pose_corners(data[f][d]); scr, dep = proj(C)
            for q in FACES:
                facelist.append((dep[list(q)].mean(), scr[list(q)], PALETTE[d % 3]))
            com = R @ COM_LOCAL + data[f][d][3:]
            tilt = np.degrees(np.arccos(np.clip((R @ [0, 0, 1])[2], -1, 1)))
            yaw, pitch, roll = Rotation.from_matrix(R).as_euler("zyx", degrees=True)
            out_rows.append([f, d, *com, tilt, yaw, pitch, roll])
        for _, poly, col in sorted(facelist, key=lambda x: x[0]):
            cv2.fillConvexPoly(canvas, poly.astype(np.int32), col)
            cv2.polylines(canvas, [poly.astype(np.int32)], True, (20, 20, 20), 1)
        cv2.putText(canvas, f"frame {f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (235, 235, 235), 2)
        vw.write(canvas)
    vw.release()
    print(f"wrote {SESSION}/reconstruction_3d.mp4 ({len(frames)} frames, view az={az} el={el})")

    with open(SESSION + "/reconstruction_3d.csv", "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["frame", "domino", "com_x", "com_y", "com_z", "tilt_deg", "yaw_deg", "pitch_deg", "roll_deg"])
        w.writerows(out_rows)
    print(f"wrote {SESSION}/reconstruction_3d.csv ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
