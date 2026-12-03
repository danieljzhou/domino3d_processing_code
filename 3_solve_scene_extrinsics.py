"""
Stage 3 - Scene-based stereo extrinsics from the experiment footage itself.

Recovers the true camera-pair pose (R, T) using the frame-0 domino chain as a
calibration target, since the checkerboard-derived stereo baseline from Stage 1
isn't trustworthy after the rig may have moved. Prefers hand-clicked corners
from 2_click_scene_landmarks.py; falls back to automatic top-cap detection.

Output: <session>/scene_extrinsics.npz
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`

import numpy as np
import cv2
from scipy.optimize import least_squares

# ---------------------------------------------------------------- config
import importlib.util
from helpers import config as dc
from helpers.script_args import apply_dataset_arg

apply_dataset_arg(dc)

DATA = dc.RAW_DIR
OUT_NPZ = dc.session_dir() + "/scene_extrinsics.npz"
CAM0, CAM1 = dc.cams()        # (label, serial) per camera; matched by serial, not USB order
FRAME = 780

from helpers.geometry import S, T, W, H, BOX_EDGES, CORNERS, box_corners, landmark_3d, model_edge_points

# Manually labeled landmarks, per camera: {camera_label: [(u, v, domino_index, corner_name), ...]}.
MANUAL_INIT = {}


def _load_module(path, attr):
    """Import a Python file by path and return one of its module-level attributes."""
    spec = importlib.util.spec_from_file_location("_lm", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return getattr(m, attr)


def _load_landmarks():
    """Populate MANUAL_INIT with this trial's frame-0 corner landmarks, if any are available."""
    global MANUAL_INIT
    sess = dc.session_dir()
    kf = sess + "/keyframes.py"
    import os
    if os.path.exists(kf):
        try:
            f0 = {}
            for fr, dom, camlabel, corner, u, v in _load_module(kf, "KEYFRAMES"):
                if fr == FRAME:
                    f0.setdefault(camlabel, []).append((u, v, dom, corner))
            if any(f0.values()):
                MANUAL_INIT = f0
                n = sum(len(v) for v in f0.values())
                print(f"[landmarks] {n} frame-0 corners from keyframes.py "
                      + ", ".join(f"{c}={len(f0.get(c, []))}" for c, _ in (CAM0, CAM1)))
                return
        except Exception as e:
            print(f"[landmarks] keyframes.py unreadable ({e}); trying scene_landmarks.py")
    path = sess + "/scene_landmarks.py"
    try:
        MANUAL_INIT = _load_module(path, "MANUAL_INIT")
        print("[landmarks] loaded from scene_landmarks.py (legacy)")
    except Exception as e:
        print(f"[landmarks] none loaded ({e}); auto-detection fallback")


def intrinsics():
    """Load this trial's two camera intrinsics, matched to CAM0 and CAM1 by serial number."""
    by_serial = dc.intrinsics_by_serial()
    K0, D0 = by_serial[CAM0[1]]
    K1, D1 = by_serial[CAM1[1]]
    return K0, D0, K1, D1


def load_gray(cam):
    """Load one camera's raw frame 0 as an 8-bit grayscale array, without demosaicing."""
    name, serial = cam
    p = f"{DATA}/{name}_{serial}_frame_{FRAME:06d}.npy"
    return np.load(p).astype(np.uint8)


# ---------------------------------------------------------------- detection
def detect_landmarks(g, mask_left=0.0):
    """Fallback: detect each domino's top-cap and base position in frame 0 from brightness, ignoring colour.

    Returns a list of (x_top, y_top, x_base, y_base) tuples sorted left to
    right, plus the detected rail row and the thresholded binary image.
    """
    Himg, Wimg = g.shape
    rb = cv2.GaussianBlur(g, (31, 1), 0).mean(axis=1)
    rail_y = int(np.argmax(rb))
    band = g.copy()
    band[rail_y - 2:, :] = 0
    if mask_left > 0:
        band[:, :int(mask_left * Wimg)] = 0
    thr = float(np.clip(g.mean() + 1.2 * g.std(), 60, 200))
    bw = cv2.morphologyEx((band > thr).astype(np.uint8) * 255,
                          cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(bw)
    caps = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 4 and stats[i, cv2.CC_STAT_TOP] < rail_y - 8:
            caps.append((float(cent[i, 0]), float(stats[i, cv2.CC_STAT_TOP])))
    caps.sort()
    # merge adjacent components closer than this: usually one cap split by noise/highlight
    merged = []
    for x, y in caps:
        if merged and x - merged[-1][0] < 6:
            mx, my, c = merged[-1]
            merged[-1] = ((mx * c + x) / (c + 1), min(my, y), c + 1)
        else:
            merged.append((x, y, 1))
    lm = [(x, y, x, float(rail_y)) for x, y, _ in merged]  # base: same x as cap, y at rail
    return lm, rail_y, bw


def robust_index(landmarks):
    """Assign each detected landmark a chain index, inferred from the regularity of its horizontal spacing."""
    xs = np.array([l[0] for l in landmarks])
    if len(xs) < 4:
        return list(range(len(landmarks)))
    d = np.diff(xs)
    step = np.median(d)
    idx = [0]
    for k in range(1, len(xs)):
        idx.append(idx[-1] + max(1, round((xs[k] - xs[k - 1]) / step)))
    return idx


# ---------------------------------------------------------------- pose fit
def init_pose_from_points(obj, img, K, D):
    """Solve an initial camera pose from 3D-2D correspondences with OpenCV's iterative PnP solver."""
    obj = np.asarray(obj, np.float32); img = np.asarray(img, np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    return rvec, tvec, obj, img


def landmarks_auto(landmarks, idx):
    """Build 3D-2D correspondences from automatically detected top-cap/base landmarks."""
    obj, img = [], []
    for (xt, yt, xb, yb), i in zip(landmarks, idx):
        obj.append([i * S, 0, H]); img.append([xt, yt])    # top-center
        obj.append([i * S, 0, 0]); img.append([xb, yb])    # base-center
    return obj, img


def landmarks_manual(entries):
    """Build 3D-2D correspondences from manually clicked, named corners; also returns N (highest domino index + 1)."""
    obj, img = [], []
    for u, v, i, kind in entries:
        obj.append(landmark_3d(i, kind)); img.append([u, v])
    N = max(e[2] for e in entries) + 1
    return obj, img, N


def fit_rest_poses(manual, cams_pose, N):
    """Fit each domino's true resting 6-DOF pose from its labelled corners, falling back to the nominal pose where too few are available."""
    obs = {i: [] for i in range(N)}
    for ci, key in ((0, CAM0[0]), (1, CAM1[0])):
        for u, v, i, kind in manual.get(key, []):
            obs[i].append((np.array(CORNERS[kind], float), ci, np.array([u, v], float)))
    out = np.zeros((N, 6), float)
    fitted = 0
    for i in range(N):
        nominal = np.array([0, 0, 0, i * S, 0, 0], float)
        ob = obs[i]
        locs = np.array([o[0] for o in ob]) if ob else np.zeros((0, 3))
        # need >=4 corners spanning >=2 dims to constrain 6-DOF
        if len(ob) < 4 or np.linalg.matrix_rank(locs - locs.mean(0), tol=1e-3) < 2:
            out[i] = nominal; continue

        def resid(p):
            Rd, _ = cv2.Rodrigues(p[:3].reshape(3, 1)); trans = p[3:]
            r = []
            for loc, ci, uv in ob:
                Rc, tc, K, D = cams_pose[ci]
                proj, _ = cv2.projectPoints((Rd @ loc + trans).reshape(1, 3),
                                            cv2.Rodrigues(Rc)[0], tc, K, D)
                r.append(proj.ravel() - uv)
            return np.concatenate(r)
        sol = least_squares(resid, nominal, method="lm", max_nfev=200)
        out[i] = sol.x; fitted += 1
    print(f"[rest-pose] fitted {fitted}/{N} per-domino rest poses from corners "
          f"(rest used for the others)")
    return out


def refine_pose(rvec, tvec, N, K, D, edge_dt):
    """Refine a camera pose by minimizing chamfer distance between the projected box wireframe and detected image edges."""
    pts3d = model_edge_points(N)
    Hh, Ww = edge_dt.shape

    def resid(p):
        rv = p[:3].reshape(3, 1); tv = p[3:].reshape(3, 1)
        proj, _ = cv2.projectPoints(pts3d, rv, tv, K, D)
        proj = proj.reshape(-1, 2)
        u = np.clip(proj[:, 0], 0, Ww - 1).astype(np.int32)
        v = np.clip(proj[:, 1], 0, Hh - 1).astype(np.int32)
        d = edge_dt[v, u]
        return np.sqrt(np.minimum(d, 15.0))   # capped chamfer residual
    p0 = np.concatenate([rvec.ravel(), tvec.ravel()])
    sol = least_squares(resid, p0, method="lm", max_nfev=200)
    return sol.x[:3].reshape(3, 1), sol.x[3:].reshape(3, 1), sol


def edge_distance_transform(g):
    """Return a Canny edge map of `g` and its Euclidean distance transform."""
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 3), e


# ---------------------------------------------------------------- main
def process_camera(cam, K, D, mask_left):
    """Solve and refine one camera's pose against the frame-0 domino chain, writing a scene_fit_<camera>.png diagnostic overlay."""
    g = load_gray(cam)
    if cam[0] in MANUAL_INIT and MANUAL_INIT[cam[0]]:
        obj, img, N = landmarks_manual(MANUAL_INIT[cam[0]])
        src = "manual"
    else:
        lm, rail_y, bw = detect_landmarks(g, mask_left)
        idx = robust_index(lm)
        N = (idx[-1] + 1) if idx else 0
        obj, img = landmarks_auto(lm, idx)
        src = "auto"
    rvec0, tvec0, obj, img = init_pose_from_points(obj, img, K, D)
    dt, edges = edge_distance_transform(g)
    rvec, tvec, sol = refine_pose(rvec0, tvec0, N, K, D, dt)
    print(f"[{cam[0]}] init={src}, N={N}, refine cost {sol.cost:.1f} (lower=better)")
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    proj, _ = cv2.projectPoints(model_edge_points(N, 4), rvec, tvec, K, D)
    for u, v in proj.reshape(-1, 2):
        cv2.circle(vis, (int(u), int(v)), 1, (0, 255, 0), -1)
    cv2.imwrite(f"{dc.session_dir()}/scene_fit_{cam[0]}.png",
                cv2.resize(vis, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
    return rvec, tvec, N, img, obj


def validate(K0, D0, K1, D1, R, Tr, img0, obj0, img1, obj1):
    """Triangulate the landmarks visible to both cameras and print recovered height, spacing, and base-line straightness against known values."""
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K1 @ np.hstack([R, Tr.reshape(3, 1)])
    # match landmarks between cameras by nominal 3D position, not pixel proximity
    key = lambda o: tuple(np.round(o, 2))
    m1 = {key(o): i for i, o in enumerate(obj1)}
    pts0, pts1, objs = [], [], []
    for i, o in enumerate(obj0):
        if key(o) in m1:
            pts0.append(img0[i]); pts1.append(img1[m1[key(o)]]); objs.append(o)
    if len(objs) < 4:
        print("[validate] too few shared landmarks"); return
    u0 = cv2.undistortPoints(np.array(pts0, np.float32).reshape(-1, 1, 2), K0, D0, P=K0)
    u1 = cv2.undistortPoints(np.array(pts1, np.float32).reshape(-1, 1, 2), K1, D1, P=K1)
    X = cv2.triangulatePoints(P0, P1, u0.reshape(-1, 2).T, u1.reshape(-1, 2).T)
    X = (X[:3] / X[3]).T
    objs = np.array(objs)
    # recover domino index and top/base label from nominal 3D coordinates
    P = {}
    for o, x in zip(objs, X):
        i = int(round(o[0] / S)); kind = "top" if o[2] > H / 2 else "base"
        P[(i, kind)] = x
    N = max(i for i, _ in P) + 1
    heights = [np.linalg.norm(P[(i, "top")] - P[(i, "base")])
               for i in range(N) if (i, "top") in P and (i, "base") in P]
    bases = [P[(i, "base")] for i in range(N) if (i, "base") in P]
    spac = [np.linalg.norm(bases[j + 1] - bases[j]) for j in range(len(bases) - 1)]
    b = np.array(bases); b0 = b.mean(0); _, _, Vt = np.linalg.svd(b - b0)
    straight = np.linalg.norm((b - b0) - np.outer((b - b0) @ Vt[0], Vt[0]), axis=1)
    print(f"[validate] height (nom {H:.0f}): mean={np.mean(heights):.1f} std={np.std(heights):.1f}mm")
    print(f"[validate] spacing (nom {S:.0f}): mean={np.mean(spac):.1f} std={np.std(spac):.1f}mm")
    print(f"[validate] base-line straightness rms={straight.mean():.2f} max={straight.max():.2f}mm")
    return X


def main():
    """Solve, validate, and save the scene extrinsics for the current trial."""
    _load_landmarks()
    print(f"[dataset] {dc.ACTIVE}  cam0={CAM0[1]} cam1={CAM1[1]}")
    K0, D0, K1, D1 = intrinsics()
    rv0, tv0, N0, img0, obj0 = process_camera(CAM0, K0, D0, mask_left=0.22)
    rv1, tv1, N1, img1, obj1 = process_camera(CAM1, K1, D1, mask_left=0.0)

    R0, _ = cv2.Rodrigues(rv0); R1, _ = cv2.Rodrigues(rv1)
    R = R1 @ R0.T
    Tr = tv1 - R @ tv0
    ang = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
    print(f"\n[scene-extrinsics] relative rotation = {ang:.2f} deg, |T| = {np.linalg.norm(Tr):.1f} mm")
    print(f"[scene-extrinsics] T = {Tr.ravel()}")
    validate(K0, D0, K1, D1, R, Tr, img0, obj0, img1, obj1)

    # per-domino rest poses, used by the tracker as its starting point at frame 0
    cams_pose = [(R0, tv0, K0, D0), (R1, tv1, K1, D1)]
    init_poses = fit_rest_poses(MANUAL_INIT, cams_pose, max(N0, N1))

    np.savez(OUT_NPZ, K0=K0, D0=D0, K1=K1, D1=D1, R=R, T=Tr,
             rvec0=rv0, tvec0=tv0, rvec1=rv1, tvec1=tv1, init_poses=init_poses)
    print(f"saved -> {OUT_NPZ}")


if __name__ == "__main__":
    main()
