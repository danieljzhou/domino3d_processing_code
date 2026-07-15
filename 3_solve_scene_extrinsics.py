"""
Stage 3 - Scene-based stereo extrinsics from the experiment footage itself.

Camera calibration is split into two independent problems. The intrinsic
parameters (Stage 1) do not depend on where the cameras are pointed and
can be measured once, at any time relative to a trial. The extrinsic
parameters, the relative rotation and translation between the two
cameras, do depend on the exact physical arrangement of the rig, and
that arrangement is not guaranteed to be identical between the
checkerboard photography session and a domino trial. The stereo
baseline recovered in 1_calibrate_intrinsics.py is therefore not
trustworthy for reconstructing the experiment geometry.

This script recovers the extrinsics that matter for reconstruction, using
the frame-0 domino chain in the trial footage itself as the calibration
target, in place of a checkerboard. This works because the standing
chain is photographed in the exact geometry of the recorded fall, and
its metric structure is known in advance: domino dimensions and spacing
are both recorded in dataset.yaml.

Method:
    1. Obtain per-domino landmarks in frame 0 of each camera, either from
       the corners clicked with 2_click_scene_landmarks.py (preferred),
       or, failing that, from automatic detection of each domino's
       bright top cap.
    2. Solve an initial camera pose from these landmarks with
       cv2.solvePnP(), using their known 3D positions in the chain frame.
    3. Refine that pose by aligning the projected wireframe of every
       domino's box (helpers.geometry.model_edge_points()) against the
       detected image edges, minimizing a chamfer distance. This
       corrects the pose along directions the initial point-based solve
       leaves poorly constrained, in particular the depth of the chain
       relative to the camera.
    4. Compose the two refined camera poses into the relative pose
       (R, T) = pose(camera 1) . pose(camera 0)^-1, which is what every
       downstream stage needs.
    5. Validate the result by triangulating the landmarks visible to
       both cameras back into 3D and comparing the recovered domino
       height and spacing against their known values, and checking that
       the recovered domino bases lie along a straight line.

Intrinsics are loaded from 1_calibrate_intrinsics.py's output, which
remains reliable regardless of any rig movement, since intrinsics do
not depend on camera pose.

The most fragile part of this procedure is landmark correspondence: if
automatic detection misidentifies which detected point belongs to which
domino, for example because a hand or push-stick is visible in frame,
the resulting pose will be wrong even though the chamfer refinement
converges cleanly. Labeling frame 0 by hand with
2_click_scene_landmarks.py removes this failure mode entirely and is
used automatically whenever keyframes.py is present; automatic
detection remains only as a fallback for datasets without it.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`; see 1_calibrate_intrinsics.py for why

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
CAM0, CAM1 = dc.cams()        # (label, serial) per camera; identified by serial so a USB replug between sessions cannot swap them
FRAME = 0

from helpers.geometry import S, T, W, H, BOX_EDGES, CORNERS, box_corners, landmark_3d, model_edge_points

# Manually labeled landmarks, per camera: {camera_label: [(u, v, domino_index, corner_name), ...]}.
# Populated for the current dataset by _load_landmarks() below, which prefers frame-0 rows from
# <session>/keyframes.py (written by 2_click_scene_landmarks.py) and falls back to the legacy
# <session>/scene_landmarks.py format for older datasets that predate the corner-clicking tool.
MANUAL_INIT = {}


def _load_module(path, attr):
    """Import a Python file by path and return one of its module-level attributes.

    Used to load keyframes.py and the legacy scene_landmarks.py as plain
    Python data files, since both simply assign a module-level list or
    dictionary literal rather than following a serialization format that
    would need its own parser.
    """
    spec = importlib.util.spec_from_file_location("_lm", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return getattr(m, attr)


def _load_landmarks():
    """Populate MANUAL_INIT with this trial's frame-0 corner landmarks, if any are available.

    2_click_scene_landmarks.py records every labeled frame in
    keyframes.py as (frame, domino, camera_label, corner, u, v) rows;
    the rows with frame == 0 are exactly the landmarks needed here. If
    keyframes.py does not exist, or contains no frame-0 rows, this falls
    back to the legacy scene_landmarks.py format used by older datasets,
    and finally leaves MANUAL_INIT empty, in which case process_camera()
    below falls back to automatic detection.
    """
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
    """Load one camera's raw frame 0 as an 8-bit grayscale array, without demosaicing.

    Grayscale is what both the edge detector and the fallback top-cap
    detector below operate on; colour is not needed for either.
    """
    name, serial = cam
    p = f"{DATA}/{name}_{serial}_frame_{FRAME:06d}.npy"
    return np.load(p).astype(np.uint8)


# ---------------------------------------------------------------- detection
def detect_landmarks(g, mask_left=0.0):
    """Automatically detect each domino's top-cap and base position in frame 0.

    This fallback detector deliberately ignores domino colour, since
    dominoes in this experiment can alternate between colours and a
    colour-based detector would need reconfiguring for every colour
    scheme. It instead looks for small, bright connected components
    above the horizontal rail line (identified as the image row with
    the highest average brightness) and takes each component's centroid
    as that domino's top-cap position; the corresponding base position
    is placed directly below the cap, at the rail. This path is used
    only when no manual corner labels are available (see
    _load_landmarks() and process_camera()) and is considerably less
    reliable than clicked corners; whenever it is used, the scene-fit
    overlay image written by process_camera() should be inspected
    carefully before trusting the result.

    Returns a list of (x_top, y_top, x_base, y_base) tuples, sorted left
    to right, together with the detected rail row and the thresholded
    binary image used to find them.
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
    # Two adjacent components closer together than this are almost always one domino's cap
    # split into two connected components by noise or a specular highlight; merge them into a
    # single detection so the domino is not double-counted.
    merged = []
    for x, y in caps:
        if merged and x - merged[-1][0] < 6:
            mx, my, c = merged[-1]
            merged[-1] = ((mx * c + x) / (c + 1), min(my, y), c + 1)
        else:
            merged.append((x, y, 1))
    lm = [(x, y, x, float(rail_y)) for x, y, _ in merged]  # base position: same x as the cap, y at the rail
    return lm, rail_y, bw


def robust_index(landmarks):
    """Assign each detected landmark a chain index, from the regularity of its horizontal spacing.

    Detected landmarks are assumed to already be sorted left to right
    and roughly evenly spaced, at the trial's known spacing in image
    pixels (not millimetres). A landmark whose gap from its predecessor
    is close to an integer multiple of the median gap is assigned the
    corresponding multiple of chain index, so the correct index is
    still recovered when detect_landmarks() misses a domino and its
    neighbours therefore appear farther apart in the image than usual.
    """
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
    """Solve an initial camera pose from 3D-2D correspondences with OpenCV's iterative PnP solver.

    `obj` are known 3D points in the chain frame and `img` their
    corresponding detected image positions. Returns the solved (rvec,
    tvec) together with `obj` and `img` as float32 arrays, so that
    refine_pose() and the caller do not need to reconstruct them.
    """
    obj = np.asarray(obj, np.float32); img = np.asarray(img, np.float32)
    ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_ITERATIVE)
    return rvec, tvec, obj, img


def landmarks_auto(landmarks, idx):
    """Build 3D-2D correspondences from automatically detected top-cap/base landmarks.

    Each detected domino's top-cap and base image positions are paired
    with their nominal 3D positions on the front face, at the top and
    at the base, under the assumption that the chain is standing
    upright and undisturbed, which holds at frame 0.
    """
    obj, img = [], []
    for (xt, yt, xb, yb), i in zip(landmarks, idx):
        obj.append([i * S, 0, H]); img.append([xt, yt])    # top-center
        obj.append([i * S, 0, 0]); img.append([xb, yb])    # base-center
    return obj, img


def landmarks_manual(entries):
    """Build 3D-2D correspondences from manually clicked, named corners.

    `entries` is a list of (u, v, domino_index, corner_name) tuples, as
    loaded by _load_landmarks(); `corner_name` is a key into
    helpers.geometry.CORNERS. Also returns N, one more than the highest
    domino index labeled, which the caller needs but cannot otherwise
    recover once entries have been flattened into the obj/img lists.
    """
    obj, img = [], []
    for u, v, i, kind in entries:
        obj.append(landmark_3d(i, kind)); img.append([u, v])
    N = max(e[2] for e in entries) + 1
    return obj, img, N


def fit_rest_poses(manual, cams_pose, N):
    """Fit each domino's true resting 6-DOF pose from its labelled corners, where enough are available.

    The nominal rest pose places domino i upright at (i * SPACING_MM, 0,
    0) with no rotation, but a real chain is never perfectly straight or
    perfectly spaced. Fitting each domino's actual rest pose from its
    own labelled corners captures that small, real deviation and gives
    4_track_dominoes.py a more accurate starting point than the nominal
    geometry alone. A domino needs at least four labelled corners
    spanning at least two dimensions to fully constrain a 6-DOF pose; a
    domino with too few corners labelled, or whose labelled corners are
    nearly collinear (for example, only its "top" and "base" centres),
    keeps the nominal rest pose instead.
    """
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
        # require at least 4 labelled corners spanning at least 2 dimensions to constrain 6-DOF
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
    """Refine a camera pose by minimizing the chamfer distance between the projected box wireframe and the detected image edges.

    `edge_dt` is a distance-transform image (see
    edge_distance_transform()) giving, at every pixel, the distance to
    the nearest detected edge pixel. Points sampled along every
    domino's box edges (model_edge_points()) are projected into the
    image at the current pose estimate, and each point's residual is
    the square root of the distance-transform value at its projected
    location, capped at sqrt(15): a point that lands exactly on a
    detected edge contributes zero residual, and a point that lands far
    from any edge contributes no more than the capped value, which
    keeps a single badly mismatched point (for example, one that has
    landed on a neighbouring domino's edge instead of its own) from
    dominating the fit. This chamfer-based refinement is what makes the
    pose estimate depth-accurate: the initial point-based solve in
    init_pose_from_points() does not tightly constrain depth, especially
    for a near-parallel camera pair.
    """
    pts3d = model_edge_points(N)
    Hh, Ww = edge_dt.shape

    def resid(p):
        rv = p[:3].reshape(3, 1); tv = p[3:].reshape(3, 1)
        proj, _ = cv2.projectPoints(pts3d, rv, tv, K, D)
        proj = proj.reshape(-1, 2)
        u = np.clip(proj[:, 0], 0, Ww - 1).astype(np.int32)
        v = np.clip(proj[:, 1], 0, Hh - 1).astype(np.int32)
        d = edge_dt[v, u]
        return np.sqrt(np.minimum(d, 15.0))   # robust (capped) chamfer residual
    p0 = np.concatenate([rvec.ravel(), tvec.ravel()])
    sol = least_squares(resid, p0, method="lm", max_nfev=200)
    return sol.x[:3].reshape(3, 1), sol.x[3:].reshape(3, 1), sol


def edge_distance_transform(g):
    """Return a Canny edge map of `g` and its Euclidean distance transform.

    The distance transform gives, at every pixel, the distance to the
    nearest edge pixel; this is what refine_pose() samples to score how
    well a projected wireframe aligns with the image.
    """
    e = cv2.Canny(cv2.GaussianBlur(g, (3, 3), 0), 40, 120)
    return cv2.distanceTransform(255 - e, cv2.DIST_L2, 3), e


# ---------------------------------------------------------------- main
def process_camera(cam, K, D, mask_left):
    """Solve and refine one camera's pose against the frame-0 domino chain, writing a diagnostic overlay.

    Landmarks are taken from MANUAL_INIT (clicked corners) when
    available for this camera, and from automatic detection otherwise.
    `mask_left` masks out the given fraction of the image's left edge
    from automatic detection only; it is used for the camera whose
    field of view includes clutter (a hand or push-stick) near the
    first domino, which would otherwise be mistaken for a domino
    landmark, and has no effect when manual landmarks are used. Writes
    scene_fit_<camera>.png, the box wireframe projected at the refined
    pose overlaid on the raw frame, which should be inspected to
    confirm the fit is visually correct before the result is trusted.
    """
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
    """Triangulate the landmarks visible to both cameras and check the recovered geometry.

    Landmarks are matched between the two cameras by their identical
    nominal 3D coordinates: both cameras observe the same physical
    corner, so their assigned nominal 3D position must agree even
    though the two camera poses being validated are themselves only
    estimates. The triangulated points are grouped by domino index into
    top and base points, from which the recovered domino height, the
    recovered spacing between consecutive bases, and the straightness
    of the line of bases (via the leading singular vector of their
    scatter) are computed and printed. These three numbers, compared
    against the domino height and spacing recorded in dataset.yaml, are
    the primary check that the solved extrinsics are correct: a large
    discrepancy indicates a landmark correspondence error, an incorrect
    dataset.yaml geometry, or an extrinsics solve that converged to the
    wrong local optimum.
    """
    P0 = K0 @ np.hstack([np.eye(3), np.zeros((3, 1))])
    P1 = K1 @ np.hstack([R, Tr.reshape(3, 1)])
    # Two cameras' landmarks are matched by their (identical) nominal 3D position, not by
    # pixel proximity, since the same physical corner is assigned the same nominal position
    # in both landmarks_auto() and landmarks_manual() regardless of which camera saw it.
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
    # Recover which domino, and which named point (front-face top or base), each triangulated
    # point corresponds to, from its nominal 3D coordinates.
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
    """Solve, validate, and save the scene extrinsics for the current trial.

    Runs process_camera() independently for each camera, composes the
    two resulting poses into the relative stereo pose (R, T), validates
    that pose against the known chain geometry, and additionally fits
    each domino's actual rest pose from its labelled corners
    (fit_rest_poses()) for use as the tracker's starting point in
    4_track_dominoes.py. Every result is written to scene_extrinsics.npz.
    """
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

    # per-domino rest poses, used by the tracker as its starting point at frame 0 (see fit_rest_poses())
    cams_pose = [(R0, tv0, K0, D0), (R1, tv1, K1, D1)]
    init_poses = fit_rest_poses(MANUAL_INIT, cams_pose, max(N0, N1))

    np.savez(OUT_NPZ, K0=K0, D0=D0, K1=K1, D1=D1, R=R, T=Tr,
             rvec0=rv0, tvec0=tv0, rvec1=rv1, tvec1=tv1, init_poses=init_poses)
    print(f"saved -> {OUT_NPZ}")


if __name__ == "__main__":
    main()
