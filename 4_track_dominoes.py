"""
Stage 4 - KLT corner tracking: automatic per-frame 6-DOF pose from frame-0 corners.

Given the corners clicked once at frame 0 (2_click_scene_landmarks.py) and
the scene extrinsics solved in 3_solve_scene_extrinsics.py, this stage
recovers a full 6-DOF pose for every domino at every frame, fully
automatically:

    1. Manual, once: click each domino's six box corners at frame 0 in
       both cameras (2_click_scene_landmarks.py; only its frame-0 rows
       are used here).
    2. Automatic: track every clicked corner forward through every
       subsequent frame with Lucas-Kanade (KLT) optical flow,
       independently in each camera. At the recording frame rate (about
       480 fps) a corner's inter-frame motion is only a few pixels,
       which is exactly the regime KLT is reliable in. A
       forward-backward consistency check, tracking a corner forward
       and then back and comparing the result to its starting position,
       drops any corner KLT has lost, for example to occlusion by a
       neighboring domino.
    3. Automatic: at each frame, for each domino, triangulate whichever
       of its corners are visible in both cameras, and fit the known
       rigid box to the triangulated points with a Kabsch/SVD
       alignment. This is a direct, non-iterative solve. An iterative
       multi-view PnP approach was tried first and abandoned: because
       the two cameras are nearly parallel, the reprojection-error
       gradient with respect to toppling angle is very shallow near the
       standing pose, and iterative PnP would settle into that
       shallow, near-upright optimum rather than following the domino
       through the fall. A domino with too few visible corners in a
       given frame simply holds its previous pose for that frame.

No edge-based optimization, no iterative pose refinement beyond the
bounded 2D reprojection step in refine_pose(), and no interpolation
between frames are used: small KLT and triangulation noise produces
correspondingly small pose error, which is judged an acceptable
trade-off for a direct, predictable method. Depth, the y axis along the
camera-pair baseline, is the noisiest recovered coordinate, since this
rig's two cameras view the scene from a shallow baseline angle (roughly
1.6 degrees), which weakens depth triangulation compared to a
wider-baseline stereo setup.

Inputs : <session>/keyframes.py (frame-0 corner rows), scene_extrinsics.npz.
Outputs: <session>/domino_poses.csv, plus the overlay videos
         track_cam0.mp4 and track_cam1.mp4.
Run    : python 4_track_dominoes.py --dataset datasets/<trial>
"""
import csv
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`; see 1_calibrate_intrinsics.py for why

import importlib.util
from collections import defaultdict
import numpy as np
import cv2
from scipy.optimize import least_squares
from helpers import config as cfg
from helpers.script_args import apply_dataset_arg

apply_dataset_arg(cfg)
from helpers.geometry import T, W, H, CORNERS, BOX_EDGES as E, LOCAL as LOC

SESSION = cfg.session_dir()
N = cfg.N_DOMINOES
CAM0, CAM1 = cfg.cams()
CAMS = [CAM0, CAM1]
CAMIDX = {CAM0[0]: 0, CAM1[0]: 1}

TRACK_LO, TRACK_HI = cfg.FRAME_LO, cfg.FRAME_HI       # the frame range KLT tracks over, from dataset.yaml
LK = dict(winSize=(25, 25), maxLevel=4,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

# Forward-backward consistency threshold, in pixels: a corner is tracked forward one frame, then
# backward from its new position, and is judged lost (and dropped for this and every later frame)
# if it does not land within this distance of where it started. A looser threshold lets a
# domino's top corners, which move fastest and rotate most as the domino falls, survive tracking
# deeper into the topple; the resulting extra noise in those corners is then absorbed by the
# per-frame pose outlier gates below (MAX_ROT_STEP, MAX_TR_STEP, MAX_BASE_DRIFT) rather than by
# tightening this threshold.
FB_THRESH = 3.0

# Each frame's pose is fit independently from that frame's triangulated corners, which makes it
# vulnerable to occasional large, spurious jumps. A real domino cannot rotate or translate by more
# than a small amount within a single frame at this recording rate, so a fitted pose that differs
# from the previous accepted pose by more than these bounds is rejected, and the previous pose is
# held for this frame instead.
MAX_ROT_STEP = 10.0    # degrees: maximum plausible rotation change between consecutive frames
MAX_TR_STEP = 30.0     # millimetres: maximum plausible translation change between consecutive frames

# If a domino's pose is rejected by the plausibility gate above for this many consecutive frames,
# the held pose is judged stale: the true motion has moved on, and the gate is now rejecting
# every new, correct estimate purely because it disagrees with an outdated reference. The next
# estimate is then accepted unconditionally, to resynchronize with the true motion. Without this,
# a single bad frame could otherwise freeze a domino's reported pose for the rest of the fall.
REACQUIRE = 3

# Rigid-model feedback: after fitting a domino's pose each frame, its tracked corner positions
# could be reset onto the positions the rigid box predicts at that pose, so that KLT is only ever
# asked to track a one-frame increment and drift cannot accumulate across the whole fall. This
# was implemented and tested, but found to be net negative on this experiment's footage: snapping
# corners onto the fitted pose reinforces that pose's own drift, and this was observed to cause
# the first few dominoes, which become partly occluded soonest, to over-rotate past flat, without
# a clear benefit to tracking in the densely packed middle of the chain. It is left here, disabled
# by default, as a documented option rather than removed outright.
RIGID_FEEDBACK = False
REANCHOR_GATE = 6.0    # pixels: with RIGID_FEEDBACK enabled, a corner is snapped back onto the
                       # rigid-box projection only once it has drifted from it by more than this

# A domino topples about a base that stays close to its nominal position on the rail, so a fitted
# pose whose translation has moved far from that nominal position most likely reflects a tracking
# failure for the whole domino, for example the first domino once it has been buried by the
# second, rather than a real large displacement. Such poses are rejected and the previous pose is
# held instead.
MAX_BASE_DRIFT = 45.0  # millimetres: maximum base-origin deviation from the nominal position (i * spacing, 0, 0)

# After the direct triangulation-plus-Kabsch solve above gives a rough 3D pose, it is refined by
# minimizing 2D reprojection error against both cameras' precisely observed corner positions (see
# refine_pose()). This tightens the fit that comparatively weak-baseline depth triangulation
# otherwise leaves coarse, while a weak tether to the previous frame's pose (PREV_ROT_TETHER,
# PREV_TR_TETHER below) keeps the refinement from drifting once it becomes under-constrained.
REFINE_2D = True
REFINE_FSCALE = 2.0    # pixels: Huber loss scale for the refinement, downweighting corners that
                       # are jittery or already somewhat drifted rather than letting them dominate the fit

# The pose is fit each frame to whichever corners are currently visible; the rigid box supplies
# the rest. Warm-starting from the previous frame's pose, and tethering weakly to it during
# refinement, stabilises whichever degrees of freedom become weakly observed once several corners
# have vanished, for example when only the coplanar front face remains visible as a domino lies
# flat and depth is otherwise unconstrained by that frame's data alone.
PREV_ROT_TETHER = 3.0  # pixels of residual per radian of deviation from the previous rotation
PREV_TR_TETHER = 0.03  # pixels of residual per millimetre of deviation from the previous translation

# Colour-masked tracking: when the dominoes cycle through a small palette of colours so that
# neighbours are never identical, each domino's corners could be tracked on an image masked to
# its own colour class, so that the optical-flow window cannot be pulled onto an overlapping,
# differently coloured neighbour during the collapse. This was implemented and tested, but found
# to hurt tracking on this experiment's footage: as a domino tilts, the visible colour of a given
# surface patch shifts, the colour mask shrinks away from the corner being tracked, and KLT loses
# it entirely, which is worse than the cross-talk the masking was meant to prevent. It is left
# here, disabled by default, as a documented option rather than removed outright.
KLT_COLOR = False
COLOR_THRESH = 34.0    # CIELAB a/b distance threshold for colour-class membership
COLOR_MIN_L = 28       # ignore pixels darker than this CIELAB lightness (shadow or occlusion)
RAIL_LMAX = 200        # ignore pixels brighter than this CIELAB lightness (the rail itself)
FEATHER = 2.5          # pixels: Gaussian blur radius applied to the mask edge, so the mask
                       # boundary does not itself present a spurious trackable edge


# ----------------------------------------------------------------- calibration / geometry
def load_cams():
    """Load the two cameras' extrinsics and intrinsics from scene_extrinsics.npz.

    Returns a list of (R, t, K, D) tuples, one per camera, with the
    extrinsic rotation already converted from its stored rotation-vector
    form into a full 3x3 matrix.
    """
    c = np.load(SESSION + "/scene_extrinsics.npz", allow_pickle=True)
    cams = []
    for s in (0, 1):
        Rc, _ = cv2.Rodrigues(c[f"rvec{s}"])
        cams.append((Rc, c[f"tvec{s}"].reshape(3, 1), c[f"K{s}"], c[f"D{s}"]))
    return cams


def project(local_pts, p, cam):
    """Project points given in a domino's local frame into one camera's image, at domino pose `p`.

    `p` is the domino's own pose (rotation vector followed by
    translation) in the chain frame; `cam` is that camera's (R, t, K, D)
    as returned by load_cams(). The two poses are composed before
    projecting, so a point moves directly from domino-local coordinates
    to image pixels in a single call.
    """
    Rc, tc, K, D = cam
    Rd, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    rvec_c, _ = cv2.Rodrigues(Rc @ Rd)
    tvec_c = Rc @ p[3:].reshape(3, 1) + tc
    uv, _ = cv2.projectPoints(local_pts.astype(np.float32), rvec_c, tvec_c, K, D)
    return uv.reshape(-1, 2)


SHARPEN = 1.2          # unsharp-mask amount applied before tracking (0 disables it); sharper corner
                       # edges give the optical-flow tracker a stronger, more localized gradient to lock onto


def frame_data(cam, t):
    """Load and demosaic one frame once, returning both images tracking and colour masking need.

    Demosaicing is the expensive step, so it is performed exactly once
    per frame and both derived images are returned together: `g` is a
    sharpened grayscale image (see SHARPEN) for optical-flow tracking,
    and `lab` is a lightly blurred CIELAB image for colour-class
    masking, used only when KLT_COLOR is enabled.
    """
    bgr = cfg.load_color(cam, t)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if SHARPEN > 0:
        blur = cv2.GaussianBlur(g, (0, 0), 1.0)
        g = cv2.addWeighted(g, 1 + SHARPEN, blur, -SHARPEN, 0)
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2LAB)
    return g, lab


def masked_gray(g, lab, centroid):
    """Return `g` with everything outside the given colour class suppressed to black.

    A pixel is kept only if its CIELAB a/b distance from `centroid` is
    below COLOR_THRESH and its lightness falls between COLOR_MIN_L and
    RAIL_LMAX, which excludes both shadowed pixels and the bright rail.
    The mask edge is feathered by FEATHER pixels so that it does not
    itself present a sharp, spuriously trackable edge to the
    optical-flow tracker. This function, and every function below down
    to and including track_camera(), belongs to the colour-masked
    tracking path described under KLT_COLOR above; none of them are
    currently called by run(), the actual tracking driver, which
    performs its own one-frame KLT increment inline for both cameras at
    once instead (see run() for why). They are kept as a complete,
    working reference implementation of that alternative, should
    colour-based disambiguation need revisiting for a future dataset.
    """
    ab = lab[:, :, 1:3].astype(np.float32)
    d = np.sqrt(((ab - centroid) ** 2).sum(2))
    L = lab[:, :, 0]
    m = ((d < COLOR_THRESH) & (L > COLOR_MIN_L) & (L < RAIL_LMAX)).astype(np.float32)
    m = cv2.GaussianBlur(m, (0, 0), FEATHER)
    return (g.astype(np.float32) * m).astype(np.uint8)


# ----------------------------------------------------------------- frame-0 corners
def _load_module(path, var):
    """Import a Python file by path and return one of its module-level attributes."""
    spec = importlib.util.spec_from_file_location("m", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return getattr(m, var)


def load_frame0():
    """Load this trial's frame-0 corner labels, per camera.

    Returns a list indexed by camera (0, then 1), each entry a tuple of
    (an Mx2 array of corner pixel positions at frame 0, a parallel list
    of (domino, corner_name) for each point). Labels are read from
    keyframes.py's frame-0 rows when present; if keyframes.py exists but
    holds only a later, final-frame anchor (in which case its frame-0
    rows are empty), this falls back to the legacy scene_landmarks.py
    format. Raises if neither source provides any frame-0 corners, since
    tracking cannot proceed without a starting point.
    """
    per_cam = {0: [], 1: []}
    src = None
    if os.path.exists(SESSION + "/keyframes.py"):
        for fr, dom, camlabel, corner, u, v in _load_module(SESSION + "/keyframes.py", "KEYFRAMES"):
            if fr == TRACK_LO and corner in CORNERS:
                per_cam[CAMIDX[camlabel]].append((dom, corner, (u, v)))
        if per_cam[0] or per_cam[1]:
            src = "keyframes.py"
    if src is None and os.path.exists(SESSION + "/scene_landmarks.py"):
        for camlabel, ents in _load_module(SESSION + "/scene_landmarks.py", "MANUAL_INIT").items():
            for u, v, dom, corner in ents:
                if corner in CORNERS:
                    per_cam[CAMIDX[camlabel]].append((dom, corner, (u, v)))
        src = "scene_landmarks.py"
    if src is None:
        raise SystemExit("[klt] no frame-0 corners (keyframes.py / scene_landmarks.py)")
    out = []
    for ci in (0, 1):
        ent = per_cam[ci]
        out.append((np.array([[u, v] for _, _, (u, v) in ent], np.float32),
                    [(d, c) for d, c, _ in ent]))
        print(f"[klt] cam{ci}: {len(ent)} frame-0 corners "
              f"({len(set(d for d, _, _ in ent))} dominoes) from {src}")
    return out


def color_setup(f0):
    """Assign each domino to a colour class from its frame-0 appearance, for KLT_COLOR masking.

    Each domino's reference colour is the median CIELAB a/b value in a
    small patch around its frame-0 corner centroid, averaged across
    both cameras where available; these reference colours are then
    grouped into cfg.n_colors() classes with k-means. Returns the
    per-domino class assignment and, per camera, each class's centroid
    colour, which masked_gray() needs to build that camera's colour
    masks. Used only when KLT_COLOR is enabled.
    """
    ncolors = cfg.n_colors()
    labs = [frame_data(CAMS[ci], TRACK_LO)[1] for ci in (0, 1)]
    per = [{}, {}]
    for ci in (0, 1):
        pts, idx = f0[ci]
        byd = defaultdict(list)
        for j, (d, _) in enumerate(idx):
            byd[d].append(pts[j])
        for d, ps in byd.items():
            cx, cy = np.mean(ps, axis=0); cx, cy = int(round(cx)), int(round(cy))
            patch = labs[ci][max(0, cy - 3):cy + 4, max(0, cx - 3):cx + 4, 1:3].reshape(-1, 2)
            per[ci][d] = np.median(patch, axis=0) if len(patch) else np.array([128, 128], np.float32)
    doms = sorted(set(per[0]) | set(per[1]))
    refs = np.array([np.mean([per[ci][d] for ci in (0, 1) if d in per[ci]], axis=0)
                     for d in doms], np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, _ = cv2.kmeans(refs, ncolors, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    class_of = {d: int(lbl[i]) for i, d in enumerate(doms)}
    centroids = []
    for ci in (0, 1):
        cen = {}
        for c in range(ncolors):
            mem = [per[ci][d] for d in doms if class_of[d] == c and d in per[ci]]
            cen[c] = np.mean(mem, axis=0) if mem else np.array([128, 128], np.float32)
        centroids.append(cen)
    print(f"[colour] {ncolors} classes, sequence: {[class_of[d] for d in doms]}")
    return class_of, centroids


# ----------------------------------------------------------------- KLT (colour-masked path; see the note in masked_gray() above)
def tracking_images(cam, t, classes, centroids):
    """Return, per colour class, the image that class's corners should be tracked on this frame.

    With KLT_COLOR disabled, every class is tracked on the same plain
    grayscale image; with it enabled, each class instead gets its own
    colour-masked image from masked_gray().
    """
    g, lab = frame_data(cam, t)
    if not KLT_COLOR:
        return {c: g for c in classes}
    return {c: masked_gray(g, lab, centroids[c]) for c in classes}


def track_camera(cam, pts0, idx, class_of, centroids, frames):
    """KLT-track every frame-0 corner of one camera forward through `frames`.

    Each colour class (or, with KLT_COLOR disabled, the single implicit
    class containing every corner) is tracked on its own image from
    tracking_images(). Optical flow advances one frame at a time, each
    step verified with a forward-backward consistency check (see
    FB_THRESH); once a corner fails that check, or was already lost on
    an earlier frame, it is marked invalid for the remainder of the
    sequence and reported as NaN from that point on. Returns a
    dictionary mapping frame number to an Mx2 array of corner positions,
    where M is the total number of frame-0 corners for this camera, in
    the same order as `idx`.
    """
    M = len(pts0)
    classes = sorted({class_of[d] for d, _ in idx})
    groups = {c: np.array([j for j, (d, _) in enumerate(idx) if class_of[d] == c]) for c in classes}
    out = {frames[0]: pts0.copy()}
    valid = np.ones(M, bool)
    prev = tracking_images(cam, frames[0], classes, centroids)
    cur = {c: pts0[groups[c]].reshape(-1, 1, 2).astype(np.float32) for c in classes}
    for t in frames[1:]:
        nimg = tracking_images(cam, t, classes, centroids)
        res = np.full((M, 2), np.nan, np.float32)
        for c in classes:
            gi = groups[c]
            if len(gi) == 0:
                continue
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev[c], nimg[c], cur[c], None, **LK)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(nimg[c], prev[c], nxt, None, **LK)
            fb = np.linalg.norm((back - cur[c]).reshape(-1, 2), axis=1)
            lost = (st.ravel() == 0) | (st2.ravel() == 0) | (fb > FB_THRESH)
            for k, j in enumerate(gi):
                if not valid[j] or lost[k]:
                    valid[j] = False
                else:
                    res[j] = nxt[k].ravel()
            cur[c] = nxt
        out[t] = res
        prev = nimg
        if t % 100 == 0:
            print(f"  {cam[0]} f{t}: {int(valid.sum())}/{M} corners alive")
    return out


# ----------------------------------------------------------------- per-frame pose fit
def tri_setup():
    """Load the two cameras' calibration and precompute their 3x4 projection matrices for triangulation."""
    c = np.load(SESSION + "/scene_extrinsics.npz", allow_pickle=True)
    R0, _ = cv2.Rodrigues(c["rvec0"]); R1, _ = cv2.Rodrigues(c["rvec1"])
    return dict(K0=c["K0"], D0=c["D0"], K1=c["K1"], D1=c["D1"],
                P0=c["K0"] @ np.hstack([R0, c["tvec0"].reshape(3, 1)]),
                P1=c["K1"] @ np.hstack([R1, c["tvec1"].reshape(3, 1)]))


def kabsch(L, Wld):
    """Solve for the rigid rotation and translation mapping local points L onto world points Wld.

    A closed-form least-squares solution via SVD, without a scale
    factor, since the domino box's true physical dimensions are already
    known and fixed. Used to fit a domino's rigid pose directly from a
    set of triangulated corner positions, given their known positions
    in the domino's local frame.
    """
    lc = L.mean(0); wc = Wld.mean(0)
    U, S, Vt = np.linalg.svd((L - lc).T @ (Wld - wc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, wc - R @ lc


ROBUST_FLOOR = 6.0     # millimetres: a corner is treated as an outlier if its rigid-fit residual
                       # exceeds max(2.5 * median residual, this floor)


def kabsch_robust(L, X, iters=3):
    """Fit a rigid pose from triangulated points with iterative outlier rejection.

    A tracked corner whose triangulated 3D position is inconsistent
    with the known rigid box, typically because weak-baseline depth
    triangulation or accumulated KLT drift has displaced it, is dropped
    and the fit is repeated on the remaining inliers, for up to `iters`
    passes. The inlier threshold adapts to the current residual spread
    (2.5 times the median residual) but never tightens below
    ROBUST_FLOOR, so a tightly clustered but genuinely correct set of
    residuals cannot be progressively whittled down to too few points.
    Returns (R, t, n_inliers); a caller should treat the fit as
    unreliable once n_inliers falls below 4, the minimum needed to
    constrain a 6-DOF rigid pose.
    """
    keep = np.ones(len(L), bool)
    R, t = kabsch(L, X)
    for _ in range(iters):
        res = np.linalg.norm(L @ R.T + t - X, axis=1)
        thr = max(2.5 * np.median(res[keep]), ROBUST_FLOOR)
        new = res < thr
        if new.sum() < 4 or np.linalg.matrix_rank(L[new] - L[new].mean(0), tol=1e-3) < 3:
            break                                   # too few / degenerate inliers -> keep the previous fit
        if (new == keep).all():
            break
        keep = new
        R, t = kabsch(L[keep], X[keep])
    return R, t, int(keep.sum())


def plausible(p, prev):
    """Return whether pose `p` is within one frame's physically plausible reach of pose `prev`.

    Compares the rotation and translation change against MAX_ROT_STEP
    and MAX_TR_STEP respectively; used to reject implausible
    single-frame pose jumps (see the module-level tuning parameters
    near the top of this file).
    """
    Rp, _ = cv2.Rodrigues(p[:3].reshape(3, 1)); Rq, _ = cv2.Rodrigues(prev[:3].reshape(3, 1))
    drot = np.degrees(np.linalg.norm(cv2.Rodrigues(Rp @ Rq.T)[0]))
    return drot < MAX_ROT_STEP and np.linalg.norm(p[3:] - prev[3:]) < MAX_TR_STEP


def refine_pose(p_init, obs, cams, prev):
    """Refine a domino's pose by minimizing 2D reprojection error over its currently visible corners.

    `obs` is a list of (local_corner_position, camera_index,
    observed_pixel) triples for whichever corners are visible in either
    camera this frame; the rigid box already determines the position of
    corners that are not visible, so only the visible ones enter the
    fit. A Huber loss (REFINE_FSCALE) downweights corners whose
    observed position is noisier or more drifted than the rest. When
    `prev`, the previous frame's pose, is available, a weak additional
    residual tethers the solution toward it (PREV_ROT_TETHER,
    PREV_TR_TETHER), which stabilises whichever degrees of freedom the
    current frame's visible corners do not tightly constrain, rather
    than letting the optimizer drive them arbitrarily far in pursuit of
    a marginal reprojection-error improvement.
    """
    def resid(p):
        r = [project(loc.reshape(1, 3), p, cams[ci]).ravel() - uv for loc, ci, uv in obs]
        if prev is not None:
            r.append(PREV_ROT_TETHER * (p[:3] - prev[:3]))
            r.append(PREV_TR_TETHER * (p[3:] - prev[3:]))
        return np.concatenate(r)
    return least_squares(resid, p_init, method="trf", loss="huber",
                         f_scale=REFINE_FSCALE, max_nfev=50).x


def pose_at(domino, t, tracks, idx_maps, tri, cams, prev):
    """Build one domino's per-camera observed-corner dictionary at frame t, then fit its pose.

    Companion to track_camera(): it expects a full `tracks` dictionary
    of the kind track_camera() returns, mapping frame number to every
    corner's position. Since run(), the tracker's actual driver,
    maintains only the current frame's live corner state rather than a
    full per-frame history, it calls build_pc() and pose_from_pc()
    directly instead of through this function; pose_at() is kept as
    part of the same unused reference implementation as track_camera()
    (see the note in masked_gray()).
    """
    pc = [{}, {}]
    for ci in (0, 1):
        pts = tracks[ci].get(t)
        if pts is None:
            continue
        for j, (d, corner) in enumerate(idx_maps[ci]):
            if d == domino and np.isfinite(pts[j]).all():
                pc[ci][corner] = pts[j]
    return pose_from_pc(pc, tri, cams, prev)


def pose_from_pc(pc, tri, cams, prev):
    """Fit a domino's pose from whichever of its corners are currently visible, in either camera.

    `pc[ci]` is {corner_name: pixel_position} for camera `ci`. At least
    six observations across both cameras combined are required to
    constrain a 6-DOF pose with margin for the 2D refinement step below;
    with fewer than that, None is returned and the caller holds the
    previous pose instead.

    The initial pose estimate comes from triangulating whichever
    corners are visible in both cameras at once and fitting the rigid
    box to them with kabsch_robust(), provided at least four such
    corners are available and are not nearly coplanar or collinear,
    which would leave the fit under-constrained. When too few corners
    are shared between the two cameras for this, for example because a
    domino is visible in only one camera this frame, the previous
    frame's pose is used as the initial estimate instead; if no
    previous pose exists either, fitting is not possible and None is
    returned.

    From that initial estimate, refine_pose() then fits the pose
    against every visible corner in either camera, not only the ones
    shared by both, which is what lets a domino continue to be tracked,
    at reduced precision, even when it is fully visible in only one
    camera for a stretch of frames.
    """
    obs = [(np.array(CORNERS[k], float), ci, pc[ci][k]) for ci in (0, 1) for k in pc[ci]]
    if len(obs) < 6:                                  # need enough reprojection constraints
        return None

    # Initial estimate: triangulation + Kabsch if the both-camera corners span 3D,
    # otherwise the previous frame's pose (see the docstring above).
    common = [k for k in pc[0] if k in pc[1]]
    Lc = np.array([CORNERS[k] for k in common], float) if common else np.zeros((0, 3))
    p_init = None
    if len(common) >= 4 and np.linalg.matrix_rank(Lc - Lc.mean(0), tol=1e-3) >= 3:
        u0 = cv2.undistortPoints(np.array([pc[0][k] for k in common], np.float32).reshape(-1, 1, 2),
                                 tri["K0"], tri["D0"], P=tri["K0"])
        u1 = cv2.undistortPoints(np.array([pc[1][k] for k in common], np.float32).reshape(-1, 1, 2),
                                 tri["K1"], tri["D1"], P=tri["K1"])
        X = cv2.triangulatePoints(tri["P0"], tri["P1"], u0.reshape(-1, 2).T, u1.reshape(-1, 2).T)
        X = (X[:3] / X[3]).T
        R, tt, nin = kabsch_robust(Lc, X)
        if nin >= 4:
            p_init = np.concatenate([cv2.Rodrigues(R)[0].ravel(), tt])
    if p_init is None:
        if prev is None:
            return None                               # no init available
        p_init = prev.copy()                          # rigid box + reprojection of visible corners
    return refine_pose(p_init, obs, cams, prev) if REFINE_2D else p_init


def rot_angle(p):
    """Return the magnitude of pose `p`'s rotation, in degrees, independent of its rotation-vector representation.

    A rotation vector's own norm is not, by itself, a safe measure of
    rotation magnitude near 180 degrees, where equivalent rotations can
    be represented by rotation vectors of different length; converting
    through the rotation matrix and back removes that ambiguity.
    """
    R, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def load_final():
    """Load the final-frame manual anchor, if one was labeled with 2_click_scene_landmarks.py.

    Looks for the latest frame recorded in keyframes.py; if that frame
    is frame 0 (no anchor was ever added) or keyframes.py does not
    exist, returns (None, None), meaning apply_final_anchor() below has
    nothing to do. Otherwise returns the anchor frame number together
    with each domino's labeled corners at that frame, per camera.
    """
    if not os.path.exists(SESSION + "/keyframes.py"):
        return None, None
    KF = _load_module(SESSION + "/keyframes.py", "KEYFRAMES")
    frs = sorted({r[0] for r in KF})
    Tf = frs[-1] if frs else TRACK_LO
    if Tf <= TRACK_LO:                                # only frame-0 (or no) labels -> no anchor
        return None, None
    pc = {i: [{}, {}] for i in range(N)}
    for fr, dom, camlabel, corner, u, v in KF:
        if fr == Tf and corner in CORNERS:
            pc[dom][CAMIDX[camlabel]][corner] = np.array([u, v], float)
    return Tf, pc


def apply_final_anchor(poses, tri, cams):
    """Correct accumulated forward-tracking drift using the labeled final-frame anchor, if any.

    Optical-flow tracking accumulates small errors over the course of a
    long fall; if the chain was also labeled by hand at its final,
    settled frame (see 2_click_scene_landmarks.py), that gives an exact
    target pose the tracked trajectory should have reached there. For
    each domino with an anchor, the discrepancy between the tracked
    pose at the anchor frame and the domino's actual labeled pose there
    is computed, and this correction is blended into every earlier
    frame's pose, weighted by that frame's toppling progress (0 while
    the domino is still standing, rising to 1 once it has reached the
    anchor's own rotation magnitude). This concentrates the correction
    into the part of the trajectory where the domino is actually
    moving and leaves the standing phase, where there is no drift to
    correct, unchanged. Rotation is blended with spherical linear
    interpolation (Slerp) and translation linearly. Has no effect,
    returning `poses` unchanged, if no final-frame anchor was labeled.
    """
    from scipy.spatial.transform import Rotation, Slerp
    Tf, fpc = load_final()
    if Tf is None:
        return poses
    print(f"[final-anchor] correcting drift to manual labels at frame {Tf}")
    n_ok = 0
    for i in range(N):
        if Tf not in poses[i]:
            continue
        Pf = pose_from_pc(fpc[i], tri, cams, poses[i][Tf])
        if Pf is None:
            continue
        Pfwd = poses[i][Tf]
        Rf, _ = cv2.Rodrigues(Pf[:3].reshape(3, 1)); Rw, _ = cv2.Rodrigues(Pfwd[:3].reshape(3, 1))
        rot_d = Rotation.from_matrix(Rf @ Rw.T)        # Rd @ Rfwd = Rf
        dtt = Pf[3:] - Pfwd[3:]
        angTf = rot_angle(Pfwd)
        slerp = Slerp([0, 1], Rotation.concatenate([Rotation.identity(), rot_d]))
        for t in list(poses[i]):
            if t >= Tf:
                poses[i][t] = Pf.copy()                # at/after the anchor: the labelled pose
                continue
            w = float(np.clip(rot_angle(poses[i][t]) / angTf, 0, 1)) if angTf > 1e-3 else 0.0
            Rc = slerp([w])[0].as_matrix() @ cv2.Rodrigues(poses[i][t][:3].reshape(3, 1))[0]
            poses[i][t] = np.concatenate([cv2.Rodrigues(Rc)[0].ravel(), poses[i][t][3:] + w * dtt])
        n_ok += 1
    print(f"[final-anchor] corrected {n_ok}/{N} dominoes")
    return poses


# ----------------------------------------------------------------- driver
def build_pc(i, cur, valid, groups, cnames):
    """Build one domino's per-camera {corner_name: position} dictionary from the live KLT state.

    Only corners currently marked valid and finite are included; a
    corner KLT has lost is simply absent, and pose_from_pc() relies on
    the rigid box to supply its position implicitly through whatever
    corners remain.
    """
    pc = [{}, {}]
    for ci in (0, 1):
        for j in groups[ci][i]:
            if valid[ci][j] and np.isfinite(cur[ci][j]).all():
                pc[ci][cnames[ci][j]] = cur[ci][j]
    return pc


def reanchor(i, pose, cur, valid, groups, loc3d, cams, accepted):
    """Apply rigid-model feedback: reset tracked corner positions toward the rigid box's own prediction.

    Two cases are handled differently. A corner that has been lost by
    KLT, or was never tracked this frame, is always revived onto the
    rigid box's projected position at the newly fitted pose, so the
    corner set handed to KLT next frame is always complete and every
    future fit has something to work from at that corner. A corner
    that is still being tracked but has drifted from the rigid
    projection by more than REANCHOR_GATE is snapped back onto it only
    when this frame's pose was a fresh, plausibility-gated acceptance
    (`accepted`), not when the held pose is a stale one carried over
    from an earlier frame; snapping corners onto a stale pose would
    otherwise actively prevent the tracker from ever re-acquiring the
    domino's true position. Only takes effect when RIGID_FEEDBACK is
    enabled (see run()).
    """
    for ci in (0, 1):
        for j in groups[ci][i]:
            proj = project(loc3d[ci][j].reshape(1, 3), pose, cams[ci]).ravel()
            if (not valid[ci][j]) or (not np.isfinite(cur[ci][j]).all()):
                cur[ci][j] = proj; valid[ci][j] = True
            elif accepted and np.linalg.norm(cur[ci][j] - proj) > REANCHOR_GATE:
                cur[ci][j] = proj


def _accept(p, i, last, started, streak, nominal):
    """Apply the base-drift, plausibility, and re-acquisition gates to a newly fitted pose.

    Returns True and updates `last`, `started`, and `streak` in place
    if `p` is accepted as domino `i`'s new pose for the current frame;
    returns False, leaving `last[i]` unchanged, if `p` is None
    (pose_from_pc() could not fit one) or fails the gates. A pose is
    accepted if its base has not drifted implausibly from the nominal
    rail position (MAX_BASE_DRIFT) and it is either the domino's first
    pose, physically plausible relative to the last accepted one
    (plausible()), or the domino has failed this gate for REACQUIRE
    consecutive frames, at which point the gate is bypassed once to let
    the tracker resynchronize with the true motion.
    """
    if p is not None and np.linalg.norm(p[3:] - nominal[i][3:]) < MAX_BASE_DRIFT:
        if not started[i] or plausible(p, last[i]) or streak[i] >= REACQUIRE:
            last[i] = p; started[i] = True; streak[i] = 0
            return True
        streak[i] += 1
    return False


def run():
    """Track every domino through the trial and write its per-frame pose.

    For each frame after frame 0, every corner is advanced one KLT step
    in both cameras together (the per-camera increment is the same
    operation track_camera() performs, but is inlined here across both
    cameras at once, frame by frame, rather than one whole camera at a
    time, since fitting a domino's pose each frame needs that frame's
    corners from both cameras simultaneously). Every domino's pose is
    then refit from whichever of its corners remain valid, gated
    through _accept(). If RIGID_FEEDBACK is enabled, corner positions
    are also fed back toward the rigid-box prediction after each
    frame's fit (reanchor()). Once every frame has been processed, a
    labeled final-frame anchor, if one exists, is applied to correct
    accumulated drift (apply_final_anchor()), and the resulting poses
    are written to domino_poses.csv and rendered as overlay videos.
    """
    cams = load_cams(); tri = tri_setup(); f0 = load_frame0()
    idx_maps = [f0[0][1], f0[1][1]]
    cnames = [[c for (_, c) in idx_maps[ci]] for ci in (0, 1)]
    loc3d = [np.array([CORNERS[c] for (_, c) in idx_maps[ci]], float) for ci in (0, 1)]
    groups = [{i: [j for j, (d, _) in enumerate(idx_maps[ci]) if d == i] for i in range(N)}
              for ci in (0, 1)]
    frames = list(range(TRACK_LO, TRACK_HI))
    print(f"[klt] rigid-feedback tracking {len(frames)} frames "
          f"({'on' if RIGID_FEEDBACK else 'off'})...")

    cur = [f0[ci][0].astype(np.float32).copy() for ci in (0, 1)]   # live corner positions per cam
    valid = [np.ones(len(cur[ci]), bool) for ci in (0, 1)]
    nominal = {i: np.array([0, 0, 0, i * cfg.SPACING_MM, 0, 0], float) for i in range(N)}
    last = {i: nominal[i].copy() for i in range(N)}
    started = {i: False for i in range(N)}; streak = {i: 0 for i in range(N)}
    poses = {i: {} for i in range(N)}

    prev_img = [frame_data(CAMS[ci], frames[0])[0] for ci in (0, 1)]
    for i in range(N):                                   # frame-0: fit, then snap corners to model
        ok = _accept(pose_from_pc(build_pc(i, cur, valid, groups, cnames), tri, cams, None),
                     i, last, started, streak, nominal)
        poses[i][frames[0]] = last[i].copy()
        if started[i] and RIGID_FEEDBACK:
            reanchor(i, last[i], cur, valid, groups, loc3d, cams, ok)

    for t in frames[1:]:
        img = [frame_data(CAMS[ci], t)[0] for ci in (0, 1)]
        for ci in (0, 1):                                # one-frame KLT increment, both cameras
            pcur = cur[ci].reshape(-1, 1, 2)
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(prev_img[ci], img[ci], pcur, None, **LK)
            back, st2, _ = cv2.calcOpticalFlowPyrLK(img[ci], prev_img[ci], nxt, None, **LK)
            fb = np.linalg.norm((back - pcur).reshape(-1, 2), axis=1)
            cur[ci] = nxt.reshape(-1, 2)
            valid[ci] = valid[ci] & (st.ravel() != 0) & (st2.ravel() != 0) & (fb <= FB_THRESH)
        for i in range(N):                               # fit pose, then rigid-model feedback
            ok = _accept(pose_from_pc(build_pc(i, cur, valid, groups, cnames), tri, cams,
                                      last[i] if started[i] else None),
                         i, last, started, streak, nominal)
            poses[i][t] = last[i].copy()
            if started[i] and RIGID_FEEDBACK:
                reanchor(i, last[i], cur, valid, groups, loc3d, cams, ok)
        prev_img = img
        if t % 100 == 0:
            print(f"  f{t}")

    poses = apply_final_anchor(poses, tri, cams)         # no-op unless final-frame labels exist
    write_csv(poses)
    render(poses, cams)


def write_csv(poses):
    """Write every domino's pose at every frame in the configured frame range to domino_poses.csv.

    A domino is held at its most recently tracked pose for any output
    frame where tracking did not produce a new pose for it, for example
    if its last tracked frame precedes FRAME_HI, rather than leaving a
    gap in the output.
    """
    out = f"{SESSION}/domino_poses.csv"
    rng = list(range(cfg.FRAME_LO, cfg.FRAME_HI, cfg.FRAME_STEP))
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "domino", "rx", "ry", "rz", "tx", "ty", "tz"])
        for i in range(N):
            seq = poses[i]
            last = seq[min(seq)]
            for t in rng:
                if t in seq:
                    last = seq[t]
                w.writerow([t, i, *last])
    print(f"wrote {out}")


def render(poses, cams):
    """Render each camera's tracked overlay video: the rigid box wireframe at each frame's fitted pose.

    Reviewing these videos is the primary way to catch tracking
    problems, such as drift, prematurely lost corners, or implausible
    pose jumps, before the pose data is trusted for reconstruction or
    analysis.
    """
    frames = list(range(TRACK_LO, TRACK_HI, max(1, cfg.FRAME_STEP)))
    vw = {ci: cv2.VideoWriter(f"{SESSION}/track_{CAMS[ci][0]}.mp4",
                              cv2.VideoWriter_fourcc(*"mp4v"), 30, (1440, 720))
          for ci in (0, 1)}
    for t in frames:
        for ci in (0, 1):
            g = cfg.load_gray(CAMS[ci], t)
            vis = cv2.cvtColor(cv2.normalize(g, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
                               cv2.COLOR_GRAY2BGR)
            for i in range(N):
                if t not in poses[i]:
                    continue
                P = project(LOC, poses[i][t], cams[ci]).astype(int)
                for a, b in E:
                    cv2.line(vis, tuple(P[a]), tuple(P[b]), (0, 255, 0), 1)
            vw[ci].write(cv2.resize(vis, (1440, 720), interpolation=cv2.INTER_NEAREST))
    for ci in vw:
        vw[ci].release()
    print(f"wrote {SESSION}/track_cam0.mp4 , track_cam1.mp4")


if __name__ == "__main__":
    run()
