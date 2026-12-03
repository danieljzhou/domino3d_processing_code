"""
Stage 4 - Track each domino's 6-DOF pose through every frame.

Follows the frame-0 corners (from 2_click_scene_landmarks.py) forward with
KLT optical flow in both cameras, then fits each domino's rigid-box pose
per frame by triangulating the visible corners (Kabsch/SVD) and refining
against 2D reprojection error.

Inputs : <session>/keyframes.py (frame-0 corners), scene_extrinsics.npz.
Outputs: <session>/domino_poses.csv, track_cam0.mp4, track_cam1.mp4.
Run    : python 4_track_dominoes.py --dataset datasets/<trial>
"""
import csv
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`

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

TRACK_LO, TRACK_HI = cfg.FRAME_LO, cfg.FRAME_HI       # frame range to track, from dataset.yaml
LK = dict(winSize=(25, 25), maxLevel=4,
          criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))

# forward-backward consistency threshold (pixels): a corner failing this is dropped for good
FB_THRESH = 3.0

# per-frame pose plausibility gate: reject a fit that jumps more than this from the last pose
MAX_ROT_STEP = 10.0    # degrees
MAX_TR_STEP = 30.0     # millimetres

# after this many consecutive rejections, accept the next estimate unconditionally (resync)
REACQUIRE = 3

# optional: snap tracked corners onto the rigid-box prediction each frame so drift can't
# accumulate; tested and found net negative on this footage, kept disabled
RIGID_FEEDBACK = False
REANCHOR_GATE = 6.0    # pixels: drift from the rigid-box projection before a corner is snapped back

# reject a pose whose base has drifted implausibly far from its nominal rail position
MAX_BASE_DRIFT = 45.0  # millimetres, from nominal (i * spacing, 0, 0)

# refine the rough triangulated pose against 2D reprojection error (see refine_pose())
REFINE_2D = True
REFINE_FSCALE = 2.0    # pixels: Huber loss scale, downweights jittery/drifted corners

# weak tether to the previous frame's pose during refinement, to stabilize weakly-observed DOFs
PREV_ROT_TETHER = 3.0  # residual (pixels) per radian of rotation deviation
PREV_TR_TETHER = 0.03  # residual (pixels) per millimetre of translation deviation

# optional: track each domino's corners on an image masked to its own colour class, to avoid
# cross-talk between neighbours; tested and found net negative on this footage, kept disabled
KLT_COLOR = False
COLOR_THRESH = 34.0    # CIELAB a/b distance threshold for colour-class membership
COLOR_MIN_L = 28       # ignore pixels darker than this CIELAB lightness (shadow or occlusion)
RAIL_LMAX = 200        # ignore pixels brighter than this CIELAB lightness (the rail itself)
FEATHER = 2.5          # pixels: Gaussian blur radius applied to the mask edge, so the mask
                       # boundary does not itself present a spurious trackable edge


# ----------------------------------------------------------------- calibration / geometry
def load_cams():
    """Load the two cameras' extrinsics/intrinsics from scene_extrinsics.npz as a list of (R, t, K, D)."""
    c = np.load(SESSION + "/scene_extrinsics.npz", allow_pickle=True)
    cams = []
    for s in (0, 1):
        Rc, _ = cv2.Rodrigues(c[f"rvec{s}"])
        cams.append((Rc, c[f"tvec{s}"].reshape(3, 1), c[f"K{s}"], c[f"D{s}"]))
    return cams


def project(local_pts, p, cam):
    """Project points from a domino's local frame into one camera's image, at domino pose `p`."""
    Rc, tc, K, D = cam
    Rd, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    rvec_c, _ = cv2.Rodrigues(Rc @ Rd)
    tvec_c = Rc @ p[3:].reshape(3, 1) + tc
    uv, _ = cv2.projectPoints(local_pts.astype(np.float32), rvec_c, tvec_c, K, D)
    return uv.reshape(-1, 2)


SHARPEN = 1.2          # unsharp-mask amount before tracking (0 disables); sharper edges help KLT lock on


def frame_data(cam, t):
    """Load and demosaic one frame once, returning a sharpened grayscale image and a blurred CIELAB image."""
    bgr = cfg.load_color(cam, t)
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    if SHARPEN > 0:
        blur = cv2.GaussianBlur(g, (0, 0), 1.0)
        g = cv2.addWeighted(g, 1 + SHARPEN, blur, -SHARPEN, 0)
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2LAB)
    return g, lab


def masked_gray(g, lab, centroid):
    """Return `g` with everything outside the given colour class (CIELAB a/b distance) suppressed to black."""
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
    """Load this trial's frame-0 corner labels per camera, from keyframes.py or legacy scene_landmarks.py."""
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
    """Assign each domino to a colour class (k-means over frame-0 CIELAB a/b) for KLT_COLOR masking."""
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


# ----------------------------------------------------------------- KLT (colour-masked path; unused
# reference implementation for KLT_COLOR — run(), the real driver, inlines its own tracking instead)
def tracking_images(cam, t, classes, centroids):
    """Return, per colour class, the image that class's corners should be tracked on this frame."""
    g, lab = frame_data(cam, t)
    if not KLT_COLOR:
        return {c: g for c in classes}
    return {c: masked_gray(g, lab, centroids[c]) for c in classes}


def track_camera(cam, pts0, idx, class_of, centroids, frames):
    """KLT-track every frame-0 corner of one camera through `frames`, returning frame -> Mx2 positions (NaN once lost)."""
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
    """Solve the closed-form (SVD) rigid rotation and translation mapping local points L onto world points Wld."""
    lc = L.mean(0); wc = Wld.mean(0)
    U, S, Vt = np.linalg.svd((L - lc).T @ (Wld - wc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, wc - R @ lc


ROBUST_FLOOR = 6.0     # millimetres: outlier residual floor (max(2.5 * median residual, this))


def kabsch_robust(L, X, iters=3):
    """Fit a rigid pose from triangulated points with iterative outlier rejection, returning (R, t, n_inliers)."""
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
    """Return whether pose `p` is within one frame's plausible reach of pose `prev` (MAX_ROT_STEP/MAX_TR_STEP)."""
    Rp, _ = cv2.Rodrigues(p[:3].reshape(3, 1)); Rq, _ = cv2.Rodrigues(prev[:3].reshape(3, 1))
    drot = np.degrees(np.linalg.norm(cv2.Rodrigues(Rp @ Rq.T)[0]))
    return drot < MAX_ROT_STEP and np.linalg.norm(p[3:] - prev[3:]) < MAX_TR_STEP


def refine_pose(p_init, obs, cams, prev):
    """Refine a domino's pose by minimizing 2D reprojection error over its visible corners, tethered weakly to `prev`."""
    def resid(p):
        r = [project(loc.reshape(1, 3), p, cams[ci]).ravel() - uv for loc, ci, uv in obs]
        if prev is not None:
            r.append(PREV_ROT_TETHER * (p[:3] - prev[:3]))
            r.append(PREV_TR_TETHER * (p[3:] - prev[3:]))
        return np.concatenate(r)
    return least_squares(resid, p_init, method="trf", loss="huber",
                         f_scale=REFINE_FSCALE, max_nfev=50).x


def pose_at(domino, t, tracks, idx_maps, tri, cams, prev):
    """Build one domino's per-camera observed-corner dict at frame t, then fit its pose (unused reference path)."""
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
    """Fit a domino's pose from whichever corners are currently visible in either camera; None if underconstrained."""
    obs = [(np.array(CORNERS[k], float), ci, pc[ci][k]) for ci in (0, 1) for k in pc[ci]]
    if len(obs) < 6:                                  # need enough reprojection constraints
        return None

    # Initial estimate: triangulation + Kabsch if the both-camera corners span 3D,
    # otherwise the previous frame's pose.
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
    """Return the magnitude of pose `p`'s rotation, in degrees."""
    R, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])))


def load_final():
    """Load the final-frame manual anchor from keyframes.py, if one was labeled; else (None, None)."""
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
    """Blend tracked poses toward the labeled final-frame anchor to correct drift, weighted by toppling progress; no-op if no anchor."""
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
            print("PF IS NONE")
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
    """Build one domino's per-camera {corner_name: position} dict from the live KLT state (lost corners omitted)."""
    pc = [{}, {}]
    for ci in (0, 1):
        for j in groups[ci][i]:
            if valid[ci][j] and np.isfinite(cur[ci][j]).all():
                pc[ci][cnames[ci][j]] = cur[ci][j]
    return pc


def reanchor(i, pose, cur, valid, groups, loc3d, cams, accepted):
    """Apply rigid-model feedback: revive lost corners and snap drifted ones onto the rigid box's prediction (RIGID_FEEDBACK only)."""
    for ci in (0, 1):
        for j in groups[ci][i]:
            proj = project(loc3d[ci][j].reshape(1, 3), pose, cams[ci]).ravel()
            if (not valid[ci][j]) or (not np.isfinite(cur[ci][j]).all()):
                cur[ci][j] = proj; valid[ci][j] = True
            elif accepted and np.linalg.norm(cur[ci][j] - proj) > REANCHOR_GATE:
                cur[ci][j] = proj


def _accept(p, i, last, started, streak, nominal):
    """Apply the base-drift, plausibility, and re-acquisition gates to a newly fitted pose, updating `last`/`started`/`streak` in place."""
    if p is not None and np.linalg.norm(p[3:] - nominal[i][3:]) < MAX_BASE_DRIFT:
        if not started[i] or plausible(p, last[i]) or streak[i] >= REACQUIRE:
            last[i] = p; started[i] = True; streak[i] = 0
            return True
        streak[i] += 1
    return False


def run():
    """Track every domino through the trial, gate/refit each pose per frame, and write poses + overlay videos."""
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
    """Write every domino's pose at every frame in the configured range to domino_poses.csv, holding the last pose across gaps."""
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
    """Render each camera's tracked overlay video: the rigid box wireframe at each frame's fitted pose."""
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
