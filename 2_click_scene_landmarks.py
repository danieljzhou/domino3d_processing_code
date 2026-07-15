"""
Stage 2 - Frame-zero corner labeler.

This is the first of the two manual steps in the pipeline. At frame 0,
before any domino has moved, every domino's six visible box corners are
clicked by hand in both camera views. This is a one-time step per trial.
4_track_dominoes.py then follows these corners forward through every
subsequent frame with optical flow and fits each domino's 6-DOF pose
directly, with no further manual labeling required. Both cameras must be
labeled, since a single camera view cannot constrain a 3D pose by itself.

Corner naming and order:
    Each domino has six corners visible from the front at rest: the
    front-bottom-right, front-bottom-left, front-top-right, front-top-left,
    back-top-right, and back-top-left corners (the two back-bottom corners
    are never visible from this side and are not clicked). Click them for
    the currently selected domino in exactly this order, moving right to
    left within each pair:

        FBR  FBL  FTR  FTL  BTR  BTL

    If a corner is not visible for a given domino, most commonly a back
    corner on a domino partly hidden by its neighbor, press 'k' to skip
    it rather than clicking an approximate position.

Workflow:
    The tool opens on frame 0, camera 0, domino 0. Click all six corners
    of the current domino, then press SPACE to commit them; committing
    automatically advances to the next domino, so labeling one camera is
    simply "click six corners, press SPACE, repeat" for every domino in
    the chain. Once camera 0 is fully labeled, press 'c' to switch to
    camera 1, which also resets the current domino back to 0 so the same
    sweep can be repeated there.

    The displayed image is magnified by a factor of ZOOM (see below), and
    the visible window pans automatically: moving the cursor near any
    edge of the window scrolls the view in that direction, so a corner
    can be clicked precisely without first having to position the window
    by hand.

Keyboard controls:
    SPACE   commit the six clicks made for the current domino, then
            advance to the next domino
    c       switch cameras (also resets the current domino to 0)
    w / q   move to the next / previous domino manually, without
            committing (used to revisit a domino out of sequence)
    k       skip the next corner in the click order, leaving it
            unlabeled, for a corner this domino does not show
    z       undo the most recent click, before it has been committed
    u       remove every already-committed label for the current
            domino, camera, and frame (used to redo a mislabeled domino)
    b       undo the entire most recent SPACE commit
    n / p   step the displayed frame forward / backward by `step`
            frames (rarely needed; provided for spot-checking)
    d / a   step the displayed frame forward / backward by one frame
    x       stop labeling, save every committed label, and exit

Adding a final-frame anchor:
    This tool can also label a later, settled frame, once the chain has
    finished toppling and come to rest. Run it a second time with that
    frame number as an argument, for example:

        python 2_click_scene_landmarks.py --dataset datasets/<trial> 1150

    and label each domino's corners that remain visible in that final
    pose. 4_track_dominoes.py then uses these labels as an endpoint
    constraint: because optical-flow tracking accumulates drift over a
    long fall, this lets the tracker correct that drift so that every
    domino's tracked trajectory ends at its actual labeled pose, rather
    than wherever accumulated error happened to leave it. New labels are
    always appended to the existing keyframes.py, so labeling a final
    frame does not erase the frame-0 labels already recorded there.

Usage:
    python 2_click_scene_landmarks.py --dataset datasets/<trial>            (frame 0)
    python 2_click_scene_landmarks.py --dataset datasets/<trial> 1150       (a settled final frame)

Writes <session>/keyframes.py, which is read by 4_track_dominoes.py and
3_solve_scene_extrinsics.py.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`; see 1_calibrate_intrinsics.py for why

import sys
import importlib.util
import numpy as np
import cv2
from helpers import config as cfg
from helpers.script_args import apply_dataset_arg

apply_dataset_arg(cfg)

CAMS = list(cfg.cams())
N = cfg.N_DOMINOES
ZOOM = 5                      # factor by which the raw frame is enlarged for display, so that
                              # individual pixels, and thus individual corners, can be clicked precisely
DISP_W, DISP_H = 1280, 760   # on-screen viewport size; since the magnified image is larger than
                              # this, the view pans within it (see PAN_MARGIN and PAN_STEP below)
PAN_MARGIN = 70               # distance, in screen pixels, from a window edge within which the
                              # cursor triggers automatic scrolling
PAN_STEP = 35                 # scroll speed, in magnified-image pixels per displayed frame, while
                              # the cursor sits inside the pan margin
OUT = cfg.session_dir() + "/keyframes.py"
# The six corners of a domino visible at rest, in click order; see the module docstring for what
# each name means. These names match the CORNERS dictionary in helpers/geometry.py.
CORNER_ORDER = ["fbr", "fbl", "ftr", "ftl", "btr", "btl"]
# A distinct highlight colour (BGR) for each corner name, used both for the marker drawn at each
# click and for its on-screen label, so a partially labeled domino can be read at a glance.
CCOL = {"fbr": (0, 128, 255), "fbl": (0, 0, 255), "ftr": (0, 255, 255),
        "ftl": (0, 255, 0), "btr": (255, 255, 0), "btl": (255, 0, 255)}
_cache = {}   # (camera_index, frame) -> already-prepared display image, to avoid repeatedly
              # reloading and resizing a frame that is being revisited


def frame_img(cam_idx, frame):
    """Return the magnified, contrast-normalized display image for one (camera, frame) pair.

    Contrast is stretched to the full 0-255 range, since the raw frames
    are comparatively dim, and the image is enlarged by ZOOM with
    nearest-neighbour interpolation so that individual corners remain
    distinguishable when clicked. Results are cached, since the same
    frame is typically revisited while labeling every domino in it.
    """
    key = (cam_idx, frame)
    if key not in _cache:
        img = cfg.load_color(CAMS[cam_idx], frame)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _cache[key] = cv2.resize(img, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    return _cache[key]


def _load_existing():
    """Load any keyframes.py already written for this trial, so new labels are appended.

    This allows the tool to be run a second time, for example to add a
    final-frame anchor (see the module docstring) once frame-zero
    labeling is already complete, without losing the labels already
    recorded. Returns an empty list if no keyframes.py exists yet, or if
    the existing file cannot be parsed.
    """
    import os
    if not os.path.exists(OUT):
        return []
    try:
        spec = importlib.util.spec_from_file_location("kf", OUT)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        rows = [tuple(r) for r in m.KEYFRAMES]
        print(f"[clicker] loaded {len(rows)} existing labels at frames {sorted(set(r[0] for r in rows))}")
        return rows
    except Exception as e:
        print(f"[clicker] could not load existing {OUT}: {e}")
        return []


def main(start=0, step=40):
    """Run the interactive frame-labeling tool.

    `start` is the frame the tool opens on: 0 for the standard frame-zero
    pass, or a later, settled frame number when adding a final-frame
    anchor. `step` only controls how far the 'n'/'p' keys jump; corner
    labeling always applies to whichever single frame is on screen.
    """
    # cam: 0 or 1, indexing CAMS; frame: the frame currently on screen; dom: the domino
    # currently selected; ci: index into CORNER_ORDER of the next corner to be clicked
    st = {"cam": 0, "frame": start, "dom": 0, "ci": 0}
    clicks = []                    # uncommitted clicks for the current domino: (corner, u, v) in full-image coordinates
    keyframes = _load_existing()   # every committed label this session: (frame, domino, camera_label, corner, u, v)
    commits = []                   # stack of committed batches, most recent last, so 'b' undoes exactly the last SPACE
    view = {"ox": 0, "oy": 0, "mx": DISP_W // 2, "my": DISP_H // 2}
    # ox, oy: top-left corner of the visible viewport within the magnified image;
    # mx, my: the most recent cursor position, used to decide whether to pan

    def on_mouse(ev, x, y, flags, _):
        """Record a left-click as the next corner in CORNER_ORDER, in full-image coordinates."""
        view["mx"], view["my"] = x, y
        if ev == cv2.EVENT_LBUTTONDOWN and st["ci"] < len(CORNER_ORDER):
            clicks.append((CORNER_ORDER[st["ci"]], (view["ox"] + x) / ZOOM,
                           (view["oy"] + y) / ZOOM))   # window -> zoomed -> full-image coords
            st["ci"] += 1

    win = "grid keyframe labeller"
    cv2.namedWindow(win); cv2.setMouseCallback(win, on_mouse)
    print(__doc__)
    print(f"[grid] start={start} step={step}")
    while True:
        cl = CAMS[st["cam"]][0]
        on_grid = (st["frame"] - start) % step == 0
        Z = frame_img(st["cam"], st["frame"])
        zh, zw = Z.shape[:2]
        # edge-scroll the viewport while the cursor sits in a margin
        if view["mx"] < PAN_MARGIN: view["ox"] -= PAN_STEP
        elif view["mx"] > DISP_W - PAN_MARGIN: view["ox"] += PAN_STEP
        if view["my"] < PAN_MARGIN: view["oy"] -= PAN_STEP
        elif view["my"] > DISP_H - PAN_MARGIN: view["oy"] += PAN_STEP
        view["ox"] = int(np.clip(view["ox"], 0, max(0, zw - DISP_W)))
        view["oy"] = int(np.clip(view["oy"], 0, max(0, zh - DISP_H)))
        ox, oy = view["ox"], view["oy"]
        vis = Z[oy:oy + DISP_H, ox:ox + DISP_W].copy()
        # Draw a marker for every corner already committed at this exact camera and frame
        # (in grey for a different domino than the one currently selected, in its own colour
        # for the current one), so earlier labeling work stays visible while a later domino
        # is being labeled.
        doms_here = set()
        for fr, dom, camlabel, corner, u, v in keyframes:
            if fr == st["frame"] and camlabel == cl:
                doms_here.add(dom)
                col = CCOL[corner] if dom == st["dom"] else (120, 120, 120)
                cv2.circle(vis, (int(u * ZOOM) - ox, int(v * ZOOM) - oy), 4, col, 1)
        for corner, u, v in clicks:
            cv2.circle(vis, (int(u * ZOOM) - ox, int(v * ZOOM) - oy), 4, CCOL[corner], -1)
            cv2.putText(vis, corner, (int(u * ZOOM) - ox + 5, int(v * ZOOM) - oy),
                        cv2.FONT_HERSHEY_PLAIN, 1, CCOL[corner], 1)
        nxt = CORNER_ORDER[st["ci"]].upper() if st["ci"] < len(CORNER_ORDER) else "SPACE=commit"
        gtag = f"GRID#{(st['frame'] - start)//step}" if on_grid else "off-grid"
        hud = (f"{cl}  f{st['frame']} [{gtag}]  dom {st['dom']}  -> {nxt}   "
               f"committed@frame: {sorted(doms_here)}  (total {len(keyframes)})")
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (0, 0, 0), -1)
        c_hud = (0, 255, 0) if on_grid else (0, 165, 255)
        cv2.putText(vis, hud, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c_hud, 1)
        cv2.imshow(win, vis)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("n"): st["frame"] += step; st["dom"] = 0; st["ci"] = 0; clicks.clear()
        elif k == ord("p"): st["frame"] = max(0, st["frame"] - step); st["dom"] = 0; st["ci"] = 0; clicks.clear()
        elif k == ord("d"): st["frame"] += 1; st["ci"] = 0; clicks.clear()
        elif k == ord("a"): st["frame"] = max(0, st["frame"] - 1); st["ci"] = 0; clicks.clear()
        elif k == ord("w"): st["dom"] = min(N - 1, st["dom"] + 1); st["ci"] = 0; clicks.clear()
        elif k == ord("q"): st["dom"] = max(0, st["dom"] - 1); st["ci"] = 0; clicks.clear()
        elif k == ord("c"): st["cam"] ^= 1; st["dom"] = 0; st["ci"] = 0; clicks.clear()
        elif k == ord("k"): st["ci"] = min(st["ci"] + 1, len(CORNER_ORDER))
        elif k == ord("z") and clicks: clicks.pop(); st["ci"] = max(0, st["ci"] - 1)
        elif k == ord("u"):    # remove every committed label for this domino, camera, and frame
            drop = lambda r: r[0] == st["frame"] and r[1] == st["dom"] and r[2] == cl
            before = len(keyframes)
            keyframes[:] = [r for r in keyframes if not drop(r)]
            for batch in commits:           # keep the undo stack consistent with the removal
                batch[:] = [r for r in batch if not drop(r)]
            commits[:] = [b for b in commits if b]
            print(f"removed {before - len(keyframes)} labels for dom {st['dom']} @ f{st['frame']} ({cl})")
        elif k == ord("b"):    # undo the entire most recent SPACE commit
            if commits:
                batch = commits.pop()
                for r in batch:
                    if r in keyframes:
                        keyframes.remove(r)
                if batch:
                    f0, d0, c0 = batch[0][0], batch[0][1], batch[0][2]
                    st["frame"], st["dom"] = f0, d0
                    st["cam"] = 0 if c0 == CAMS[0][0] else 1
                    st["ci"] = 0; clicks.clear()
                print(f"undid last save ({len(batch)} corners: dom {batch[0][1]} @ f{batch[0][0]} "
                      f"{batch[0][2]}); total {len(keyframes)}")
            else:
                print("nothing to undo")
        elif k == 32:      # SPACE: commit the current clicks as labels for this domino
            batch = [(st["frame"], st["dom"], cl, corner, round(u, 1), round(v, 1))
                     for corner, u, v in clicks]
            keyframes.extend(batch)
            if batch:
                commits.append(batch)
            print(f"committed {len(clicks)} corners: dom {st['dom']} @ f{st['frame']} ({cl})")
            clicks.clear(); st["ci"] = 0
            if batch:                                   # auto-advance to the next domino
                st["dom"] = min(N - 1, st["dom"] + 1)
        elif k == ord("x"):
            break
    cv2.destroyAllWindows()
    keyframes.sort(key=lambda r: (r[1], r[0], r[2]))
    with open(OUT, "w") as f:
        f.write("# Corner labels for this trial: (frame, domino, camera, corner, u, v).\n")
        f.write("# Written by 2_click_scene_landmarks.py; read by 3_solve_scene_extrinsics.py\n")
        f.write("# and 4_track_dominoes.py. Do not edit by hand unless correcting a single value.\n")
        f.write(f"# start={start} step={step}\n")
        f.write("KEYFRAMES = [\n")
        for row in keyframes:
            f.write(f"    {row!r},\n")
        f.write("]\n")
    print(f"saved {len(keyframes)} corner labels -> {OUT}")


if __name__ == "__main__":
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    main(start, step)
