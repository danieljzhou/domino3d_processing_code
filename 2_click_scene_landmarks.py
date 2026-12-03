"""
Stage 2 - Frame-zero corner labeler.

Manual step: click each domino's six visible box corners by hand in both camera
views at frame 0. 4_track_dominoes.py then tracks these corners forward with
optical flow. Can also be re-run on a later, settled frame to add an endpoint
anchor that lets the tracker correct for drift.

Corner order (click in this order, right to left within each pair):
    FBR  FBL  FTR  FTL  BTR  BTL
Press 'k' to skip a corner not visible on a given domino.

Keyboard controls:
    SPACE   commit clicks for the current domino, advance to the next
    c       switch cameras (resets current domino to 0)
    w / q   next / previous domino, without committing
    k       skip the next corner in click order
    z       undo the most recent uncommitted click
    u       remove all committed labels for the current domino/camera/frame
    b       undo the entire most recent SPACE commit
    n / p   step frame forward / backward by `step` frames
    d / a   step frame forward / backward by one frame
    x       save and exit

Usage:
    python 2_click_scene_landmarks.py --dataset datasets/<trial>            (frame 0)
    python 2_click_scene_landmarks.py --dataset datasets/<trial> 1150       (a settled final frame)

Writes <session>/keyframes.py, read by 4_track_dominoes.py and 3_solve_scene_extrinsics.py.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`

import sys
import importlib.util
import numpy as np
import cv2
from helpers import config as cfg
from helpers.script_args import apply_dataset_arg

apply_dataset_arg(cfg)

CAMS = list(cfg.cams())
N = cfg.N_DOMINOES
ZOOM = 10                      # display magnification factor, for precise clicking
DISP_W, DISP_H = 1280, 760   # on-screen viewport size (view pans within the magnified image)
PAN_MARGIN = 70               # screen-pixel distance from window edge that triggers auto-scroll
PAN_STEP = 35                 # scroll speed in magnified-image pixels per frame
OUT = cfg.session_dir() + "/keyframes.py"
# Six corners of a domino visible at rest, in click order. Matches CORNERS in helpers/geometry.py.
CORNER_ORDER = ["fbr", "fbl", "ftr", "ftl", "btr", "btl"]
# Highlight colour (BGR) per corner name, for click markers and labels.
CCOL = {"fbr": (0, 128, 255), "fbl": (0, 0, 255), "ftr": (0, 255, 255),
        "ftl": (0, 255, 0), "btr": (255, 255, 0), "btl": (255, 0, 255)}
_cache = {}   # (camera_index, frame) -> prepared display image


def frame_img(cam_idx, frame):
    """Return the magnified, contrast-normalized display image for one (camera, frame) pair (cached)."""
    key = (cam_idx, frame)
    if key not in _cache:
        img = cfg.load_color(CAMS[cam_idx], frame)
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        _cache[key] = cv2.resize(img, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_NEAREST)
    return _cache[key]


def _load_existing():
    """Load any keyframes.py already written for this trial, so new labels are appended; [] if none/unparsable."""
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
    """Run the interactive frame-labeling tool, starting at frame `start` with frame-step `step`."""
    # cam: 0/1 index into CAMS; frame: frame on screen; dom: selected domino;
    # ci: index into CORNER_ORDER of the next corner to click
    st = {"cam": 0, "frame": start, "dom": 0, "ci": 0}
    clicks = []                    # uncommitted clicks for current domino: (corner, u, v) in full-image coords
    keyframes = _load_existing()   # committed labels this session: (frame, domino, camera_label, corner, u, v)
    commits = []                   # stack of committed batches, most recent last (for 'b' undo)
    view = {"ox": 0, "oy": 0, "mx": DISP_W // 2, "my": DISP_H // 2}
    # ox, oy: viewport top-left within the magnified image; mx, my: cursor position (for panning)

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
        # edge-scroll viewport while cursor sits in the pan margin
        if view["mx"] < PAN_MARGIN: view["ox"] -= PAN_STEP
        elif view["mx"] > DISP_W - PAN_MARGIN: view["ox"] += PAN_STEP
        if view["my"] < PAN_MARGIN: view["oy"] -= PAN_STEP
        elif view["my"] > DISP_H - PAN_MARGIN: view["oy"] += PAN_STEP
        view["ox"] = int(np.clip(view["ox"], 0, max(0, zw - DISP_W)))
        view["oy"] = int(np.clip(view["oy"], 0, max(0, zh - DISP_H)))
        ox, oy = view["ox"], view["oy"]
        vis = Z[oy:oy + DISP_H, ox:ox + DISP_W].copy()
        # Mark corners already committed for this camera/frame (grey for other dominoes,
        # coloured for the currently selected one).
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
        elif k == ord("u"):    # remove committed labels for this domino/camera/frame
            drop = lambda r: r[0] == st["frame"] and r[1] == st["dom"] and r[2] == cl
            before = len(keyframes)
            keyframes[:] = [r for r in keyframes if not drop(r)]
            for batch in commits:           # keep undo stack consistent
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
        f.write("# Written by 2_click_scene_landmarks.py; read by 3_solve_scene_extrinsics.py and 4_track_dominoes.py.\n")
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
