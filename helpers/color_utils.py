"""
Reference-colour extraction and clustering for distinguishing dominoes by colour.

Not currently imported by any pipeline script; kept as a reference implementation
for colour-based disambiguation. Approach: project each domino's known pose to
sample interior CIELAB a/b colour, then k-means cluster dominoes into colour classes.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`

import numpy as np
import cv2
from . import config as cfg

T, W, H = cfg.THICK_MM, cfg.WIDTH_MM, cfg.HEIGHT_MM
N_DOMINOES = cfg.N_DOMINOES
PIVOT_LOCAL = np.array([T / 2, W / 2, 0], np.float32)   # bottom-edge centre, the toppling pivot
_K3 = np.ones((3, 3), np.uint8)
# Interior sample points in local frame, chosen to stay clear of box edges.
_INTERIOR = np.array([[0, W * f, z] for z in np.linspace(0.25 * H, 0.75 * H, 5)
                      for f in (0.4, 0.6)], np.float32)


def lab_image(cam, frame):
    """Load one frame, correctly demosaiced, as a lightly blurred CIELAB image."""
    bgr = cfg.load_color(cam, frame)
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), (3, 3), 0)


def project_pts(local_pts, p, Rc, tc, K, D):
    """Project points from a domino's local frame into one camera's image, composing the domino pose `p` with the camera extrinsics `Rc`, `tc`."""
    Rd, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    rvec_c, _ = cv2.Rodrigues(Rc @ Rd)
    tvec_c = (Rc @ p[3:].reshape(3, 1) + tc)
    proj, _ = cv2.projectPoints(local_pts.astype(np.float32), rvec_c, tvec_c, K, D)
    return proj.reshape(-1, 2)


def color_refs(cam, Rc, tc, K, D, poses, frame):
    """Sample each domino's reference colour (median CIELAB a, b over its interior points) at the given frame."""
    lab = lab_image(cam, frame)
    Hh, Ww = lab.shape[:2]
    refs = np.zeros((N_DOMINOES, 2), np.float32)
    for i in range(N_DOMINOES):
        uv = project_pts(_INTERIOR, poses[i], Rc, tc, K, D)
        u = np.clip(uv[:, 0], 0, Ww - 1).astype(int)
        v = np.clip(uv[:, 1], 0, Hh - 1).astype(int)
        refs[i] = np.median(lab[v, u][:, 1:3], axis=0)
    return refs


def assign_classes(refs, n_classes):
    """Cluster per-domino reference colours into `n_classes` colour classes with k-means; returns labels and centroids."""
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, cen = cv2.kmeans(refs.astype(np.float32), n_classes, None, crit, 8,
                             cv2.KMEANS_PP_CENTERS)
    return lbl.ravel(), cen


def class_centroids(refs, class_of, n_classes):
    """Recompute each colour class's centroid for one camera's reference colours, given a fixed class assignment."""
    return np.array([refs[class_of == c].mean(0) if (class_of == c).any() else [128, 128]
                     for c in range(n_classes)], np.float32)
