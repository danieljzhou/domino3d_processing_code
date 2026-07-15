"""
Reference-colour extraction and clustering for distinguishing dominoes by colour.

This module is not imported by any script currently in the pipeline. It
was written to support an earlier tracking prototype that identified each
domino by its colour class rather than by its clicked corner labels, and
is retained here as a reference implementation in case a future revision
of the tracker needs to reintroduce colour-based disambiguation, for
example when dominoes are cycled through a small palette of colours so
that adjacent blocks are never the same colour.

The approach: given a known 6-DOF pose for each domino, project a small
cluster of interior 3D points (away from the box edges, where blur and
occlusion make sampling unreliable) into the camera image, read off the
CIELAB a/b chromaticity at each projected pixel, and take the per-domino
median as that domino's reference colour. The reference colours for all
dominoes are then grouped into a fixed number of colour classes with
k-means, and the class assigned to each domino can be used to mask or
verify tracking under that colour elsewhere in the pipeline.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`; see 1_calibrate_intrinsics.py for why

import numpy as np
import cv2
from . import config as cfg

T, W, H = cfg.THICK_MM, cfg.WIDTH_MM, cfg.HEIGHT_MM
N_DOMINOES = cfg.N_DOMINOES
PIVOT_LOCAL = np.array([T / 2, W / 2, 0], np.float32)   # bottom-edge centre, the domino's toppling pivot (fall direction +x, z=0)
_K3 = np.ones((3, 3), np.uint8)
# Interior sample points, in the domino's local frame: two columns (40% and
# 60% of the way from front to back face) at five heights spanning the
# middle half of the domino, chosen to stay well clear of the box edges.
_INTERIOR = np.array([[0, W * f, z] for z in np.linspace(0.25 * H, 0.75 * H, 5)
                      for f in (0.4, 0.6)], np.float32)


def lab_image(cam, frame):
    """Load one frame, correctly demosaiced, as a lightly blurred CIELAB image.

    The Gaussian blur suppresses sensor noise and demosaicing artefacts
    before colour is sampled at individual pixels.
    """
    bgr = cfg.load_color(cam, frame)
    return cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB), (3, 3), 0)


def project_pts(local_pts, p, Rc, tc, K, D):
    """Project points given in a domino's local frame into one camera's image.

    `p` is the domino's own 6-DOF pose (rotation vector followed by
    translation) in the chain frame; `Rc`, `tc` are that camera's
    extrinsic rotation and translation, and `K`, `D` its intrinsics and
    distortion coefficients. The two poses are composed before projecting,
    so this function takes a point directly from domino-local coordinates
    to image pixels in one call.
    """
    Rd, _ = cv2.Rodrigues(p[:3].reshape(3, 1))
    rvec_c, _ = cv2.Rodrigues(Rc @ Rd)
    tvec_c = (Rc @ p[3:].reshape(3, 1) + tc)
    proj, _ = cv2.projectPoints(local_pts.astype(np.float32), rvec_c, tvec_c, K, D)
    return proj.reshape(-1, 2)


def color_refs(cam, Rc, tc, K, D, poses, frame):
    """Sample each domino's reference colour (CIELAB a, b) at the given frame.

    For every domino, the interior sample points defined by _INTERIOR are
    projected into the image using its known pose, and the median a/b
    value across those projected pixels is taken as that domino's
    reference colour. The median is used, rather than the mean, so that a
    small number of samples falling on a neighbouring domino or the rail
    do not bias the result.
    """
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
    """Cluster per-domino reference colours into `n_classes` colour classes with k-means.

    Returns the class label assigned to each domino and the resulting
    cluster centroids, both in CIELAB a/b space.
    """
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, lbl, cen = cv2.kmeans(refs.astype(np.float32), n_classes, None, crit, 8,
                             cv2.KMEANS_PP_CENTERS)
    return lbl.ravel(), cen


def class_centroids(refs, class_of, n_classes):
    """Recompute each colour class's centroid for one camera's reference colours.

    Unlike assign_classes(), the class assignment `class_of` is fixed
    (typically the assignment already determined from a different camera
    or a different frame) and only the centroid of each class is
    recomputed here. A class with no members in `refs` is given the
    neutral placeholder centroid (128, 128).
    """
    return np.array([refs[class_of == c].mean(0) if (class_of == c).any() else [128, 128]
                     for c in range(n_classes)], np.float32)
