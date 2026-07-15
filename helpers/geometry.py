"""
Shared rigid-body model of a single domino block.

This module is the one place that defines the domino's box dimensions, the
naming of its eight corners, and the edge and face topology connecting
them, so that every stage of the pipeline (camera-scene calibration in
3_solve_scene_extrinsics.py, corner tracking in 4_track_dominoes.py, and
rendering in 5_reconstruct_3d.py) works from an identical geometric model.
Centralizing the model here also keeps the stage scripts from importing
one another: each imports only the pieces of geometry it needs from this
module.

All coordinates are given in the domino's local frame before any pose is
applied: the origin sits at the centre of the domino's base, the x-axis
runs along the domino's thickness, the y-axis runs from the front face
(the face nearer the cameras at rest) to the back face, and the z-axis
points upward, out of the base. A domino's pose, as produced by the
tracker, is the rigid transform (rotation plus translation) that carries
these local coordinates into the shared chain coordinate frame described
in the lab manual: x along the chain, y across the track depth, z upward.
"""
from __future__ import annotations

import numpy as np

from .config import SPACING_MM as S, THICK_MM as T, WIDTH_MM as W, HEIGHT_MM as H

# The eight corners of the domino box in its local frame, with x confined to
# [-T/2, T/2], y to [0, W], and z to [0, H]. The ordering below is shared by
# BOX_EDGES and FACES, both of which index into this array by position:
#   0=front-bottom-left  1=front-bottom-right  2=back-bottom-right  3=back-bottom-left
#   4=front-top-left     5=front-top-right     6=back-top-right     7=back-top-left
LOCAL = np.array([
    [-T / 2, 0.0, 0.0], [T / 2, 0.0, 0.0], [T / 2, W, 0.0], [-T / 2, W, 0.0],
    [-T / 2, 0.0, H], [T / 2, 0.0, H], [T / 2, W, H], [-T / 2, W, H],
], float)

# The twelve edges of the box, each a pair of indices into LOCAL. Used to
# render wireframe overlays and to sample points along the box outline for
# the edge-based pose refinement in 3_solve_scene_extrinsics.py.
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]

# The six faces of the box, each a quadruple of indices into LOCAL in
# winding order, used to render the domino as filled polygons.
FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]

# Centre of mass in the local frame, taken as the geometric centre of the box.
COM_LOCAL = np.array([0, W / 2, H / 2], float)

# The eight box corners, named for use by the manual labeling tool
# (2_click_scene_landmarks.py) and the tracker. Naming convention: f/b for
# front/back, b/t for bottom/top, l/r for left/right, always in that order
# (for example "ftr" is the front-top-right corner). "top" and "base" name
# the centres of the top and bottom faces on the front edge; they are
# retained for compatibility with an older, pre-corner-based landmark
# format and are not produced by the current labeling tool.
CORNERS = {
    "fbl": (-T / 2, 0, 0), "fbr": (T / 2, 0, 0), "ftl": (-T / 2, 0, H), "ftr": (T / 2, 0, H),
    "bbl": (-T / 2, W, 0), "bbr": (T / 2, W, 0), "btl": (-T / 2, W, H), "btr": (T / 2, W, H),
    "top": (0, 0, H), "base": (0, 0, 0),
}


def box_corners(i):
    """Return the eight box corners of domino `i`, expressed in the chain frame.

    Equivalent to LOCAL translated by i * SPACING_MM along the chain (x)
    axis, which is the position a domino occupies when standing upright at
    its nominal, undisturbed spacing.
    """
    return LOCAL + np.array([i * S, 0.0, 0.0])


def landmark_3d(i, kind):
    """Return the chain-frame 3D position of one named corner of domino `i`.

    `kind` is a key into CORNERS, e.g. "ftr" for that domino's front-top-right
    corner. Used to convert a manually clicked, named corner into the known
    3D point it corresponds to under the nominal, undisturbed chain geometry.
    """
    dx, dy, dz = CORNERS[kind]
    return [i * S + dx, dy, dz]


def model_edge_points(N, n_per_edge=10):
    """Densely sample points along every edge of the first N dominoes, in the chain frame.

    Each of the twelve edges of each domino's box is sampled at
    `n_per_edge` evenly spaced points, including both endpoints. The
    resulting point cloud is used by 3_solve_scene_extrinsics.py to refine
    a camera pose by minimizing the distance between these projected
    points and the detected image edges, which is far more constraining
    than fitting to the box corners alone.
    """
    pts = []
    for i in range(N):
        c = box_corners(i)
        for a, b in BOX_EDGES:
            for t in np.linspace(0, 1, n_per_edge):
                pts.append((1 - t) * c[a] + t * c[b])
    return np.array(pts, np.float32)
