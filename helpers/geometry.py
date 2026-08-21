"""
Shared rigid-body model of a single domino block.

Defines the domino's box dimensions, corner naming, and edge/face topology,
used by all pipeline stages so they share one geometric model. Local-frame
coordinates: origin at base centre, x along thickness, y from front to back
face, z upward. A domino's pose carries these local coordinates into the
shared chain frame (x along chain, y across track depth, z upward).
"""
from __future__ import annotations

import numpy as np

from .config import SPACING_MM as S, THICK_MM as T, WIDTH_MM as W, HEIGHT_MM as H

# Eight box corners in local frame; BOX_EDGES/FACES index into this array by position:
#   0=front-bottom-left  1=front-bottom-right  2=back-bottom-right  3=back-bottom-left
#   4=front-top-left     5=front-top-right     6=back-top-right     7=back-top-left
LOCAL = np.array([
    [-T / 2, 0.0, 0.0], [T / 2, 0.0, 0.0], [T / 2, W, 0.0], [-T / 2, W, 0.0],
    [-T / 2, 0.0, H], [T / 2, 0.0, H], [T / 2, W, H], [-T / 2, W, H],
], float)

# Twelve box edges, each a pair of indices into LOCAL; used for wireframe overlays
# and edge-based pose refinement.
BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]

# Six faces of the box, each a quadruple of indices into LOCAL in winding order.
FACES = [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]

# Centre of mass in the local frame.
COM_LOCAL = np.array([0, W / 2, H / 2], float)

# Named box corners for the manual labeling tool and the tracker. Naming: f/b
# front/back, b/t bottom/top, l/r left/right (e.g. "ftr" = front-top-right).
# "top"/"base" are legacy names kept for compatibility with older data.
CORNERS = {
    "fbl": (-T / 2, 0, 0), "fbr": (T / 2, 0, 0), "ftl": (-T / 2, 0, H), "ftr": (T / 2, 0, H),
    "bbl": (-T / 2, W, 0), "bbr": (T / 2, W, 0), "btl": (-T / 2, W, H), "btr": (T / 2, W, H),
    "top": (0, 0, H), "base": (0, 0, 0),
}


def box_corners(i):
    """Return the eight box corners of domino `i` at its nominal position, expressed in the chain frame."""
    return LOCAL + np.array([i * S, 0.0, 0.0])


def landmark_3d(i, kind):
    """Return the chain-frame 3D position of one named corner (`kind`, a key into CORNERS) of domino `i`."""
    dx, dy, dz = CORNERS[kind]
    return [i * S + dx, dy, dz]


def model_edge_points(N, n_per_edge=10):
    """Densely sample points along every edge of the first N dominoes, in the chain frame."""
    pts = []
    for i in range(N):
        c = box_corners(i)
        for a, b in BOX_EDGES:
            for t in np.linspace(0, 1, n_per_edge):
                pts.append((1 - t) * c[a] + t * c[b])
    return np.array(pts, np.float32)
