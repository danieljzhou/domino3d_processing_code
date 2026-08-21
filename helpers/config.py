"""
Dataset configuration for the domino 3D reconstruction pipeline.

Each stage script is parameterized by a --dataset folder containing a
dataset.yaml (raw-frame location, camera serials, domino geometry, frame
range, intrinsics path). set_dataset() loads that file and exposes its
contents as module-level constants (DATA_ROOT, ACTIVE, SPACING_MM, N_DOMINOES, etc.).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent.parent   # project root (this file lives in helpers/)
DEFAULT_DATA_ROOT = Path("./domino/DCE_2026/data")
DEFAULT_DATASET = ROOT / "datasets" / "2026-06-11_13-31-54"


def _parse_scalar(value):
    """Convert a raw YAML scalar (as text) to its Python type (string, bool, int, or float)."""
    value = value.strip()
    if not value:
        return ""
    if value[0] in "\"'" or value[0] == "[":
        try:
            return ast.literal_eval(value)
        except Exception:
            return value.strip("\"'")
    if value.lower() in {"true", "false"}:
        return value.lower() == "true"
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _read_simple_yaml(path):
    """Parse a dataset.yaml file into a nested dict; uses PyYAML if installed, else a minimal fallback parser."""
    try:
        import yaml
        with open(path, "r") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        pass

    root = {}
    stack = [(0, root)]
    with open(path, "r") as f:
        for raw in f:
            line = raw.split("#", 1)[0].rstrip()
            if not line.strip():
                continue
            indent = len(line) - len(line.lstrip(" "))
            key, _, value = line.strip().partition(":")
            while stack and indent < stack[-1][0]:
                stack.pop()
            parent = stack[-1][1]
            if value.strip():
                parent[key] = _parse_scalar(value)
            else:
                child = {}
                parent[key] = child
                stack.append((indent + 2, child))
    return root


def _dataset_yaml(dataset):
    """Resolve a --dataset argument (the yaml file or its containing folder) to the dataset.yaml path."""
    path = Path(dataset).expanduser()
    if path.is_file():
        return path.resolve()
    return (path / "dataset.yaml").resolve()


def load_dataset(dataset=None):
    """Load one trial's dataset.yaml (or DOMINO_DATASET/DEFAULT_DATASET) and return (data, dataset_dir, name, data_root, raw_dir, intrinsics)."""
    dataset = dataset or os.environ.get("DOMINO_DATASET") or DEFAULT_DATASET
    yaml_path = _dataset_yaml(dataset)
    if not yaml_path.exists():
        raise FileNotFoundError(f"dataset config not found: {yaml_path}")
    data = _read_simple_yaml(yaml_path)
    dataset_dir = yaml_path.parent
    name = str(data.get("name") or dataset_dir.name)
    data_root = Path(data.get("data_root") or DEFAULT_DATA_ROOT).expanduser()
    raw_dir = Path(data.get("raw_dir", "raw"))
    if not raw_dir.is_absolute():
        raw_dir = data_root / name / raw_dir
    intrinsics = Path(data.get("calibration", {}).get("intrinsics_file", data_root / "calib" / "stereo_calibration.npz"))
    if not intrinsics.is_absolute():
        intrinsics = (dataset_dir / intrinsics).resolve()
    return data, dataset_dir, name, data_root, raw_dir, intrinsics


def set_dataset(dataset=None):
    """Load a dataset and publish its fields as module-level constants; called once at import time with no args."""
    global DATASET_CONFIG, DATASET_DIR, DATA_ROOT, ACTIVE, RAW_DIR, INTRINSICS_NPZ
    global DATASETS, BAYER, CHESSBOARD, SQUARE_MM, SPACING_MM, THICK_MM, WIDTH_MM
    global HEIGHT_MM, N_DOMINOES, MASS_G, N_COLOR_CLASSES, FRAME_LO, FRAME_HI
    global FRAME_STEP, WRITE_VIDEO

    data, dataset_dir, name, data_root, raw_dir, intrinsics = load_dataset(dataset)
    domino = data.get("domino", {})
    frame_range = data.get("frame_range", {})
    calibration = data.get("calibration", {})

    DATASET_CONFIG = data
    DATASET_DIR = str(dataset_dir)
    DATA_ROOT = str(data_root)
    ACTIVE = name
    RAW_DIR = str(raw_dir)
    INTRINSICS_NPZ = str(intrinsics)
    BAYER = str(data.get("bayer", "RGGB"))
    CHESSBOARD = tuple(calibration.get("chessboard_inner_corners", [7, 4]))
    SQUARE_MM = float(calibration.get("square_mm", 20.0))
    SPACING_MM = float(data.get("spacing_mm", 30.0))
    THICK_MM = float(domino.get("thickness_mm", 7.5))
    WIDTH_MM = float(domino.get("width_mm", 24.0))
    HEIGHT_MM = float(domino.get("height_mm", 48.0))
    N_DOMINOES = int(data.get("n_dominoes", 10))
    MASS_G = data.get("mass_g")
    N_COLOR_CLASSES = int(data.get("n_color_classes", data.get("ncolors", 3)))
    FRAME_LO = int(frame_range.get("start", 0))
    FRAME_HI = int(frame_range.get("end", 1200))
    FRAME_STEP = int(frame_range.get("step", 1))
    WRITE_VIDEO = bool(data.get("write_video", True))
    DATASETS = {
        ACTIVE: {
            "cam0": str(data["cam0_serial"]),
            "cam1": str(data["cam1_serial"]),
            "ncolors": N_COLOR_CLASSES,
            "ndom": N_DOMINOES,
            "spacing": SPACING_MM,
        }
    }
    return DATASET_CONFIG


# Leftover tuning params from earlier tracking prototypes, superseded by the
# KLT-based tracker in 4_track_dominoes.py. Unused; safe to delete.
CHAMFER_CAP = 20.0
W_PIVOT = 5.0
W_ROT_TEMP = 50.0
W_TR_TEMP = 2.0
USE_OWNERSHIP = True
USE_COLOR = True
COLOR_THRESH = 28.0
COLOR_K = 10
COLOR_TRACK = True
TRACK_CLASSES = None
COLOR_MASK_THRESH = 32.0
COLOR_MIN_L = 28
REGION_FIT = True
REGION_W = 0.30
VEL_ALPHA = 0.85
RUN_INTRINSICS = False
RUN_EXTRINSICS = True
RUN_TRACKING = True


def session_dir(name=None):
    """Return the trial's session directory (parent of its raw-frame folder), where all pipeline outputs are written."""
    if name is not None and name != ACTIVE:
        return os.path.join(DATA_ROOT, name)
    return os.path.dirname(RAW_DIR)


def cams(name=None):
    """Return the two camera identifiers as (("cam0", serial0), ("cam1", serial1))."""
    cfg = DATASETS[name or ACTIVE]
    return ("cam0", cfg["cam0"]), ("cam1", cfg["cam1"])


def n_colors(name=None):
    """Return the number of color classes used to distinguish neighboring dominoes."""
    return DATASETS[name or ACTIVE].get("ncolors", 3)


def intrinsics_by_serial():
    """Load the intrinsic calibration file; return {serial: (K, D)} for each camera."""
    c = np.load(INTRINSICS_NPZ, allow_pickle=True)
    s0 = str(c["serial0"]) if "serial0" in c else "22045455"
    s1 = str(c["serial1"]) if "serial1" in c else "23186676"
    return {s0: (c["K0"], c["D0"]), s1: (c["K1"], c["D1"])}


def bayer_code():
    """Return the OpenCV Bayer-to-BGR demosaicing code for this dataset's sensor layout."""
    import cv2
    return {"RGGB": cv2.COLOR_BayerRG2BGR, "BGGR": cv2.COLOR_BayerBG2BGR,
            "GRBG": cv2.COLOR_BayerGR2BGR, "GBRG": cv2.COLOR_BayerGB2BGR}[BAYER]


def raw_frame_path(cam, frame):
    """Return the file path of one camera's raw frame for the current trial."""
    lbl, serial = cam
    return f"{RAW_DIR}/{lbl}_{serial}_frame_{frame:06d}.npy"


def load_color(cam, frame, name=None):
    """Load one raw frame and demosaic it into a BGR color image."""
    import cv2
    raw = np.load(raw_frame_path(cam, frame))
    return cv2.cvtColor(raw, bayer_code())


def load_gray(cam, frame, name=None):
    """Load one raw frame as an 8-bit grayscale array, without demosaicing."""
    return np.load(raw_frame_path(cam, frame)).astype(np.uint8)


set_dataset()
