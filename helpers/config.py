"""
Dataset configuration for the domino 3D reconstruction pipeline.

Every stage script in this pipeline is parameterized by a single dataset
folder, identified by a dataset.yaml file. That file records everything
specific to one experimental trial: the location of the raw frames, the
camera serial numbers, the domino geometry, the frame range to be
processed, and the path to the intrinsic calibration file. A stage script
is invoked as, for example,

    python 4_track_dominoes.py --dataset datasets/2026-06-11_13-31-54

which loads the corresponding datasets/2026-06-11_13-31-54/dataset.yaml
and exposes its contents as the module-level constants defined in
set_dataset() below, such as DATA_ROOT, ACTIVE, SPACING_MM, and
N_DOMINOES. Because every stage reads its configuration through this
module, processing a new trial never requires editing the Python source;
only the dataset folder changes.
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent.parent   # the v3_student project root; this file lives one level below, in helpers/
DEFAULT_DATA_ROOT = Path("/Users/aiqizhang/Desktop/Summer_2026/domino/DCE_2026/data")
DEFAULT_DATASET = ROOT / "datasets" / "2026-06-11_13-31-54"


def _parse_scalar(value):
    """Convert a single raw YAML scalar (as text) to the corresponding Python type.

    Tried in order: a quoted string or bracketed list, evaluated with
    ast.literal_eval; a boolean literal ("true"/"false", case-insensitive);
    an integer; a float. Anything that matches none of these is returned as
    a plain string. This function is reached only by the fallback parser in
    _read_simple_yaml() below, and never when PyYAML is installed.
    """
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
    """Parse a dataset.yaml file into a nested dictionary.

    If the PyYAML package is installed, it is used directly and the parser
    below is never reached. This fallback exists so that the pipeline has
    no hard dependency on PyYAML: it supports exactly the subset of YAML
    used by this project's dataset files, namely flat key: value pairs and
    one level of nested mapping (a key: line with no value, followed by
    further-indented lines belonging to it). It does not support list
    syntax, multi-line strings, or anchors, and dataset.yaml files should
    be written accordingly if PyYAML is not available in the environment.
    """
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
    """Resolve a --dataset argument to the path of its dataset.yaml file.

    Accepts either the dataset.yaml file itself or the dataset folder that
    contains it.
    """
    path = Path(dataset).expanduser()
    if path.is_file():
        return path.resolve()
    return (path / "dataset.yaml").resolve()


def load_dataset(dataset=None):
    """Load one trial's dataset.yaml and resolve its paths.

    `dataset` may be a dataset folder, a path to a dataset.yaml file
    directly, or omitted, in which case the DOMINO_DATASET environment
    variable is consulted and, failing that, DEFAULT_DATASET is used.
    Relative paths recorded in the YAML file (data_root, raw_dir, the
    intrinsics file) are resolved against the dataset folder itself rather
    than the current working directory, so a dataset folder can be moved
    or copied without editing dataset.yaml, provided its internal paths
    remain relative.

    Returns the raw parsed dictionary together with the resolved dataset
    directory, trial name, data root, raw-frame directory, and intrinsic
    calibration file path.
    """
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
    """Load a dataset and publish its fields as module-level constants.

    This is the single entry point that every stage script calls, either
    directly or through script_args.apply_dataset_arg(), before doing any
    work. It is also called once with no arguments at import time, at the
    bottom of this file, so that a script invoked without --dataset still
    has DEFAULT_DATASET loaded and every constant below defined.
    """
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


# -----------------------------------------------------------------------------
# The constants below were tuning parameters for earlier tracking prototypes
# (chamfer-distance pose refinement, corner-ownership weighting, color-class
# re-fitting) that were superseded by the KLT-based tracker in
# 4_track_dominoes.py, which defines and tunes its own parameters locally.
# None of the names below are read by any script in this pipeline; they are
# kept only as a record of what was tried and may be deleted without effect.
# -----------------------------------------------------------------------------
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
    """Return the trial's session directory, the parent of its raw-frame folder.

    Every derived pipeline output (keyframes.py, scene_extrinsics.npz,
    domino_poses.csv, the rendered videos, and the plots) is written here.
    If `name` names a dataset other than the one currently loaded, its
    session directory is instead looked up directly under DATA_ROOT.
    """
    if name is not None and name != ACTIVE:
        return os.path.join(DATA_ROOT, name)
    return os.path.dirname(RAW_DIR)


def cams(name=None):
    """Return the two camera identifiers as (("cam0", serial0), ("cam1", serial1)).

    Each identifier pairs a fixed label with the physical camera's USB
    serial number, so raw frames and calibration entries can be located by
    serial number even if the cameras are later reconnected to different
    USB ports or a different computer.
    """
    cfg = DATASETS[name or ACTIVE]
    return ("cam0", cfg["cam0"]), ("cam1", cfg["cam1"])


def n_colors(name=None):
    """Return the number of color classes used to distinguish neighboring dominoes."""
    return DATASETS[name or ACTIVE].get("ncolors", 3)


def intrinsics_by_serial():
    """Load the intrinsic calibration file and index it by camera serial number.

    Returns a dictionary mapping each camera's serial number to its (K, D)
    pair, the 3x3 intrinsic matrix and lens-distortion coefficients
    produced by 1_calibrate_intrinsics.py.
    """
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
