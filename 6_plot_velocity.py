"""
Stage 6 - 6-DOF velocities from the tracked poses.

Differentiates each domino's tracked pose (domino_poses.csv) into:

    3 linear velocity components:  vx, vy, vz = d(COM)/dt    [mm/s]
    3 angular rate components:     wx, wy, wz = d(rvec)/dt   [deg/s]

where COM is the domino's centre of mass and rvec is its rotation
vector, both already expressed in the chain frame by the tracker. Real
frame timing is read from sync_log.csv (recorded at approximately 480
fps) rather than assumed to be perfectly uniform, and each component is
smoothed with a robust local regression (LOESS) before being
differentiated: differencing the raw tracked poses directly is far too
noisy to plot usefully, since small frame-to-frame tracking error is
amplified by the derivative. Results are plotted with one line per
domino, coloured by its position along the chain, so the toppling wave
is visible as a moving peak passing from domino to domino over time.

Outputs <session>/velocity_6dof.png and <session>/velocity_6dof.csv.
"""
import os
os.environ.setdefault("OPENCV_OPENCL_RUNTIME", "disabled")  # must precede `import cv2`; see 1_calibrate_intrinsics.py for why

import csv
import math
import numpy as np
import cv2
import matplotlib.pyplot as plt
from helpers import config as cfg
from helpers.script_args import apply_dataset_arg

apply_dataset_arg(cfg)
from helpers.geometry import COM_LOCAL

SESSION = cfg.session_dir()
POSES = SESSION + "/domino_poses.csv"

# LOESS (locally weighted polynomial regression) smoothing.
LOESS_FRAC = 0.10       # span: fraction of points in each local window
LOESS_DEGREE = 2        # local polynomial order (2 -> good value + derivative)
LOESS_ROBUST_ITERS = 2  # bisquare re-weighting passes (downweights tracking spikes)


def _loess_pass(t, y, h, degree, deriv, rw):
    """Perform one LOESS pass: a locally weighted polynomial fit at every point, returning its `deriv`-th derivative.

    At each t[i], a local polynomial of the given degree is fit to the
    `h` nearest points, weighted by a tricube kernel of their distance
    from t[i] (so nearer points count more) multiplied by the
    robustness weights `rw` (so points already identified as outliers
    count less; see loess() below). The requested derivative of that
    local polynomial, evaluated at t[i], becomes the output there.
    """
    n = len(t); out = np.zeros(n); fact = math.factorial(deriv)
    for i in range(n):
        d = np.abs(t - t[i])
        idx = np.argpartition(d, min(h, n - 1))[:h]
        td = t[idx] - t[i]; dist = d[idx]
        dm = dist.max()
        u = dist / dm if dm > 0 else np.zeros_like(dist)
        wsq = np.sqrt(np.clip((1 - np.clip(u, 0, 1) ** 3) ** 3 * rw[idx], 0, None))
        A = np.vander(td, degree + 1, increasing=True) * wsq[:, None]
        coef, *_ = np.linalg.lstsq(A, y[idx] * wsq, rcond=None)
        out[i] = coef[deriv] * fact if deriv < len(coef) else 0.0
    return out


def loess(t, y, deriv=0, frac=LOESS_FRAC, degree=LOESS_DEGREE, robust_iters=LOESS_ROBUST_ITERS):
    """Robust LOESS: locally weighted polynomial regression, optionally returning a smoothed derivative.

    `deriv=0` returns a smoothed version of `y` itself; `deriv=1`
    returns its smoothed derivative with respect to `t` (units of y
    per unit t), evaluated directly from each local polynomial fit
    rather than by finite-differencing an already-smoothed curve,
    which would otherwise compound two separate sources of numerical
    error. `robust_iters` passes of bisquare reweighting downweight
    points whose residual from the current fit is large, so isolated
    tracking spikes influence the fit less with each pass, without
    needing to be identified and removed by hand beforehand.
    """
    n = len(t)
    h = int(np.clip(np.ceil(frac * n), degree + 2, n))
    rw = np.ones(n)
    for _ in range(robust_iters):
        res = y - _loess_pass(t, y, h, degree, 0, rw)
        s = np.median(np.abs(res)) + 1e-9
        rw = np.clip(1 - (res / (6 * s)) ** 2, 0, 1) ** 2
    return _loess_pass(t, y, h, degree, deriv, rw)


def frame_times(frames):
    """Return each frame's timestamp, in seconds, relative to the first frame.

    Real per-frame timestamps are read from camera 0's rows in
    sync_log.csv when that file is available, which matters because the
    recording frame rate is not perfectly constant; if sync_log.csv is
    missing, a constant 480 fps is assumed instead.
    """
    try:
        rows = list(csv.DictReader(open(SESSION + "/sync_log.csv")))
        ts = {int(r["saved_frame_index"]): int(r["camera_timestamp_ns"])
              for r in rows if r["camera_index"] == "0"}
        t = np.array([ts[f] for f in frames], float) * 1e-9
        return t - t[0]
    except Exception:
        return np.arange(len(frames)) / 480.0


def load():
    """Load domino_poses.csv into {domino: [(frame, pose), ...]}, one entry per tracked frame."""
    rows = [r for r in csv.reader(open(POSES)) if r and r[0] != "frame"]
    by_dom = {}
    for r in rows:
        f, d = int(r[0]), int(r[1])
        by_dom.setdefault(d, []).append((f, np.array([float(x) for x in r[2:8]])))
    return by_dom


def main():
    """Compute and plot every domino's 6-DOF velocity, and write the result to velocity_6dof.csv.

    For each domino, its centre-of-mass trajectory and its
    rotation-vector components are each smoothed and differentiated
    with loess() to give linear velocity and angular rate respectively
    (see the module docstring for units). Angular rate is obtained by
    directly differentiating the rotation-vector components with the
    same LOESS procedure used for linear velocity, rather than by
    first taking frame-to-frame rotation differences and smoothing
    those afterward: that alternative was tried and rejected, because
    it made the brief, genuine burst of rotation during the topple
    look like a short run of outliers against the long, nearly
    stationary standing and settled phases on either side, causing the
    robust reweighting in loess() to suppress the very motion of
    interest.
    """
    by_dom = load()
    dominoes = sorted(by_dom)
    allf = sorted({f for d in by_dom.values() for f, _ in d})
    t = frame_times(allf)

    labels = ["vx (mm/s)", "vy (mm/s)", "vz (mm/s)",
              "wx (deg/s)", "wy (deg/s)", "wz (deg/s)"]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    axes = axes.ravel()
    cmap = plt.cm.viridis
    out_rows = []

    for d in dominoes:
        seq = sorted(by_dom[d]); fr = [f for f, _ in seq]; P = np.array([p for _, p in seq])
        td = np.interp(fr, allf, t)
        Rs = [cv2.Rodrigues(p[:3].reshape(3, 1))[0] for p in P]
        com = np.array([R @ COM_LOCAL + p[3:] for R, p in zip(Rs, P)])
        v = np.column_stack([loess(td, com[:, j], deriv=1) for j in range(3)])          # linear velocity (mm/s)
        w = np.column_stack([np.degrees(loess(td, P[:, j], deriv=1)) for j in range(3)])  # angular rate (deg/s); see main() docstring for why rvec is differentiated directly
        col = cmap(d / max(dominoes))
        for j in range(3):
            axes[j].plot(td, v[:, j], color=col, lw=1)
            axes[3 + j].plot(td, w[:, j], color=col, lw=1)
        for k in range(len(fr)):
            out_rows.append([fr[k], d, *v[k], *w[k]])

    for ax, lab in zip(axes, labels):
        ax.set_title(lab); ax.grid(alpha=0.3); ax.axhline(0, color="k", lw=0.5)
    for ax in axes[3:]:
        ax.set_xlabel("time (s)")
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, max(dominoes)))
    fig.colorbar(sm, ax=axes.tolist(), label="domino index (along chain)", shrink=0.6)
    fig.suptitle(f"6-DOF velocities — {cfg.ACTIVE}", fontsize=14)
    fig.savefig(SESSION + "/velocity_6dof.png", dpi=130, bbox_inches="tight")
    print(f"wrote {SESSION}/velocity_6dof.png")

    with open(SESSION + "/velocity_6dof.csv", "w", newline="") as fo:
        wcsv = csv.writer(fo)
        wcsv.writerow(["frame", "domino", "vx", "vy", "vz", "wx", "wy", "wz"])
        wcsv.writerows(out_rows)
    print(f"wrote {SESSION}/velocity_6dof.csv ({len(out_rows)} rows)")


if __name__ == "__main__":
    main()
