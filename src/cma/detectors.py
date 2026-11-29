"""Arm-3 label-free failure detectors, spatial guards, and selective risk control.

Implements the six label-free detector families evaluated in the IMMI study:
  1. Retained-inlier fraction (S1 = n_inliers / n_matches)
  2. Mean correspondence certainty (mean_conf_inliers, median_conf_inliers, mean_conf_all)
  3. MAGSAC++ geometric fit quality (mean_inlier_residual, residual_norm, neg_bic_per_inlier)
  4. Forward-backward cycle consistency (cycle_err_px, cycle_err_diag)
  5. Transformation equivariance via exact 90-degree CW rotation (Tian et al. 2025; equiv_err_px, equiv_err_diag)
  6. Spatial inlier spread & border concentration (hull_area_*_frac, border_inlier_frac, s1_spatial, s1_border_guard)

Plus frame-lock diagnostics (generalising Arm 1's near-identity lock to arbitrary aspect/resolution pairs)
and Clopper-Pearson upper-confidence-bound selective risk control with leave-one-group-out evaluation.
"""
from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.stats import beta as beta_dist

from cma.estimators.consensus import EstimatedTransform
from cma.matchers.base import Correspondences
from cma.triage import auroc, aurc, grid_points, project, transform_distance

EDGE_BAND_FRAC = 0.12  # Matches cma.overlay.MAX_DEPTH (outer 12% of each image edge)


# --------------------------------------------------------------------------- exact rot90 equivariance


def rotate_90_cw(img: np.ndarray) -> np.ndarray:
    """Exact lossless 90-degree clockwise rotation (zero interpolation, zero black borders)."""
    return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)


def rot90_cw_matrix(h_t: int, w_t: int) -> np.ndarray:
    """Exact 3x3 pixel-centre mapping from (h_t, w_t) image coords to its 90-deg CW rotation (w_t, h_t).

    cv2.rotate(img, ROTATE_90_CLOCKWISE)[r', c'] = img[h_t - 1 - c', r'], so
    (x, y) -> (x', y') = (h_t - 1 - y, x).
    """
    _ = w_t  # retained in signature for clarity / symmetry
    return np.array(
        [
            [0.0, -1.0, float(h_t - 1)],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def equivariance_rot90(
    H_ts: np.ndarray | None,
    H_rot: np.ndarray | None,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    grid_n: int = 5,
) -> tuple[float, float]:
    """Pull back H_rot (tgt_rot -> src) to original target coords and compare to H_ts (tgt -> src).

    Returns (equiv_err_px, equiv_err_diag) in source pixels and fraction of source diagonal.
    """
    if H_ts is None or H_rot is None:
        return float("inf"), float("inf")
    H_ts = np.asarray(H_ts, dtype=np.float64)
    H_rot = np.asarray(H_rot, dtype=np.float64)
    if not (np.all(np.isfinite(H_ts)) and np.all(np.isfinite(H_rot))):
        return float("inf"), float("inf")
    pts_t = grid_points(h_t, w_t, grid_n)
    H_pullback = H_rot @ rot90_cw_matrix(h_t, w_t)
    err_px = transform_distance(H_ts, H_pullback, pts_t)
    diag_s = math.hypot(h_s, w_s)
    err_diag = err_px / diag_s if (math.isfinite(err_px) and diag_s > 0) else float("inf")
    return float(err_px), float(err_diag)


# --------------------------------------------------------------------------- fair equivariance: small-angle & interior crop


def rot_angle_matrix(h_t: int, w_t: int, angle_deg: float = 7.0) -> np.ndarray:
    """Exact 3x3 affine mapping from original target coords to `rotate_small_angle` coords."""
    cx, cy = (float(w_t) - 1.0) / 2.0, (float(h_t) - 1.0) / 2.0
    M = cv2.getRotationMatrix2D((cx, cy), float(angle_deg), 1.0)
    H = np.eye(3, dtype=np.float64)
    H[:2, :3] = M
    return H


def rotate_small_angle(img: np.ndarray, angle_deg: float = 7.0) -> np.ndarray:
    """Rotate image by `angle_deg` around its center with BORDER_REFLECT_101 (no black corner wedges)."""
    h, w = img.shape[:2]
    M = rot_angle_matrix(h, w, angle_deg)[:2, :3]
    return cv2.warpAffine(
        img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


def equivariance_small_angle(
    H_ts: np.ndarray | None,
    H_rot: np.ndarray | None,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    angle_deg: float = 7.0,
    grid_n: int = 5,
) -> tuple[float, float]:
    """Pull back H_rot (rot_angle(tgt) -> src) to original target coords and compare to H_ts."""
    if H_ts is None or H_rot is None:
        return float("inf"), float("inf")
    H_ts = np.asarray(H_ts, dtype=np.float64)
    H_rot = np.asarray(H_rot, dtype=np.float64)
    if not (np.all(np.isfinite(H_ts)) and np.all(np.isfinite(H_rot))):
        return float("inf"), float("inf")
    pts_t = grid_points(h_t, w_t, grid_n)
    H_pullback = H_rot @ rot_angle_matrix(h_t, w_t, angle_deg)
    err_px = transform_distance(H_ts, H_pullback, pts_t)
    diag_s = math.hypot(h_s, w_s)
    err_diag = err_px / diag_s if (math.isfinite(err_px) and diag_s > 0) else float("inf")
    return float(err_px), float(err_diag)


def interior_crop(img: np.ndarray, frac: float = 0.05) -> tuple[np.ndarray, int, int]:
    """Symmetric interior crop removing `frac` from all 4 sides (zero interpolation, upright preserved)."""
    h, w = img.shape[:2]
    ky = max(1, int(round(frac * h)))
    kx = max(1, int(round(frac * w)))
    if 2 * ky >= h - 4 or 2 * kx >= w - 4:
        return img.copy(), 0, 0
    return img[ky : h - ky, kx : w - kx].copy(), ky, kx


def interior_crop_matrix(ky: int, kx: int) -> np.ndarray:
    """Exact 3x3 translation mapping original target coords (x, y) -> cropped coords (x - kx, y - ky)."""
    return np.array(
        [[1.0, 0.0, -float(kx)], [0.0, 1.0, -float(ky)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def equivariance_interior_crop(
    H_ts: np.ndarray | None,
    H_crop: np.ndarray | None,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    ky: int,
    kx: int,
    grid_n: int = 5,
) -> tuple[float, float]:
    """Pull back H_crop (interior_crop(tgt) -> src) to original target coords and compare to H_ts."""
    if H_ts is None or H_crop is None:
        return float("inf"), float("inf")
    H_ts = np.asarray(H_ts, dtype=np.float64)
    H_crop = np.asarray(H_crop, dtype=np.float64)
    if not (np.all(np.isfinite(H_ts)) and np.all(np.isfinite(H_crop))):
        return float("inf"), float("inf")
    pts_t = grid_points(h_t, w_t, grid_n)
    H_pullback = H_crop @ interior_crop_matrix(ky, kx)
    err_px = transform_distance(H_ts, H_pullback, pts_t)
    diag_s = math.hypot(h_s, w_s)
    err_diag = err_px / diag_s if (math.isfinite(err_px) and diag_s > 0) else float("inf")
    return float(err_px), float(err_diag)


# --------------------------------------------------------------------------- correspondence-level border masking


def mask_border_correspondences(
    corr: Correspondences,
    side_s: str | None,
    rows_s: int,
    side_t: str | None,
    rows_t: int,
    h_s: int,
    h_t: int,
) -> Correspondences:
    """Discard any correspondence whose source OR target keypoint lies inside the detected edge band."""
    if len(corr) == 0:
        return corr
    keep = np.ones(len(corr), dtype=bool)
    if side_s == "bottom" and rows_s > 0:
        keep &= corr.a_xy[:, 1] < float(h_s - rows_s)
    elif side_s == "top" and rows_s > 0:
        keep &= corr.a_xy[:, 1] >= float(rows_s)
    if side_t == "bottom" and rows_t > 0:
        keep &= corr.b_xy[:, 1] < float(h_t - rows_t)
    elif side_t == "top" and rows_t > 0:
        keep &= corr.b_xy[:, 1] >= float(rows_t)
    return Correspondences(
        a_xy=corr.a_xy[keep].copy(),
        b_xy=corr.b_xy[keep].copy(),
        confidence=corr.confidence[keep].copy(),
    )


def grid_occupancy(xy: np.ndarray, h: int, w: int, n_bins: int = 8) -> float:
    """Fraction of occupied n_bins x n_bins cells in [0, w] x [0, h] (outlier-resistant coverage)."""
    pts = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) == 0 or h <= 0 or w <= 0:
        return 0.0
    gx = np.clip((pts[:, 0] / float(w) * n_bins).astype(np.int32), 0, n_bins - 1)
    gy = np.clip((pts[:, 1] / float(h) * n_bins).astype(np.int32), 0, n_bins - 1)
    cells = gy * n_bins + gx
    return float(len(np.unique(cells)) / float(n_bins * n_bins))


def spatial_inlier_metrics_extended(
    inlier_src_xy: np.ndarray,
    inlier_tgt_xy: np.ndarray,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    s1: float,
    n_inliers: int,
) -> dict[str, float]:
    """Full spatial ablation suite: symmetric hull/grid8, border bands 8-15%, hull exponents, count-aware guard."""
    src = np.asarray(inlier_src_xy, dtype=np.float64).reshape(-1, 2)
    tgt = np.asarray(inlier_tgt_xy, dtype=np.float64).reshape(-1, 2)
    hs, ws, ht, wt = float(h_s), float(w_s), float(h_t), float(w_t)
    hull_s = _hull_area_frac(src, h_s, w_s)
    hull_t = _hull_area_frac(tgt, h_t, w_t)
    hull_max = max(hull_s, hull_t)
    g8_s = grid_occupancy(src, h_s, w_s, 8)
    g8_t = grid_occupancy(tgt, h_t, w_t, 8)
    g8_max = max(g8_s, g8_t)

    def _paired_border(ef: float) -> float:
        if len(src) == 0 or len(tgt) == 0:
            return 0.0
        return max(
            float(np.mean((src[:, 1] >= (1.0 - ef) * hs) & (tgt[:, 1] >= (1.0 - ef) * ht))),
            float(np.mean((src[:, 1] < ef * hs) & (tgt[:, 1] < ef * ht))),
            float(np.mean((src[:, 0] < ef * ws) & (tgt[:, 0] < ef * wt))),
            float(np.mean((src[:, 0] >= (1.0 - ef) * ws) & (tgt[:, 0] >= (1.0 - ef) * wt))),
        )

    fb08 = _paired_border(0.08)
    fb10 = _paired_border(0.10)
    fb12 = _paired_border(0.12)
    fb15 = _paired_border(0.15)
    ht_pos = max(0.0, hull_t)
    s_g_025 = float(s1 * (ht_pos ** 0.25) * (1.0 - fb12))
    s_g_050 = float(s1 * math.sqrt(ht_pos) * (1.0 - fb12))
    s_g_100 = float(s1 * ht_pos * (1.0 - fb12))
    s_g_sym_hull = float(s1 * math.sqrt(max(0.0, hull_max)) * (1.0 - fb12))
    s_grid_sym = float(s1 * math.sqrt(max(0.0, g8_max)) * (1.0 - fb12))
    n_inl_g = float(n_inliers * math.sqrt(max(0.0, g8_max)) * (1.0 - fb12))
    return dict(
        hull_area_max=hull_max,
        grid8_src=g8_s,
        grid8_tgt=g8_t,
        grid8_max=g8_max,
        f_border_08=fb08,
        f_border_10=fb10,
        f_border_12=fb12,
        f_border_15=fb15,
        s_g_p025=s_g_025,
        s_g_p050=s_g_050,
        s_g_p100=s_g_100,
        s_g_sym_hull=s_g_sym_hull,
        s_grid_sym=s_grid_sym,
        n_inl_g=n_inl_g,
    )


# --------------------------------------------------------------------------- forward-backward cycle consistency


def cycle_consistency(
    H_ts: np.ndarray | None,
    H_st: np.ndarray | None,
    h_t: int,
    w_t: int,
    grid_n: int = 5,
) -> tuple[float, float]:
    """Forward-backward round-trip error ||H_st(H_ts(p)) - p|| on an n x n target grid.

    Returns (cycle_err_px, cycle_err_diag) in target pixels and fraction of target diagonal.
    """
    if H_ts is None or H_st is None:
        return float("inf"), float("inf")
    H_ts = np.asarray(H_ts, dtype=np.float64)
    H_st = np.asarray(H_st, dtype=np.float64)
    if not (np.all(np.isfinite(H_ts)) and np.all(np.isfinite(H_st))):
        return float("inf"), float("inf")
    pts_t = grid_points(h_t, w_t, grid_n)
    pts_back = project(H_st, project(H_ts, pts_t))
    d = np.linalg.norm(pts_back - pts_t, axis=1)
    if not np.all(np.isfinite(d)):
        return float("inf"), float("inf")
    err_px = float(np.mean(d))
    diag_t = math.hypot(h_t, w_t)
    return err_px, float(err_px / diag_t) if diag_t > 0 else float("inf")


# --------------------------------------------------------------------------- spatial inlier spread & border guard


def _hull_area_frac(xy: np.ndarray, h: int, w: int) -> float:
    area_img = float(h) * float(w)
    if len(xy) < 3 or area_img <= 0:
        return 0.0
    pts = np.asarray(xy, dtype=np.float64)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) < 3:
        return 0.0
    # Clip to image frame so wild out-of-frame coordinates cannot inflate hull fraction above 1.0
    pts = np.column_stack([np.clip(pts[:, 0], 0.0, float(w)), np.clip(pts[:, 1], 0.0, float(h))])
    try:
        hull = ConvexHull(pts)
        # In 2D, scipy.spatial.ConvexHull.volume is the polygon area
        return float(np.clip(hull.volume / area_img, 0.0, 1.0))
    except (QhullError, ValueError):
        return 0.0


def spatial_inlier_metrics(
    inlier_src_xy: np.ndarray,
    inlier_tgt_xy: np.ndarray,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    edge_frac: float = EDGE_BAND_FRAC,
) -> dict[str, float]:
    """Compute spatial spread and border-concentration diagnostics on geometric inliers."""
    src = np.asarray(inlier_src_xy, dtype=np.float64).reshape(-1, 2)
    tgt = np.asarray(inlier_tgt_xy, dtype=np.float64).reshape(-1, 2)
    if len(src) == 0 or len(tgt) == 0:
        return dict(
            hull_area_src_frac=0.0,
            hull_area_tgt_frac=0.0,
            hull_area_min=0.0,
            inlier_y_iqr_src=0.0,
            inlier_y_iqr_tgt=0.0,
            inlier_x_iqr_tgt=0.0,
            bottom_inlier_frac=0.0,
            border_inlier_frac=0.0,
            max_single_edge_frac=0.0,
        )

    hs, ws, ht, wt = float(h_s), float(w_s), float(h_t), float(w_t)
    hull_s = _hull_area_frac(src, h_s, w_s)
    hull_t = _hull_area_frac(tgt, h_t, w_t)

    def _iqr_norm(vals: np.ndarray, dim: float) -> float:
        if len(vals) < 2 or dim <= 0:
            return 0.0
        q75, q25 = np.percentile(vals, [75.0, 25.0])
        return float(np.clip((q75 - q25) / dim, 0.0, 1.0))

    # Paired same-edge indicator: both source and target inliers inside the outer `edge_frac` strip
    paired = {
        "bottom": float(np.mean((src[:, 1] >= (1.0 - edge_frac) * hs) & (tgt[:, 1] >= (1.0 - edge_frac) * ht))),
        "top": float(np.mean((src[:, 1] < edge_frac * hs) & (tgt[:, 1] < edge_frac * ht))),
        "left": float(np.mean((src[:, 0] < edge_frac * ws) & (tgt[:, 0] < edge_frac * wt))),
        "right": float(np.mean((src[:, 0] >= (1.0 - edge_frac) * ws) & (tgt[:, 0] >= (1.0 - edge_frac) * wt))),
    }
    single_tgt = {
        "bottom": float(np.mean(tgt[:, 1] >= (1.0 - edge_frac) * ht)),
        "top": float(np.mean(tgt[:, 1] < edge_frac * ht)),
        "left": float(np.mean(tgt[:, 0] < edge_frac * wt)),
        "right": float(np.mean(tgt[:, 0] >= (1.0 - edge_frac) * wt)),
    }
    return dict(
        hull_area_src_frac=hull_s,
        hull_area_tgt_frac=hull_t,
        hull_area_min=min(hull_s, hull_t),
        inlier_y_iqr_src=_iqr_norm(src[:, 1], hs),
        inlier_y_iqr_tgt=_iqr_norm(tgt[:, 1], ht),
        inlier_x_iqr_tgt=_iqr_norm(tgt[:, 0], wt),
        bottom_inlier_frac=paired["bottom"],
        border_inlier_frac=max(paired.values()),
        max_single_edge_frac=max(single_tgt.values()),
    )


# --------------------------------------------------------------------------- frame-lock & single-pass features


def frame_lock_diagnostics(
    H_ts: np.ndarray | None,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    grid_n: int = 5,
) -> dict[str, float]:
    """Distance from H_ts to the trivial frame-boundary map diag(w_s/w_t, h_s/h_t, 1) and identity."""
    if H_ts is None or not np.all(np.isfinite(H_ts)):
        return dict(frame_lock_err_px=float("inf"), frame_lock_err_diag=float("inf"), identity_lock_err_px=float("nan"))
    pts_t = grid_points(h_t, w_t, grid_n)
    H_frame = np.diag([float(w_s) / float(w_t), float(h_s) / float(h_t), 1.0])
    f_err = transform_distance(H_ts, H_frame, pts_t)
    diag_s = math.hypot(h_s, w_s)
    f_diag = f_err / diag_s if (math.isfinite(f_err) and diag_s > 0) else float("inf")
    id_err = transform_distance(H_ts, np.eye(3), pts_t) if (h_s == h_t and w_s == w_t) else float("nan")
    return dict(
        frame_lock_err_px=float(f_err),
        frame_lock_err_diag=float(f_diag),
        identity_lock_err_px=float(id_err),
    )


def extract_single_pass_detectors(
    corr: Correspondences,
    est: EstimatedTransform,
    h_s: int,
    w_s: int,
    h_t: int,
    w_t: int,
    edge_frac: float = EDGE_BAND_FRAC,
) -> dict[str, float]:
    """Compute Detectors 1, 2, 3, and 6 (all single-pass, zero extra inference) from (corr, est).

    Convention: corr.a_xy is in source coords (h_s, w_s), corr.b_xy is in target coords (h_t, w_t),
    est maps target -> source.
    """
    n_matches = len(corr)
    n_inliers = int(est.n_inliers)
    s1 = float(n_inliers / n_matches) if n_matches > 0 else 0.0

    conf = np.asarray(corr.confidence, dtype=np.float64)
    in_mask = np.asarray(est.inliers, dtype=bool)
    mean_conf_all = float(np.mean(conf)) if n_matches > 0 else float("nan")
    if n_inliers > 0:
        c_in = conf[in_mask]
        mean_conf_inliers = float(np.mean(c_in))
        median_conf_inliers = float(np.median(c_in))
    else:
        mean_conf_inliers = float("nan")
        median_conf_inliers = float("nan")

    mean_res = float(est.mean_inlier_residual) if n_inliers > 0 else float("inf")
    diag_s = math.hypot(h_s, w_s)
    res_norm = mean_res / diag_s if (math.isfinite(mean_res) and diag_s > 0) else float("inf")
    dof = 8 if est.family == "homography" else 6
    if n_inliers > 0 and math.isfinite(mean_res):
        bic = n_inliers * math.log(max(1e-6, mean_res * mean_res)) + dof * math.log(max(1, n_inliers))
        neg_bic_per_inlier = float(-bic / n_inliers)
    else:
        bic = float("inf")
        neg_bic_per_inlier = float("-inf")

    inl_src = corr.a_xy[in_mask] if n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_tgt = corr.b_xy[in_mask] if n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    sp = spatial_inlier_metrics(inl_src, inl_tgt, h_s, w_s, h_t, w_t, edge_frac=edge_frac)
    fl = frame_lock_diagnostics(est.as_3x3(), h_s, w_s, h_t, w_t)

    s1_spatial = float(s1 * math.sqrt(max(0.0, sp["hull_area_tgt_frac"])))
    s1_border_guard = float(s1 * (1.0 - sp["border_inlier_frac"]))

    out = dict(
        s1=s1,
        mean_conf_all=mean_conf_all,
        mean_conf_inliers=mean_conf_inliers,
        median_conf_inliers=median_conf_inliers,
        mean_inlier_residual=mean_res,
        mean_inlier_residual_norm=res_norm,
        bic=float(bic),
        neg_bic_per_inlier=neg_bic_per_inlier,
        s1_spatial=s1_spatial,
        s1_border_guard=s1_border_guard,
    )
    out.update(sp)
    out.update(fl)
    return out


# --------------------------------------------------------------------------- selective risk control & LOGO


def clopper_pearson_ucb(k_fail: int, n: int, delta: float = 0.05) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound on binomial failure rate."""
    if n <= 0:
        return 1.0
    if k_fail >= n:
        return 1.0
    if k_fail < 0:
        raise ValueError(f"k_fail must be >= 0, got {k_fail}")
    return float(beta_dist.ppf(1.0 - delta, k_fail + 1, n - k_fail))


def select_rc_threshold(
    scores: np.ndarray,
    y: np.ndarray,
    alpha: float,
    delta: float = 0.05,
    mode: str = "ucb",
) -> dict[str, float | int]:
    """Select the lowest score threshold `t` (maximising coverage) satisfying risk <= alpha.

    Accept rule: score >= t (non-finite -inf scores are never accepted).
    mode='ucb': requires Clopper-Pearson (1 - delta) UCB on accepted failure rate <= alpha.
    mode='empirical': requires empirical accepted failure rate <= alpha.
    If no threshold achieves the target risk, returns t = +inf (abstain on all).
    """
    s = np.asarray(scores, dtype=np.float64)
    yb = np.asarray(y, dtype=bool)
    finite_vals = np.unique(s[np.isfinite(s)])  # ascending -> lowest t first (highest coverage)
    for t in finite_vals:
        acc = np.isfinite(s) & (s >= t)
        n_acc = int(acc.sum())
        if n_acc == 0:
            continue
        k_fail = int((~yb[acc]).sum())
        risk = clopper_pearson_ucb(k_fail, n_acc, delta) if mode == "ucb" else (k_fail / n_acc)
        if risk <= alpha:
            return dict(
                threshold=float(t),
                cal_n_accepted=n_acc,
                cal_coverage=float(n_acc / len(s)),
                cal_emp_risk=float(k_fail / n_acc),
                cal_ucb_risk=float(clopper_pearson_ucb(k_fail, n_acc, delta)),
            )
    return dict(
        threshold=float("inf"),
        cal_n_accepted=0,
        cal_coverage=0.0,
        cal_emp_risk=float("nan"),
        cal_ucb_risk=1.0,
    )


def logo_selective_eval(
    scores: np.ndarray,
    y: np.ndarray,
    groups: Sequence[str],
    alphas: Sequence[float] = (0.05, 0.10, 0.20),
    delta: float = 0.05,
    mode: str = "ucb",
) -> dict[str, dict]:
    """Leave-one-group-out evaluation of selective risk control."""
    s = np.asarray(scores, dtype=np.float64)
    yb = np.asarray(y, dtype=bool)
    g = np.asarray(groups)
    uniq_groups = sorted(set(g.tolist()))

    results: dict[str, dict] = {}
    for alpha in alphas:
        per_group: dict[str, dict] = {}
        pooled_acc = np.zeros(len(s), dtype=bool)
        for held in uniq_groups:
            test_m = g == held
            train_m = ~test_m
            cal = select_rc_threshold(s[train_m], yb[train_m], alpha=alpha, delta=delta, mode=mode)
            t = cal["threshold"]
            acc = np.isfinite(s[test_m]) & (s[test_m] >= t)
            pooled_acc[test_m] = acc
            n_acc = int(acc.sum())
            n_tot = int(test_m.sum())
            k_fail = int((~yb[test_m][acc]).sum()) if n_acc > 0 else 0
            per_group[str(held)] = dict(
                threshold=float(t),
                n_total=n_tot,
                n_accepted=n_acc,
                coverage=float(n_acc / n_tot) if n_tot > 0 else 0.0,
                n_fail_accepted=k_fail,
                emp_risk=float(k_fail / n_acc) if n_acc > 0 else float("nan"),
                accepted_sr=float(1.0 - k_fail / n_acc) if n_acc > 0 else float("nan"),
                base_sr=float(yb[test_m].mean()) if n_tot > 0 else float("nan"),
            )
        n_acc_all = int(pooled_acc.sum())
        k_fail_all = int((~yb[pooled_acc]).sum()) if n_acc_all > 0 else 0
        results[f"alpha_{alpha:.2f}"] = dict(
            alpha=float(alpha),
            delta=float(delta),
            mode=mode,
            pooled_n_total=len(s),
            pooled_n_accepted=n_acc_all,
            pooled_coverage=float(n_acc_all / len(s)) if len(s) else 0.0,
            pooled_n_fail_accepted=k_fail_all,
            pooled_emp_risk=float(k_fail_all / n_acc_all) if n_acc_all > 0 else float("nan"),
            pooled_accepted_sr=float(1.0 - k_fail_all / n_acc_all) if n_acc_all > 0 else float("nan"),
            pooled_base_sr=float(yb.mean()) if len(s) else float("nan"),
            overall_auroc=float(auroc(s, yb)),
            overall_aurc=float(aurc(s, yb)),
            per_group=per_group,
        )
    return results
