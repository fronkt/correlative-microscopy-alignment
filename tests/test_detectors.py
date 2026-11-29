"""Unit tests for Arm-3 label-free failure detectors and selective risk control (src/cma/detectors.py)."""
from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from cma.detectors import (
    clopper_pearson_ucb,
    cycle_consistency,
    equivariance_rot90,
    extract_single_pass_detectors,
    frame_lock_diagnostics,
    logo_selective_eval,
    rot90_cw_matrix,
    rotate_90_cw,
    select_rc_threshold,
    spatial_inlier_metrics,
)
from cma.estimators.consensus import EstimatedTransform
from cma.matchers.base import Correspondences
from cma.triage import project


def test_rot90_cw_matrix_exact_pixel_bijection():
    """Verify rot90_cw_matrix maps pixel centres (x, y) identically to cv2.rotate(..., ROTATE_90_CLOCKWISE)."""
    h, w = 37, 53  # deliberately non-square
    rng = np.random.default_rng(123)
    img = rng.integers(0, 255, size=(h, w), dtype=np.uint8)
    rot = rotate_90_cw(img)
    assert rot.shape == (w, h)

    T = rot90_cw_matrix(h, w)
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    pts = np.column_stack([xs.ravel(), ys.ravel()]).astype(np.float64)
    pts_rot = project(T, pts)

    xr = np.rint(pts_rot[:, 0]).astype(int)
    yr = np.rint(pts_rot[:, 1]).astype(int)
    assert np.allclose(pts_rot[:, 0], xr, atol=1e-9)
    assert np.allclose(pts_rot[:, 1], yr, atol=1e-9)
    assert np.array_equal(rot[yr, xr], img[ys.ravel(), xs.ravel()])


def test_equivariance_rot90_exact_and_perturbed():
    h_s, w_s = 600, 800
    h_t, w_t = 400, 500
    H_ts = np.array([[0.8, -0.1, 120.0], [0.1, 0.85, 90.0], [1e-5, -2e-5, 1.0]])
    T90 = rot90_cw_matrix(h_t, w_t)
    # Exact equivariant H_rot satisfies H_rot @ T90 == H_ts  =>  H_rot = H_ts @ inv(T90)
    H_rot_exact = H_ts @ np.linalg.inv(T90)
    err_px, err_diag = equivariance_rot90(H_ts, H_rot_exact, h_s, w_s, h_t, w_t)
    assert err_px < 1e-8 and err_diag < 1e-11

    # Pure translation error of 10 px in source frame
    H_rot_bad = (np.array([[1, 0, 10.0], [0, 1, 0.0], [0, 0, 1.0]]) @ H_ts) @ np.linalg.inv(T90)
    err_px2, err_diag2 = equivariance_rot90(H_ts, H_rot_bad, h_s, w_s, h_t, w_t)
    assert abs(err_px2 - 10.0) < 1e-5
    assert abs(err_diag2 - 10.0 / math.hypot(h_s, w_s)) < 1e-8

    # Missing H returns inf
    assert equivariance_rot90(H_ts, None, h_s, w_s, h_t, w_t) == (float("inf"), float("inf"))


def test_cycle_consistency_exact_and_broken():
    h_t, w_t = 400, 500
    H_ts = np.array([[1.2, 0.05, 50.0], [-0.04, 1.15, 30.0], [1e-5, 0.0, 1.0]])
    H_st = np.linalg.inv(H_ts)
    epx, ediag = cycle_consistency(H_ts, H_st, h_t, w_t)
    assert epx < 1e-8 and ediag < 1e-11

    # Perturb inverse by 15 px translation in target frame
    H_st_bad = np.array([[1, 0, 15.0], [0, 1, 0.0], [0, 0, 1.0]]) @ H_st
    epx2, _ = cycle_consistency(H_ts, H_st_bad, h_t, w_t)
    assert abs(epx2 - 15.0) < 1e-5


def test_spatial_metrics_distinguish_bar_lock_from_interior_spread():
    h, w = 1000, 1000
    rng = np.random.default_rng(7)
    # Interior spread inliers across whole image
    src_good = rng.uniform(50, 950, size=(200, 2))
    tgt_good = src_good.copy()
    sp_good = spatial_inlier_metrics(src_good, tgt_good, h, w, h, w)
    assert sp_good["hull_area_tgt_frac"] > 0.65
    assert sp_good["border_inlier_frac"] < 0.25

    # Data-bar lock: all inliers trapped in bottom 8% strip
    xs = rng.uniform(20, 980, size=(200,))
    ys = rng.uniform(920, 995, size=(200,))
    bar_pts = np.column_stack([xs, ys])
    sp_bar = spatial_inlier_metrics(bar_pts, bar_pts, h, w, h, w)
    assert sp_bar["hull_area_tgt_frac"] < 0.10
    assert sp_bar["bottom_inlier_frac"] == 1.0
    assert sp_bar["border_inlier_frac"] == 1.0
    assert sp_bar["inlier_y_iqr_tgt"] < 0.06


def test_extract_single_pass_detectors_and_frame_lock():
    h_s, w_s, h_t, w_t = 2000, 3000, 1000, 1500
    rng = np.random.default_rng(11)
    tgt_xy = np.column_stack([rng.uniform(0, w_t, 100), rng.uniform(930, 995, 100)])
    # Frame-boundary lock H_frame = diag(2, 2, 1)
    src_xy = tgt_xy * 2.0
    conf = np.full(100, 0.92)
    corr = Correspondences(a_xy=src_xy, b_xy=tgt_xy, confidence=conf)
    H_frame = np.diag([2.0, 2.0, 1.0])
    est = EstimatedTransform(
        matrix=H_frame, family="homography", inliers=np.ones(100, dtype=bool),
        residuals=np.full(100, 0.4), n_inliers=100, mean_inlier_residual=0.4,
    )
    feats = extract_single_pass_detectors(corr, est, h_s, w_s, h_t, w_t)
    assert feats["s1"] == 1.0
    assert abs(feats["mean_conf_inliers"] - 0.92) < 1e-9
    assert feats["frame_lock_err_px"] < 1e-8
    assert math.isnan(feats["identity_lock_err_px"])  # different sizes -> NaN
    assert feats["border_inlier_frac"] == 1.0
    assert feats["s1_border_guard"] == 0.0  # border guard kills pure bar lock!
    assert feats["s1_spatial"] < 0.30

    # Equal-sized identity lock reports identity_lock_err_px == 0
    fl_eq = frame_lock_diagnostics(np.eye(3), 1000, 1000, 1000, 1000)
    assert fl_eq["identity_lock_err_px"] == 0.0
    assert fl_eq["frame_lock_err_px"] == 0.0


def test_selective_risk_control_and_logo():
    # Clopper-Pearson sanity: 0 fails out of 60 -> UCB at delta=0.05 is 1 - 0.05^(1/60) ~= 0.0487 <= 0.05
    ucb = clopper_pearson_ucb(0, 60, delta=0.05)
    assert abs(ucb - (1.0 - 0.05 ** (1.0 / 60.0))) < 1e-6
    assert ucb < 0.05
    assert clopper_pearson_ucb(0, 0, delta=0.05) == 1.0

    # Perfectly separable scores across 3 groups (40 positives, 40 negatives per group)
    rng = np.random.default_rng(0)
    scores = np.concatenate([rng.uniform(0.6, 1.0, 120), rng.uniform(0.0, 0.4, 120)])
    y = np.array([True] * 120 + [False] * 120)
    groups = np.array(["G0", "G1", "G2"] * 80)

    sel = select_rc_threshold(scores, y, alpha=0.05, delta=0.05, mode="ucb")
    assert sel["cal_ucb_risk"] <= 0.05
    assert sel["cal_emp_risk"] <= 0.05
    assert sel["cal_coverage"] >= 0.50

    res = logo_selective_eval(scores, y, groups, alphas=(0.05, 0.10), delta=0.05, mode="ucb")
    r05 = res["alpha_0.05"]
    assert r05["pooled_emp_risk"] <= 0.05
    assert r05["pooled_coverage"] > 0.45
    assert r05["overall_auroc"] == 1.0
