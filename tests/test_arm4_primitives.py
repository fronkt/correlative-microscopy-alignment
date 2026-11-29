"""Unit tests for Study 4 primitives: Torr GRIC, fair equivariance, correspondence masking, and v2 multi-vendor overlay."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from cma.detectors import (
    equivariance_interior_crop,
    equivariance_small_angle,
    grid_occupancy,
    interior_crop,
    interior_crop_matrix,
    mask_border_correspondences,
    rot_angle_matrix,
    rotate_small_angle,
    spatial_inlier_metrics_extended,
)
from cma.estimators.consensus import fit_all_models, fit_transform, gric_score, legacy_bic_score
from cma.matchers.base import Correspondences
from cma.overlay import (
    MULTI_VENDOR_STYLES,
    analyze_v2,
    exact_crop_rule,
    inject_overlay,
)


def _apply_h(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    hom = np.hstack([xy, np.ones((len(xy), 1), dtype=np.float64)])
    p = hom @ H.T
    return p[:, :2] / p[:, 2:3]


def test_gric_is_scale_invariant_and_prefers_more_inliers_above_1px():
    res_aff = np.concatenate([np.full(500, 2.5), np.full(1500, 50.0)])
    res_hom = np.concatenate([np.full(1500, 2.0), np.full(500, 50.0)])
    g_aff = gric_score(res_aff, dof=6, ransac_threshold_px=5.5)
    g_hom = gric_score(res_hom, dof=8, ransac_threshold_px=5.5)
    assert g_hom < g_aff  # GRIC rewards the 1500-inlier homography!

    # Scale invariance: scaling residuals and threshold by 10x leaves GRIC identical
    assert np.isclose(
        gric_score(res_hom * 10.0, dof=8, ransac_threshold_px=55.0),
        g_hom,
        rtol=0.0,
        atol=1e-9,
    )
    # Parsimony: identical residuals -> 6-DoF affine strictly beats 8-DoF homography
    assert gric_score(res_hom, dof=6, ransac_threshold_px=5.5) < g_hom


def test_fit_all_models_picks_affine_on_affine_and_homography_on_projective():
    rng = np.random.default_rng(42)
    src = rng.uniform(50, 950, size=(600, 2))

    # Pure affine with slight noise -> GRIC picks affine
    A = np.array([[1.08, -0.06, 25.0], [0.05, 0.97, -15.0], [0.0, 0.0, 1.0]])
    dst_aff = _apply_h(A, src) + rng.normal(0, 1.0, size=src.shape)
    out_aff = fit_all_models(src, dst_aff, ransac_threshold_px=5.5)
    assert out_aff["gric"].family == "affine"

    # Strong perspective warp (like 70-deg tilted EBSD) with noise > 1.5 px -> GRIC picks homography
    H = np.array([[1.05, -0.04, 30.0], [0.03, 0.96, -10.0], [1.8e-4, -1.2e-4, 1.0]])
    dst_hom = _apply_h(H, src) + rng.normal(0, 1.5, size=src.shape)
    out_hom = fit_all_models(src, dst_hom, ransac_threshold_px=5.5)
    assert out_hom["gric"].family == "homography"
    assert out_hom["homography"].n_inliers > out_hom["affine"].n_inliers
    # Verify default fit_transform uses GRIC
    assert fit_transform(src, dst_hom, family="auto", ransac_threshold_px=5.5).family == "homography"


def test_fair_equivariance_pullbacks_are_exact():
    h_s, w_s, h_t, w_t = 1000, 1200, 600, 800
    H_true = np.array([[1.15, -0.08, 120.0], [0.07, 1.12, 85.0], [1e-5, -2e-5, 1.0]])

    # +7 deg small-angle rotation pullback
    M_rot = rot_angle_matrix(h_t, w_t, 7.0)
    H_rot_exact = H_true @ np.linalg.inv(M_rot)
    e_px, e_diag = equivariance_small_angle(H_true, H_rot_exact, h_s, w_s, h_t, w_t, angle_deg=7.0)
    assert e_px < 1e-8 and e_diag < 1e-10
    img = np.zeros((h_t, w_t), dtype=np.float32)
    assert rotate_small_angle(img, 7.0).shape == (h_t, w_t)

    # 5% symmetric interior crop pullback
    cropped, ky, kx = interior_crop(img, 0.05)
    assert cropped.shape == (h_t - 2 * ky, w_t - 2 * kx)
    H_crop_exact = H_true @ np.linalg.inv(interior_crop_matrix(ky, kx))
    ec_px, ec_diag = equivariance_interior_crop(H_true, H_crop_exact, h_s, w_s, h_t, w_t, ky, kx)
    assert ec_px < 1e-8 and ec_diag < 1e-10


def test_mask_border_correspondences_drops_only_band_points():
    a_xy = np.array([[100.0, 100.0], [100.0, 960.0], [200.0, 500.0], [300.0, 200.0]])
    b_xy = np.array([[100.0, 100.0], [100.0, 500.0], [200.0, 950.0], [300.0, 200.0]])
    corr = Correspondences(a_xy=a_xy, b_xy=b_xy, confidence=np.ones(4))
    masked = mask_border_correspondences(corr, "bottom", 80, "bottom", 80, h_s=1000, h_t=1000)
    assert len(masked) == 2
    assert np.allclose(masked.a_xy[:, 1], [100.0, 200.0])


def test_spatial_metrics_extended_is_symmetric_under_swap():
    rng = np.random.default_rng(3)
    src = rng.uniform(0, 1000, size=(200, 2))
    tgt = rng.uniform(0, 400, size=(200, 2))
    m1 = spatial_inlier_metrics_extended(src, tgt, 1000, 1000, 400, 400, s1=0.25, n_inliers=200)
    m2 = spatial_inlier_metrics_extended(tgt, src, 400, 400, 1000, 1000, s1=0.25, n_inliers=200)
    assert np.isclose(m1["grid8_max"], m2["grid8_max"])
    assert np.isclose(m1["hull_area_max"], m2["hull_area_max"])
    assert np.isclose(m1["s_grid_sym"], m2["s_grid_sym"])
    assert np.isclose(m1["n_inl_g"], m2["n_inl_g"])
    assert 0.0 < grid_occupancy(src, 1000, 1000, 8) <= 1.0


@pytest.mark.parametrize("style", MULTI_VENDOR_STYLES)
def test_multi_vendor_inject_and_v2_detector(style):
    rng = np.random.default_rng(7)
    base = rng.uniform(0.18, 0.82, size=(1024, 1280)).astype(np.float32)
    s_img, bh_s = inject_overlay(base, style, variant="src", seed=1)
    t_img, bh_t = inject_overlay(base[:600, :800], style, variant="tgt", seed=1)
    u8_s = np.clip(np.round(s_img * 255.0), 0, 255).astype(np.uint8)
    u8_t = np.clip(np.round(t_img * 255.0), 0, 255).astype(np.uint8)
    a_s, a_t = analyze_v2(u8_s), analyze_v2(u8_t)

    if style in ("velox_same", "zeiss_same", "zeiss_diff", "jeol_same", "tescan_3line"):
        assert "bottom" in a_s["band_edges"], f"v2 missed {style} on src: {a_s}"
        assert "bottom" in a_t["band_edges"], f"v2 missed {style} on tgt: {a_t}"
        rule = exact_crop_rule(a_s, a_t, margin_px=4)
        assert rule is not None and rule.side == "bottom"
        # Exact crop should be close to actual bar height (no 100 px over-cropping!)
        assert abs(rule.rows_src - bh_s) <= 16
        assert abs(rule.rows_tgt - bh_t) <= 16
    elif style in ("ctrl_blank", "ctrl_texture", "ctrl_shared_tex"):
        assert not a_s["band_edges"], f"v2 FP on {style} src: {a_s}"
        assert not a_t["band_edges"], f"v2 FP on {style} tgt: {a_t}"
    elif style == "interior_overlay":
        assert bh_s == 0 and bh_t == 0
        assert not a_s["band_edges"]  # interior scalebar is strictly outside edge band
