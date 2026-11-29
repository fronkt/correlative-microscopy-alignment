"""Robust transform estimation: MAGSAC++ wrapper for affine + homography."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

TransformFamily = Literal["affine", "homography", "auto"]
ModelSelector = Literal["gric", "legacy_bic"]


@dataclass
class EstimatedTransform:
    """Result of fitting a transform from b-frame to a-frame coords."""

    matrix: np.ndarray          # 3x3 (homography) or 2x3 (affine)
    family: Literal["affine", "homography"]
    inliers: np.ndarray         # (N,) bool mask over input correspondences
    residuals: np.ndarray       # (N,) per-point residual after fit (px)
    n_inliers: int
    mean_inlier_residual: float

    def as_3x3(self) -> np.ndarray:
        """Return the transform as a 3x3 matrix regardless of family."""
        if self.matrix.shape == (3, 3):
            return self.matrix.astype(np.float64)
        H = np.eye(3, dtype=np.float64)
        H[:2, :3] = self.matrix
        return H


def gric_score(
    residuals: np.ndarray,
    dof: int,
    ransac_threshold_px: float,
    manifold_dim: int = 2,
    ambient_dim: int = 4,
) -> float:
    """Torr (1998) Geometric Robust Information Criterion evaluated over ALL N correspondences.

    Unit-invariant and evaluated on the identical full correspondence set for competing models:
      GRIC = sum_{i=1}^N min(e_i^2 / sigma^2, 2*(r - d)) + d * N * ln(r) + k * ln(r * N)
    with sigma = ransac_threshold_px / 2 so truncation at e_i = 2*sigma coincides with the
    MAGSAC++ inlier threshold (cost = 4 for outliers; 4*(e_i/tau)^2 in [0, 4] for inliers).
    Lower is better.
    """
    res = np.asarray(residuals, dtype=np.float64)
    n = int(len(res))
    if n == 0:
        return float("inf")
    tau = max(1e-6, float(ransac_threshold_px))
    sigma = tau / 2.0
    cap = 2.0 * float(ambient_dim - manifold_dim)  # 4.0 for 2D affine/homography in R^4
    safe = np.where(np.isfinite(res), res, tau * 10.0)
    rho = np.minimum((safe / sigma) ** 2, cap)
    return float(
        rho.sum()
        + float(manifold_dim) * float(n) * math.log(float(ambient_dim))
        + float(dof) * math.log(float(ambient_dim * n))
    )


def legacy_bic_score(c: EstimatedTransform) -> float:
    """Historical Studies 1-3 heuristic: N_in * ln(r^2) + dof * ln(N_in) (kept for audit parity only)."""
    n = max(1, c.n_inliers)
    r2 = max(1e-6, c.mean_inlier_residual**2)
    dof = 8 if c.family == "homography" else 6
    return float(n * np.log(r2) + dof * np.log(n))


def _apply_h(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    ones = np.ones((xy.shape[0], 1), dtype=xy.dtype)
    hom = np.concatenate([xy, ones], axis=1)
    proj = hom @ H.T
    return proj[:, :2] / proj[:, 2:3]


def _residuals(M3x3: np.ndarray, src_xy: np.ndarray, dst_xy: np.ndarray) -> np.ndarray:
    pred = _apply_h(M3x3, src_xy)
    return np.linalg.norm(pred - dst_xy, axis=1)


def fit_all_models(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    ransac_threshold_px: float = 3.0,
    max_iters: int = 10_000,
    confidence: float = 0.999,
) -> dict[str, object]:
    """Fit both homography and affine via MAGSAC++ once, plus GRIC and legacy_bic selections."""
    if src_xy.shape != dst_xy.shape:
        raise ValueError(f"shape mismatch: {src_xy.shape} vs {dst_xy.shape}")
    if len(src_xy) < 4:
        raise ValueError(f"need >= 4 correspondences, got {len(src_xy)}")

    src = src_xy.astype(np.float32).reshape(-1, 1, 2)
    dst = dst_xy.astype(np.float32).reshape(-1, 1, 2)

    hom_est: EstimatedTransform | None = None
    aff_est: EstimatedTransform | None = None

    H, mask = cv2.findHomography(
        src,
        dst,
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=ransac_threshold_px,
        maxIters=max_iters,
        confidence=confidence,
    )
    if H is not None and mask is not None and np.all(np.isfinite(H)):
        mask_bool = mask.ravel().astype(bool)
        res = _residuals(H, src_xy, dst_xy)
        n_in = int(mask_bool.sum())
        inlier_mean = float(res[mask_bool].mean()) if n_in else float("inf")
        hom_est = EstimatedTransform(
            matrix=H.astype(np.float64),
            family="homography",
            inliers=mask_bool,
            residuals=res,
            n_inliers=n_in,
            mean_inlier_residual=inlier_mean,
        )

    A, mask = cv2.estimateAffine2D(
        src,
        dst,
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=ransac_threshold_px,
        maxIters=max_iters,
        confidence=confidence,
    )
    if A is not None and mask is not None and np.all(np.isfinite(A)):
        mask_bool = mask.ravel().astype(bool)
        A3 = np.eye(3, dtype=np.float64)
        A3[:2, :3] = A
        res = _residuals(A3, src_xy, dst_xy)
        n_in = int(mask_bool.sum())
        inlier_mean = float(res[mask_bool].mean()) if n_in else float("inf")
        aff_est = EstimatedTransform(
            matrix=A.astype(np.float64),
            family="affine",
            inliers=mask_bool,
            residuals=res,
            n_inliers=n_in,
            mean_inlier_residual=inlier_mean,
        )

    cands = [c for c in (hom_est, aff_est) if c is not None]
    if not cands:
        raise RuntimeError("transform estimation failed (no candidate found)")

    gric_hom = gric_score(hom_est.residuals, 8, ransac_threshold_px) if hom_est is not None else float("inf")
    gric_aff = gric_score(aff_est.residuals, 6, ransac_threshold_px) if aff_est is not None else float("inf")
    if hom_est is not None and aff_est is not None:
        gric_pick = hom_est if gric_hom < gric_aff else aff_est
        legacy_pick = min([hom_est, aff_est], key=legacy_bic_score)
    else:
        gric_pick = cands[0]
        legacy_pick = cands[0]

    return dict(
        homography=hom_est,
        affine=aff_est,
        gric=gric_pick,
        legacy_bic=legacy_pick,
        gric_hom=gric_hom,
        gric_aff=gric_aff,
    )


def fit_transform(
    src_xy: np.ndarray,
    dst_xy: np.ndarray,
    family: TransformFamily = "auto",
    ransac_threshold_px: float = 3.0,
    max_iters: int = 10_000,
    confidence: float = 0.999,
    selector: ModelSelector = "gric",
) -> EstimatedTransform:
    """Fit a robust transform mapping `src_xy` -> `dst_xy`.

    `src_xy` is the source side of the correspondence (e.g. target-frame
    points), `dst_xy` is the destination side (e.g. source-frame points);
    naming follows opencv convention.

    If `family="auto"`, both affine and homography are fit and selected via
    Torr's (1998) scale-invariant GRIC over the full correspondence set
    (`selector="gric"`, default) or the historical Studies 1-3 heuristic
    (`selector="legacy_bic"`).
    """
    if src_xy.shape != dst_xy.shape:
        raise ValueError(f"shape mismatch: {src_xy.shape} vs {dst_xy.shape}")
    if len(src_xy) < 4:
        raise ValueError(f"need >= 4 correspondences, got {len(src_xy)}")

    if family == "auto":
        res = fit_all_models(
            src_xy, dst_xy, ransac_threshold_px=ransac_threshold_px,
            max_iters=max_iters, confidence=confidence,
        )
        return res["gric"] if selector == "gric" else res["legacy_bic"]  # type: ignore[return-value]

    src = src_xy.astype(np.float32).reshape(-1, 1, 2)
    dst = dst_xy.astype(np.float32).reshape(-1, 1, 2)

    if family == "homography":
        H, mask = cv2.findHomography(
            src,
            dst,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=ransac_threshold_px,
            maxIters=max_iters,
            confidence=confidence,
        )
        if H is None or mask is None or not np.all(np.isfinite(H)):
            raise RuntimeError("transform estimation failed (no candidate found)")
        mask_bool = mask.ravel().astype(bool)
        res = _residuals(H, src_xy, dst_xy)
        n_in = int(mask_bool.sum())
        inlier_mean = float(res[mask_bool].mean()) if n_in else float("inf")
        return EstimatedTransform(
            matrix=H.astype(np.float64),
            family="homography",
            inliers=mask_bool,
            residuals=res,
            n_inliers=n_in,
            mean_inlier_residual=inlier_mean,
        )

    if family == "affine":
        A, mask = cv2.estimateAffine2D(
            src,
            dst,
            method=cv2.USAC_MAGSAC,
            ransacReprojThreshold=ransac_threshold_px,
            maxIters=max_iters,
            confidence=confidence,
        )
        if A is None or mask is None or not np.all(np.isfinite(A)):
            raise RuntimeError("transform estimation failed (no candidate found)")
        mask_bool = mask.ravel().astype(bool)
        A3 = np.eye(3, dtype=np.float64)
        A3[:2, :3] = A
        res = _residuals(A3, src_xy, dst_xy)
        n_in = int(mask_bool.sum())
        inlier_mean = float(res[mask_bool].mean()) if n_in else float("inf")
        return EstimatedTransform(
            matrix=A.astype(np.float64),
            family="affine",
            inliers=mask_bool,
            residuals=res,
            n_inliers=n_in,
            mean_inlier_residual=inlier_mean,
        )

    raise ValueError(f"unknown family: {family!r}")
