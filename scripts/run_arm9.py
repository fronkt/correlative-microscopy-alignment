"""Study 9 (Arm 9) GPU runner: Round-8 Tribunal fixes (A-01, A-04, A-07, A-08, A-12, A-13, A-14, A-15, A-16).

Strictly preserves frozen `src/cma/` (commit `ef69de6`) and `scripts/v7_detectors.py` (commit `27b3084`).
Uses fixed-affine MAGSAC++ (10,000 iterations, confidence 0.999) as the single unified model across all
cohorts, logs true `s1_conf = sum(conf[inliers])` separately from `s_inl = n_inliers / n_matches`, fixes
exact Velox ground-truth banner heights (144 px on 2192x2048, 288 px on 4384x4096), and covers:

Modules (`--modules`, default `9a_am187_unified,9b_table5_complete,9c_prosp126,9d_nist_serial`):
  9a_am187_unified : ALL 187 AmalgaMatch pairs under `raw` (10k iters, fixed affine) + `ocr_hybrid_tiled`
                     (for exact BarFree-114 5%-FPR calibration); Velox-66 (5 seeds for dense) across `raw`,
                     `known_vendor_192`, `known_vendor_prop` (148/292 px), `ocr_hybrid_tiled`, `blind_bot18`,
                     `blind_all15`, plus seed-0 `craft_unit_band`, `iter2_12`, `iter3_12`, `iter2_20`, `multi_h`,
                     and inline A-16 tau/certainty-floor ablations (`arm9_<bb>_9a_tau_ablation.csv`).
  9b_table5_complete: Complete fixed-affine Table 5 across Real-24 (+ inline A-16 ablations), Contrast-GT 35,
                     Real EBC-24, and ALL n=40 Floating-Logo pairs (`raw`, `iter2_12`, `iter3_12`, `iter2_20`,
                     `multi_h`, `ocr_hybrid_tiled`, `craft_unit_band`, `pair_static_p4`, `blind_bot18`).
  9c_prosp126      : End-to-end prospective lock prevention on ALL pairable unmodified real prospective pairs
                     (`prosp_nonov`, covering 123/126 opaque files incl. all Tiled & Combined under-crops) +
                     30 stratified warped prospective GT pairs (`prosp_warp`) across `raw`, `ocr_hybrid_tiled`,
                     `combined_ps_first`, `combined_tiled_first`, `craft_unit_band`, `blind_bot18`.
  9d_nist_serial   : Fixed-affine NIST serial-39 (`raw`, `pair_static_p4`, `pair_static_auto_ch2`) for
                     A-12 `H ~= H_frame` false-rejection baseline and A-04 auto 2D-region suppression check.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_baselines_A import RANSAC_PX, make_matcher  # noqa: E402
from v6_detectors import detect_ocr_hybrid_tiled  # noqa: E402
from v7_detectors import detect_pair_static_overlay  # noqa: E402

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.detectors import spatial_inlier_metrics_extended  # noqa: E402
from cma.estimators.consensus import fit_all_models  # noqa: E402
from cma.matchers.base import Correspondences  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import inject_overlay  # noqa: E402
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

DENSE_BACKBONES = {"ma_roma", "romav2", "minima_roma"}
# Nominal internal matcher long side (for matcher-px tau scaling in A-16)
MATCHER_INTERNAL_SIDE = {
    "minima_sp_lg": 1024.0,
    "minima_loftr": 840.0,
    "romav2": 560.0,
    "ma_roma": 560.0,
    "minima_roma": 560.0,
}

FIELDS = [
    "module", "dataset", "vendor", "pair_id", "overlap_status", "backbone", "treatment", "seed",
    "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    "ret_area_s", "ret_area_t", "gt_bar_h_src", "gt_bar_h_tgt",
    "det_flag_s", "det_flag_t", "det_mode", "crop_side", "rows_src", "rows_tgt", "mask_area_frac",
    "n_matches_raw", "n_matches", "n_inliers_aff", "valid_fit",
    "mu_ed_aff", "med_ed_aff", "mu_ed_aff_pct_diag", "mu_ed_hom", "mu_ed_gric", "gric_family",
    "s1_conf", "s_inl", "mean_conf_inliers", "mean_inlier_residual", "hull_area_tgt_frac",
    "f_border_12", "f_border_15", "f_border_18", "f_border_20",
    "f_inl_gtbar_any", "f_inl_gtbar_both", "frame_lock_err_px",
    "runtime_fwd_s", "status", "error", "error_kind", "git_commit",
]

TAU_FIELDS = [
    "dataset", "pair_id", "backbone", "ablation", "tau_px", "conf_floor",
    "n_matches_in", "n_inliers_aff", "valid_fit", "mu_ed_aff", "mu_ed_aff_pct_diag",
    "frame_lock_err_px", "f_inl_gtbar_both", "s1_conf",
]


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _fmt(v, nd: int = 6) -> str:
    if v is None:
        return ""
    if isinstance(v, (int, np.integer, bool)):
        return str(int(v))
    if isinstance(v, str):
        return v
    fv = float(v)
    if math.isnan(fv):
        return "nan"
    if math.isinf(fv):
        return "inf" if fv > 0 else "-inf"
    return f"{fv:.{nd}f}"


def _classify_err(exc: Exception) -> str:
    msg = str(exc).lower()
    if "correspondences" in msg or "transform estimation failed" in msg or "need >= 4" in msg:
        return "matcher_insufficient"
    return "infrastructure"


def _to_u8(im: np.ndarray) -> np.ndarray:
    a = np.asarray(im, dtype=np.float32)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    if a.max() <= 1.5:
        a = a * 255.0
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def _to_f32_rgb(u8: np.ndarray) -> np.ndarray:
    f = u8.astype(np.float32) / 255.0
    return np.repeat(f[..., None], 3, axis=2) if f.ndim == 2 else f


def velox_gt_bar_h(h: int, subclass_or_pid: str) -> int:
    if "MoTaTiZrHf" not in str(subclass_or_pid):
        return 0
    if h >= 4000:
        return 288
    if h >= 2150:
        return 144
    return int(round(h * (144.0 / 2192.0)))


def _open_csv(path: Path, fieldnames: list[str], key_cols: tuple[str, ...]):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done.add(tuple(r.get(c, "") for c in key_cols))
    need_hdr = not path.exists() or path.stat().st_size == 0
    fp = path.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(fp, fieldnames=fieldnames)
    if need_hdr:
        w.writeheader()
        fp.flush()
    return fp, w, done


def _apply_crop(im_s: np.ndarray, im_t: np.ndarray, crop_spec: tuple[str, int, int, int, int]):
    """Apply crop_spec = (side, rows_s, rows_t, dx_s, dy_s) where side in {'none','bottom','top','all'}.

    Returns (s_crop, t_crop, offset_s=(ox_s, oy_s), offset_t=(ox_t, oy_t)) mapping cropped coords -> original coords.
    """
    side, rs, rt, cs, ct = crop_spec
    hs, ws = im_s.shape[:2]
    ht, wt = im_t.shape[:2]
    if side == "none" or (rs == 0 and rt == 0 and cs == 0 and ct == 0):
        return im_s, im_t, (0, 0), (0, 0)
    if side == "bottom":
        sc = im_s[: max(32, hs - rs), :] if rs > 0 else im_s
        tc = im_t[: max(32, ht - rt), :] if rt > 0 else im_t
        return sc, tc, (0, 0), (0, 0)
    if side == "top":
        ys = min(rs, hs - 32) if rs > 0 else 0
        yt = min(rt, ht - 32) if rt > 0 else 0
        return im_s[ys:, :], im_t[yt:, :], (0, ys), (0, yt)
    if side == "all":
        ys, xs = min(rs, (hs - 32) // 2), min(cs, (ws - 32) // 2)
        yt, xt = min(rt, (ht - 32) // 2), min(ct, (wt - 32) // 2)
        sc = im_s[ys : hs - ys, xs : ws - xs]
        tc = im_t[yt : ht - yt, xt : wt - xt]
        return sc, tc, (xs, ys), (xt, yt)
    raise ValueError(f"Unknown crop side: {side}")


def _uncrop_H(H_crop: np.ndarray, off_s: tuple[int, int], off_t: tuple[int, int]) -> np.ndarray:
    """Convert H mapping cropped_tgt -> cropped_src back to original full-frame coordinates."""
    Ts = np.array([[1.0, 0.0, float(off_s[0])], [0.0, 1.0, float(off_s[1])], [0.0, 0.0, 1.0]], dtype=np.float64)
    Tt_inv = np.array([[1.0, 0.0, -float(off_t[0])], [0.0, 1.0, -float(off_t[1])], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Ts @ H_crop.astype(np.float64) @ Tt_inv


def _border_frac_at(inl_src: np.ndarray, inl_tgt: np.ndarray, hs: int, ws: int, ht: int, wt: int, frac: float) -> float:
    if len(inl_src) == 0:
        return 1.0
    xs, ys = inl_src[:, 0], inl_src[:, 1]
    xt, yt = inl_tgt[:, 0], inl_tgt[:, 1]
    top = ((ys < frac * hs) & (yt < frac * ht)).mean()
    bot = ((ys >= (1.0 - frac) * hs) & (yt >= (1.0 - frac) * ht)).mean()
    lft = ((xs < frac * ws) & (xt < frac * wt)).mean()
    rgt = ((xs >= (1.0 - frac) * ws) & (xt >= (1.0 - frac) * wt)).mean()
    return float(max(top, bot, lft, rgt))


def _frame_lock_err(H_crop: np.ndarray, h_se: int, w_se: int, h_te: int, w_te: int) -> float:
    xs = np.linspace(0.05 * w_te, 0.95 * w_te, 5)
    ys = np.linspace(0.05 * h_te, 0.95 * h_te, 5)
    gx, gy = np.meshgrid(xs, ys)
    grid_t = np.stack([gx.ravel(), gy.ravel()], axis=1)
    proj = project(H_crop, grid_t)
    ref_s = np.stack([grid_t[:, 0] * (w_se / max(w_te, 1)), grid_t[:, 1] * (h_se / max(h_te, 1))], axis=1)
    return float(np.mean(np.linalg.norm(proj - ref_s, axis=1)))


def _gt_banner_inlier_fracs(
    inl_src: np.ndarray, inl_tgt: np.ndarray, hs_orig: int, ht_orig: int,
    bar_h_src: int, bar_h_tgt: int, off_s: tuple[int, int], off_t: tuple[int, int],
) -> tuple[float, float]:
    """Exact ground-truth banner inlier fractions in ORIGINAL full-frame pixel coordinates."""
    if len(inl_src) == 0 or (bar_h_src <= 0 and bar_h_tgt <= 0):
        return 0.0, 0.0
    ys = inl_src[:, 1] + float(off_s[1])
    yt = inl_tgt[:, 1] + float(off_t[1])
    in_s = (ys >= (hs_orig - bar_h_src)) if bar_h_src > 0 else np.zeros(len(ys), dtype=bool)
    in_t = (yt >= (ht_orig - bar_h_tgt)) if bar_h_tgt > 0 else np.zeros(len(yt), dtype=bool)
    return float((in_s | in_t).mean()), float((in_s & in_t).mean())


def _hull_area_frac(pts: np.ndarray, h: int, w: int) -> float:
    if len(pts) < 3:
        return 0.0
    try:
        hull = cv2.convexHull(pts.astype(np.float32))
        return float(cv2.contourArea(hull)) / float(max(h * w, 1))
    except Exception:
        return 0.0


def _fit_affine_direct(corr: Correspondences, tau_px: float = RANSAC_PX, max_iters: int = 10_000):
    """Fixed-affine MAGSAC++ fit (returns (H_3x3, inl_bool_mask) or (None, None))."""
    if len(corr) < 4:
        return None, None
    M, mk = cv2.estimateAffine2D(
        corr.b_xy.reshape(-1, 1, 2).astype(np.float32),
        corr.a_xy.reshape(-1, 1, 2).astype(np.float32),
        method=cv2.USAC_MAGSAC,
        ransacReprojThreshold=float(tau_px),
        maxIters=int(max_iters),
        confidence=0.999,
    )
    if M is None or mk is None or not np.all(np.isfinite(M)):
        return None, None
    H = np.vstack([M.astype(np.float64), [0.0, 0.0, 1.0]])
    return H, mk.ravel().astype(bool)


def _eval_affine_fit(
    corr: Correspondences, H_aff: np.ndarray, inl: np.ndarray,
    off_s: tuple[int, int], off_t: tuple[int, int],
    hs_orig: int, ht_orig: int, h_se: int, w_se: int, h_te: int, w_te: int,
    bar_h_src: int, bar_h_tgt: int, src_gt, tgt_gt, orig_hw, dt: float,
    n_matches_raw: int, mu_hom: float | None = None, mu_gric: float | None = None, gric_fam: str = "",
) -> dict:
    n_inl = int(inl.sum())
    inl_src = corr.a_xy[inl] if n_inl > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_tgt = corr.b_xy[inl] if n_inl > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_conf = corr.confidence[inl] if n_inl > 0 else np.zeros(0, dtype=np.float64)

    # Exact s1_conf = sum of inlier confidences (A-01 fix!) AND s_inl = inlier ratio!
    s1_conf = float(np.sum(inl_conf)) if n_inl > 0 else 0.0
    s_inl = float(n_inl) / float(max(len(corr), 1))
    mean_conf = float(np.mean(inl_conf)) if n_inl > 0 else 0.0
    if n_inl > 0:
        proj_inl = project(H_aff, inl_tgt)
        mean_res = float(np.mean(np.linalg.norm(proj_inl - inl_src, axis=1)))
    else:
        mean_res = float("inf")

    fr_err = _frame_lock_err(H_aff, h_se, w_se, h_te, w_te)
    gb_any, gb_both = _gt_banner_inlier_fracs(inl_src, inl_tgt, hs_orig, ht_orig, bar_h_src, bar_h_tgt, off_s, off_t)

    mu_aff = med_aff = pct_diag = None
    if src_gt is not None and tgt_gt is not None:
        H_orig = _uncrop_H(H_aff, off_s, off_t)
        m = registration_metrics(project(H_orig, tgt_gt), src_gt)
        mu_aff, med_aff = float(m.mu_err), float(m.med_err)
        hs0, ws0 = orig_hw if orig_hw is not None else (hs_orig, w_se)
        pct_diag = 100.0 * mu_aff / math.hypot(hs0, ws0)

    return dict(
        n_matches_raw=int(n_matches_raw), n_matches=int(len(corr)), n_inliers_aff=n_inl, valid_fit=1,
        mu_ed_aff=_fmt(mu_aff, 4), med_ed_aff=_fmt(med_aff, 4), mu_ed_aff_pct_diag=_fmt(pct_diag, 4),
        mu_ed_hom=_fmt(mu_hom, 4), mu_ed_gric=_fmt(mu_gric, 4), gric_family=gric_fam,
        s1_conf=_fmt(s1_conf, 4), s_inl=_fmt(s_inl, 6),
        mean_conf_inliers=_fmt(mean_conf, 6), mean_inlier_residual=_fmt(mean_res, 4),
        hull_area_tgt_frac=_fmt(_hull_area_frac(inl_tgt, h_te, w_te), 5),
        f_border_12=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.12), 5),
        f_border_15=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.15), 5),
        f_border_18=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.18), 5),
        f_border_20=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.20), 5),
        f_inl_gtbar_any=_fmt(gb_any, 5), f_inl_gtbar_both=_fmt(gb_both, 5),
        frame_lock_err_px=_fmt(fr_err, 4),
        runtime_fwd_s=_fmt(dt, 4), status="ok", error="", error_kind="",
    )


def _filter_corr_by_mask(corr: Correspondences, mask_2d: np.ndarray) -> Correspondences:
    hm, wm = mask_2d.shape[:2]
    ys = np.clip(np.round(corr.a_xy[:, 1]).astype(int), 0, hm - 1)
    xs = np.clip(np.round(corr.a_xy[:, 0]).astype(int), 0, wm - 1)
    yt = np.clip(np.round(corr.b_xy[:, 1]).astype(int), 0, hm - 1)
    xt = np.clip(np.round(corr.b_xy[:, 0]).astype(int), 0, wm - 1)
    keep = (mask_2d[ys, xs] == 0) & (mask_2d[yt, xt] == 0)
    return Correspondences(corr.a_xy[keep], corr.b_xy[keep], corr.confidence[keep])


def _run_fit_v9(
    matcher, s_in: np.ndarray, t_in: np.ndarray, crop_spec: tuple[str, int, int, int, int], seed_int: int,
    hs_orig: int, ht_orig: int, bar_h_src: int, bar_h_tgt: int,
    src_gt=None, tgt_gt=None, orig_hw=None, max_iters: int = 10_000,
    mask_2d: np.ndarray | None = None,
    corr_memo: dict | None = None,
    return_post_variants: bool = False,
) -> tuple[dict, dict[str, dict], Correspondences | None, tuple[int, int], tuple[int, int]]:
    """Run matcher + fixed-affine MAGSAC++ (10k iters); optionally return iter2_12, iter3_12, iter2_20, multi_h."""
    se, te, off_s, off_t = _apply_crop(s_in, t_in, crop_spec)
    h_se, w_se = se.shape[:2]
    h_te, w_te = te.shape[:2]
    base_geom = dict(
        h_s_eff=h_se, w_s_eff=w_se, h_t_eff=h_te, w_t_eff=w_te,
        ret_area_s=_fmt((h_se * w_se) / max(hs_orig * s_in.shape[1], 1), 4),
        ret_area_t=_fmt((h_te * w_te) / max(ht_orig * t_in.shape[1], 1), 4),
    )
    mk = (crop_spec, seed_int)
    dt = 0.0
    post_outs: dict[str, dict] = {}
    try:
        if corr_memo is not None and mk in corr_memo:
            corr, dt = corr_memo[mk]
        else:
            seed_everything(seed_int)
            t0 = time.perf_counter()
            corr = matcher.match(se, te)
            dt = time.perf_counter() - t0
            if corr_memo is not None:
                corr_memo[mk] = (corr, dt)

        n_raw = int(len(corr))
        corr_use = _filter_corr_by_mask(corr, mask_2d) if mask_2d is not None else corr
        if len(corr_use) < 4:
            raise ValueError(f"only {len(corr_use)} correspondences")

        # Primary fit via fit_all_models so affine uses exact frozen consensus settings + logs hom/gric diagnostics
        fits = fit_all_models(corr_use.b_xy, corr_use.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=max_iters, confidence=0.999)
        est_aff = fits.get("affine")
        if est_aff is None:
            H_aff, inl_aff = _fit_affine_direct(corr_use, tau_px=RANSAC_PX, max_iters=max_iters)
            if H_aff is None:
                raise ValueError("affine estimation failed")
        else:
            H_aff = est_aff.as_3x3()
            inl_aff = np.asarray(est_aff.inliers, dtype=bool)

        mu_hom = mu_gric = None
        gric_fam = fits["gric"].family if "gric" in fits and fits["gric"] is not None else ""
        if src_gt is not None and tgt_gt is not None:
            if fits.get("homography") is not None:
                mu_hom = float(registration_metrics(project(_uncrop_H(fits["homography"].as_3x3(), off_s, off_t), tgt_gt), src_gt).mu_err)
            if fits.get("gric") is not None:
                mu_gric = float(registration_metrics(project(_uncrop_H(fits["gric"].as_3x3(), off_s, off_t), tgt_gt), src_gt).mu_err)

        out = {**base_geom, **_eval_affine_fit(
            corr_use, H_aff, inl_aff, off_s, off_t, hs_orig, ht_orig, h_se, w_se, h_te, w_te,
            bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, dt, n_raw, mu_hom, mu_gric, gric_fam,
        )}

        if return_post_variants:
            # 1) iter2_12 & iter3_12 (12% border strip)
            cur_c, cur_H, cur_inl, cur_out = corr_use, H_aff, inl_aff, dict(out)
            for p_idx, pname in ((2, "iter2_12"), (3, "iter3_12")):
                fb12 = float(cur_out["f_border_12"]) if cur_out.get("valid_fit") else 0.0
                if cur_out.get("valid_fit") and fb12 > 0.50:
                    rem = ~cur_inl
                    if int(rem.sum()) >= 4:
                        cur_c = Correspondences(cur_c.a_xy[rem], cur_c.b_xy[rem], cur_c.confidence[rem])
                        H2, inl2 = _fit_affine_direct(cur_c, tau_px=RANSAC_PX, max_iters=max_iters)
                        if H2 is not None:
                            cur_H, cur_inl = H2, inl2
                            cur_out = {**base_geom, **_eval_affine_fit(
                                cur_c, cur_H, cur_inl, off_s, off_t, hs_orig, ht_orig, h_se, w_se, h_te, w_te,
                                bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, dt, n_raw,
                            )}
                        else:
                            cur_out = {**base_geom, "valid_fit": 0, "status": "failed", "error": "strip affine failed", "error_kind": "matcher_insufficient"}
                    else:
                        cur_out = {**base_geom, "valid_fit": 0, "status": "failed", "error": "<4 corr after strip", "error_kind": "matcher_insufficient"}
                post_outs[pname] = dict(cur_out)

            # 2) iter2_20 (20% border margin — A-15)
            fb20 = float(out["f_border_20"])
            if fb20 > 0.50:
                rem = ~inl_aff
                if int(rem.sum()) >= 4:
                    c20 = Correspondences(corr_use.a_xy[rem], corr_use.b_xy[rem], corr_use.confidence[rem])
                    H20, inl20 = _fit_affine_direct(c20, tau_px=RANSAC_PX, max_iters=max_iters)
                    if H20 is not None:
                        post_outs["iter2_20"] = {**base_geom, **_eval_affine_fit(
                            c20, H20, inl20, off_s, off_t, hs_orig, ht_orig, h_se, w_se, h_te, w_te,
                            bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, dt, n_raw,
                        )}
                    else:
                        post_outs["iter2_20"] = {**base_geom, "valid_fit": 0, "status": "failed", "error": "iter2_20 failed", "error_kind": "matcher_insufficient"}
                else:
                    post_outs["iter2_20"] = {**base_geom, "valid_fit": 0, "status": "failed", "error": "<4 corr after 20% strip", "error_kind": "matcher_insufficient"}
            else:
                post_outs["iter2_20"] = dict(out)

            # 3) Standard sequential multi-model estimator (multi_h: peel up to 4 disjoint models,
            #    pick highest-inlier model that is neither frame-locked (<=5 px) nor border-concentrated (fb18>0.50))
            models = [(corr_use, H_aff, inl_aff, int(inl_aff.sum()), float(out["frame_lock_err_px"]), float(out["f_border_18"]))]
            rem_c = corr_use
            last_inl = inl_aff
            for _ in range(3):
                rem = ~last_inl
                if int(rem.sum()) < 4:
                    break
                rem_c = Correspondences(rem_c.a_xy[rem], rem_c.b_xy[rem], rem_c.confidence[rem])
                Hm, inlm = _fit_affine_direct(rem_c, tau_px=RANSAC_PX, max_iters=max_iters)
                if Hm is None or int(inlm.sum()) < 4:
                    break
                fr_m = _frame_lock_err(Hm, h_se, w_se, h_te, w_te)
                fb18_m = _border_frac_at(rem_c.a_xy[inlm], rem_c.b_xy[inlm], h_se, w_se, h_te, w_te, 0.18)
                models.append((rem_c, Hm, inlm, int(inlm.sum()), fr_m, fb18_m))
                last_inl = inlm
            clean_m = [m for m in models if (m[4] > 5.0 and m[5] <= 0.50)]
            chosen = max(clean_m, key=lambda x: x[3]) if clean_m else models[0]
            post_outs["multi_h"] = {**base_geom, **_eval_affine_fit(
                chosen[0], chosen[1], chosen[2], off_s, off_t, hs_orig, ht_orig, h_se, w_se, h_te, w_te,
                bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, dt, n_raw,
            )}

        return out, post_outs, corr_use, off_s, off_t
    except Exception as e:
        fail = {**base_geom, "valid_fit": 0, "status": "failed", "error": str(e)[:220], "error_kind": _classify_err(e)}
        if return_post_variants:
            for k in ("iter2_12", "iter3_12", "iter2_20", "multi_h"):
                post_outs[k] = dict(fail)
        return fail, post_outs, None, off_s, off_t


def _run_tau_ablations(
    w_tau, done_tau, dataset: str, pid: str, backbone: str, corr: Correspondences | None,
    off_s: tuple[int, int], off_t: tuple[int, int],
    hs_orig: int, ws_orig: int, ht_orig: int, wt_orig: int,
    bar_h_src: int, bar_h_tgt: int, src_gt, tgt_gt, orig_hw,
) -> None:
    """Inline A-16 ablations on raw correspondences (ZERO extra GPU forward passes!)."""
    if corr is None or len(corr) < 4:
        return
    diag = math.hypot(hs_orig, ws_orig)
    int_side = MATCHER_INTERNAL_SIDE.get(backbone, 840.0)
    tau_mpx = max(2.0, 2.0 * (max(hs_orig, ws_orig) / int_side))  # 2.0 matcher px scaled to native px
    tau_diag = max(2.0, 0.0025 * diag)  # 0.25% image diagonal

    specs = [
        ("native_5p5px", 5.5, 0.0),
        ("matcher_2p0px", tau_mpx, 0.0),
        ("diag_0p25pct", tau_diag, 0.0),
    ]
    if backbone in DENSE_BACKBONES:
        specs.extend([
            ("dense_conf_0p25", 5.5, 0.25),
            ("dense_conf_0p50", 5.5, 0.50),
        ])
    for ab_name, tau_v, cf in specs:
        if (dataset, pid, backbone, ab_name) in done_tau:
            continue
        if cf > 0.0:
            keep = corr.confidence >= cf
            c_in = Correspondences(corr.a_xy[keep], corr.b_xy[keep], corr.confidence[keep])
        else:
            c_in = corr
        H_a, inl_a = _fit_affine_direct(c_in, tau_px=tau_v, max_iters=10_000)
        if H_a is None:
            w_tau.writerow(dict(
                dataset=dataset, pair_id=pid, backbone=backbone, ablation=ab_name,
                tau_px=_fmt(tau_v, 3), conf_floor=_fmt(cf, 2), n_matches_in=len(c_in),
                n_inliers_aff=0, valid_fit=0, mu_ed_aff="", mu_ed_aff_pct_diag="",
                frame_lock_err_px="", f_inl_gtbar_both="", s1_conf="",
            ))
            continue
        ev = _eval_affine_fit(
            c_in, H_a, inl_a, off_s, off_t, hs_orig, ht_orig, hs_orig, ws_orig, ht_orig, wt_orig,
            bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, 0.0, len(corr),
        )
        w_tau.writerow(dict(
            dataset=dataset, pair_id=pid, backbone=backbone, ablation=ab_name,
            tau_px=_fmt(tau_v, 3), conf_floor=_fmt(cf, 2), n_matches_in=len(c_in),
            n_inliers_aff=ev["n_inliers_aff"], valid_fit=1, mu_ed_aff=ev["mu_ed_aff"],
            mu_ed_aff_pct_diag=ev["mu_ed_aff_pct_diag"], frame_lock_err_px=ev["frame_lock_err_px"],
            f_inl_gtbar_both=ev["f_inl_gtbar_both"], s1_conf=ev["s1_conf"],
        ))


def _interior_max_ncc(s: np.ndarray, t: np.ndarray) -> float:
    H, W = s.shape[:2]
    y0, y1, x0, x1 = int(0.24 * H), int(0.76 * H), int(0.08 * W), int(0.92 * W)
    st = max(1, max(H, W) // 512)
    si, ti = s[y0:y1:st, x0:x1:st].astype(np.float32), t[y0:y1:st, x0:x1:st].astype(np.float32)
    s0, t0 = si - si.mean(), ti - ti.mean()
    den = float(np.linalg.norm(s0) * np.linalg.norm(t0))
    na = abs(float(np.sum(s0 * t0)) / den) if den > 1e-6 else 0.0
    gs = np.hypot(cv2.Sobel(si, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(si, cv2.CV_32F, 0, 1, ksize=3))
    gt = np.hypot(cv2.Sobel(ti, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ti, cv2.CV_32F, 0, 1, ksize=3))
    gs0, gt0 = gs - gs.mean(), gt - gt.mean()
    gden = float(np.linalg.norm(gs0) * np.linalg.norm(gt0))
    ng = float(np.sum(gs0 * gt0) / gden) if gden > 1e-6 else 0.0
    return max(na, ng)


def _detect_rule_v9(
    u8_s: np.ndarray, u8_t: np.ndarray, trt: str, gt_bs: int = 0, gt_bt: int = 0,
    det_cache: dict | None = None, ckey: str = "", craft_cache: dict | None = None,
    craft_keys: tuple[str, str] = ("", ""),
):
    """Return (crop_spec=(side, rs, rt, cs, ct), mask_2d|None, ds, dt, mode_str, mask_area_frac)."""
    hs, ws = u8_s.shape[:2]
    ht, wt = u8_t.shape[:2]
    if trt == "raw":
        return ("none", 0, 0, 0, 0), None, 0, 0, "raw", 0.0
    if trt == "clean_cgt":
        return ("bottom", gt_bs, gt_bt, 0, 0), None, int(gt_bs > 0), int(gt_bt > 0), "clean_cgt", 0.0
    if trt == "known_vendor_192":
        return ("bottom", 192, 192, 0, 0), None, 1, 1, "known_vendor_192", round(0.5 * (192 / hs + 192 / ht), 4)
    if trt == "known_vendor_prop":
        rs = (gt_bs + 4) if gt_bs > 0 else 0
        rt = (gt_bt + 4) if gt_bt > 0 else 0
        side = "bottom" if (rs > 0 or rt > 0) else "none"
        return (side, rs, rt, 0, 0), None, int(rs > 0), int(rt > 0), "known_vendor_prop", round(0.5 * (rs / hs + rt / ht), 4)
    if trt == "blind_bot18":
        rs, rt = int(round(0.18 * hs)), int(round(0.18 * ht))
        return ("bottom", rs, rt, 0, 0), None, 1, 1, "blind_bot18", 0.18
    if trt == "blind_all15":
        rs, cs = int(round(0.15 * hs)), int(round(0.15 * ws))
        rt, ct = int(round(0.15 * ht)), int(round(0.15 * wt))
        return ("all", rs, rt, cs, ct), None, 1, 1, "blind_all15", round(1.0 - 0.70 * 0.70, 4)

    if trt == "craft_unit_band":
        ks, kt = craft_keys
        cs_d = (craft_cache or {}).get(ks, {}).get("unit_band", {})
        ct_d = (craft_cache or {}).get(kt, {}).get("unit_band", {})
        ds, dt_f = int(bool(cs_d.get("det"))), int(bool(ct_d.get("det")))
        rs = int(cs_d.get("crop_h", 0)) if ds else 0
        rt = int(ct_d.get("crop_h", 0)) if dt_f else 0
        ss = str(cs_d.get("side", "")) if ds else ""
        st = str(ct_d.get("side", "")) if dt_f else ""
        if ds and dt_f and ss == st:
            side = ss
        elif ds and not dt_f:
            side, rt = ss, 0
        elif dt_f and not ds:
            side, rs = st, 0
        else:
            side, rs, rt = "none", 0, 0
        af = round(0.5 * (rs / hs + rt / ht), 4)
        return (side, rs, rt, 0, 0), None, ds, dt_f, f"craft_unit({cs_d.get('mode','none')}|{ct_d.get('mode','none')})", af

    if trt == "ocr_hybrid_tiled":
        fk = f"{ckey}|ocr_hybrid_tiled" if ckey else ""
        if det_cache is not None and fk in det_cache:
            c = det_cache[fk]
            return (c["side"] or "none", int(c["rs"]), int(c["rt"]), 0, 0), None, int(c["ds"]), int(c["dt"]), str(c["m"]), float(c["af"])
        rs_r, rt_r = detect_ocr_hybrid_tiled(u8_s), detect_ocr_hybrid_tiled(u8_t)
        side, rs, rt = "none", 0, 0
        if rs_r.detected and rt_r.detected and rs_r.side == rt_r.side:
            side, rs, rt = rs_r.side, int(rs_r.crop_h_px), int(rt_r.crop_h_px)
        elif rs_r.detected and not rt_r.detected:
            side, rs = rs_r.side, int(rs_r.crop_h_px)
        elif rt_r.detected and not rs_r.detected:
            side, rt = rt_r.side, int(rt_r.crop_h_px)
        af = round(0.5 * (rs / hs + rt / ht), 4)
        m_str = f"{rs_r.mode}|{rt_r.mode}"
        if det_cache is not None and fk:
            det_cache[fk] = dict(side=side, rs=rs, rt=rt, ds=int(rs_r.detected), dt=int(rt_r.detected), m=m_str, af=af)
        return (side, rs, rt, 0, 0), None, int(rs_r.detected), int(rt_r.detected), m_str, af

    if trt in ("pair_static_p4", "pair_static_auto_ch2", "combined_ps_first", "combined_tiled_first"):
        pr = detect_pair_static_overlay(u8_s, u8_t)
        ps_ok = bool(pr.detected)
        if trt == "pair_static_auto_ch2" and ps_ok and pr.mode != "static_band":
            if _interior_max_ncc(u8_s, u8_t) >= 0.25:
                ps_ok = False
        if trt in ("pair_static_p4", "pair_static_auto_ch2"):
            if ps_ok and pr.raw_h_px > 0:
                return (pr.side, int(pr.crop_h_px), int(pr.crop_h_px), 0, 0), None, 1, 1, f"ps_band_{pr.side}", float(pr.mask_area_frac)
            if ps_ok and pr.mask_2d is not None:
                m2d = cv2.dilate(pr.mask_2d.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
                return ("none", 0, 0, 0, 0), m2d, 1, 1, f"ps_2d_{pr.mode}", round(float(m2d.mean()), 4)
            return ("none", 0, 0, 0, 0), None, 0, 0, "ps_none", 0.0
        if trt == "combined_ps_first":
            if pr.detected and pr.raw_h_px > 0:
                return (pr.side, int(pr.crop_h_px), int(pr.crop_h_px), 0, 0), None, 1, 1, f"ps_first_band_{pr.side}", float(pr.mask_area_frac)
            return _detect_rule_v9(u8_s, u8_t, "ocr_hybrid_tiled", det_cache=det_cache, ckey=ckey)
        if trt == "combined_tiled_first":
            oc_spec, _, ds, dt_f, m_o, af_o = _detect_rule_v9(u8_s, u8_t, "ocr_hybrid_tiled", det_cache=det_cache, ckey=ckey)
            if ds and dt_f:
                return oc_spec, None, ds, dt_f, f"tiled_first({m_o})", af_o
            if pr.detected and pr.raw_h_px > 0:
                return (pr.side, int(pr.crop_h_px), int(pr.crop_h_px), 0, 0), None, 1, 1, f"tiled_fallback_ps_{pr.side}", float(pr.mask_area_frac)
            return oc_spec, None, ds, dt_f, f"tiled_partial({m_o})", af_o

    raise ValueError(f"Unknown treatment {trt}")


def _make_row(base: dict, met: dict) -> dict:
    row = {k: "" for k in FIELDS}
    row.update(base)
    row.update(met)
    return row


def main() -> None:
    cv2.setNumThreads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--modules", default="9a_am187_unified,9b_table5_complete,9c_prosp126,9d_nist_serial")
    ap.add_argument("--arm6-data", type=Path, required=True)
    ap.add_argument("--ebc-data", type=Path, required=True)
    ap.add_argument("--prosp126-data", type=Path, required=True)
    ap.add_argument("--amalgamatch-root", type=Path, required=True)
    ap.add_argument("--external-root", type=Path, required=True)
    ap.add_argument("--craft-cache", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mods = {m.strip() for m in args.modules.split(",") if m.strip()}
    lim = args.limit if args.limit > 0 else None
    commit = git_commit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_p = args.out_dir / "arm9_det_cache.json"
    det_cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else {}
    craft_cache = json.loads(args.craft_cache.read_text(encoding="utf-8")) if args.craft_cache.is_file() else {}

    def _flush_cache():
        tmp = cache_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(det_cache), encoding="utf-8")
        tmp.replace(cache_p)

    matcher = make_matcher(args.backbone, device=args.device)
    t_all = time.perf_counter()

    # Shared tau ablation CSV for A-16
    fp_tau, w_tau, done_tau = _open_csv(
        args.out_dir / f"arm9_{args.backbone}_tau_ablation.csv", TAU_FIELDS,
        ("dataset", "pair_id", "backbone", "ablation"),
    )

    need_am = bool({"9a_am187_unified", "9b_table5_complete"} & mods)
    need_ext = bool({"9d_nist_serial"} & mods)
    am_loader = AmalgaMatchLoader(args.amalgamatch_root) if need_am else None
    ext_loader = MaterialsPoolLoader(args.external_root) if need_ext else None
    am_by_id = {r.pair_id: r for r in am_loader.records} if am_loader else {}
    ext_by_id = {r.pair_id: r for r in ext_loader.records} if ext_loader else {}
    am_cache: OrderedDict[str, object] = OrderedDict()
    ext_cache: OrderedDict[str, object] = OrderedDict()

    def get_pair(ds: str, pid: str):
        cache = am_cache if ds == "amalgamatch" else ext_cache
        if pid in cache:
            cache.move_to_end(pid)
            return cache[pid]
        loader = am_loader if ds == "amalgamatch" else ext_loader
        rmap = am_by_id if ds == "amalgamatch" else ext_by_id
        while len(cache) >= 2:
            cache.popitem(last=False)
            gc.collect()
        val = loader.load_pair(rmap[pid])
        cache[pid] = val
        return val

    # =========================================================================
    # 9A: Unified 10k-iter Fixed-Affine AM-187 + Velox-66 Multi-Seed & Templates
    # =========================================================================
    if "9a_am187_unified" in mods:
        inv_am = pd.read_csv(ROOT / "results/arm7/amalgamatch_187_inventory.csv").set_index("pair_id")
        fp, w, done = _open_csv(args.out_dir / f"arm9_{args.backbone}_9a_am187.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))

        all_recs = am_loader.records
        if lim is not None:
            v_first = [r for r in all_recs if str(inv_am.loc[r.pair_id, "overlay_class"]) == "velox_bottom_banner"]
            other = [r for r in all_recs if r not in v_first]
            recs = (v_first[:lim] + other[:lim])
        else:
            recs = all_recs
        print(f"[arm9:9a] backbone={args.backbone} AM pairs={len(recs)}", flush=True)

        for idx, rec in enumerate(recs, 1):
            pid = rec.pair_id
            oclass = str(inv_am.loc[pid, "overlay_class"])
            is_velox = (oclass == "velox_bottom_banner")
            pair = get_pair("amalgamatch", pid)
            u8_s, u8_t = _to_u8(pair.source), _to_u8(pair.target)
            hs, ws = u8_s.shape[:2]
            ht, wt = u8_t.shape[:2]
            gt_bs, gt_bt = velox_gt_bar_h(hs, pid), velox_gt_bar_h(ht, pid)
            corr_memo = {}

            # All 187 get raw + ocr_hybrid_tiled (seed 0); Velox-66 additionally gets templates, craft, blind crops & 5 seeds for dense!
            trts_s0 = (
                ("raw", "known_vendor_192", "known_vendor_prop", "ocr_hybrid_tiled", "craft_unit_band", "blind_bot18", "blind_all15")
                if is_velox else ("raw", "ocr_hybrid_tiled")
            )
            for trt in trts_s0:
                need_post = is_velox and (trt == "raw")
                check_names = [trt] + (["iter2_12", "iter3_12", "iter2_20", "multi_h"] if need_post else [])
                if all(("9a_am", pid, args.backbone, tn, "0") in done for tn in check_names):
                    if not (is_velox and trt == "raw" and ("velox66", pid, args.backbone, "matcher_2p0px") not in done_tau):
                        continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(
                    u8_s, u8_t, trt, gt_bs, gt_bt, det_cache, f"9aam|{pid}",
                    craft_cache=craft_cache, craft_keys=(f"velox66|{pid}|src", f"velox66|{pid}|tgt"),
                )
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}_{cspec[3]}_{cspec[4]}"
                met, posts, corr_u, os_, ot_ = _run_fit_v9(
                    matcher, pair.source, pair.target, cspec, pair_seed(0, f"9aam|{pid}|{csig}"),
                    hs, ht, gt_bs, gt_bt, src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy,
                    orig_hw=(hs, ws), mask_2d=m2d, corr_memo=corr_memo, return_post_variants=need_post,
                )
                base_c = dict(
                    module="9a_am", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                    overlap_status=oclass, backbone=args.backbone, seed=0,
                    h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=gt_bs, gt_bar_h_tgt=gt_bt,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                )
                for tn, md in [(trt, met)] + ([(k, posts[k]) for k in ("iter2_12", "iter3_12", "iter2_20", "multi_h")] if need_post else []):
                    if ("9a_am", pid, args.backbone, tn, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": tn}, md))
                fp.flush()
                if is_velox and trt == "raw":
                    _run_tau_ablations(w_tau, done_tau, "velox66", pid, args.backbone, corr_u, os_, ot_, hs, ws, ht, wt, gt_bs, gt_bt, pair.gt.src_xy, pair.gt.tgt_xy, (hs, ws))
                    fp_tau.flush()

            # 5 seeds (seeds 1..4) for dense matchers on Velox-66 across QC-evaluated treatments!
            if is_velox and args.backbone in DENSE_BACKBONES:
                for sd in (1, 2, 3, 4):
                    for trt in ("raw", "known_vendor_prop", "ocr_hybrid_tiled", "blind_bot18", "blind_all15"):
                        if ("9a_am", pid, args.backbone, trt, str(sd)) in done:
                            continue
                        cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(u8_s, u8_t, trt, gt_bs, gt_bt, det_cache, f"9aam|{pid}")
                        csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}_{cspec[3]}_{cspec[4]}"
                        met, _, _, _, _ = _run_fit_v9(
                            matcher, pair.source, pair.target, cspec, pair_seed(sd, f"9aam|{pid}|{csig}"),
                            hs, ht, gt_bs, gt_bt, src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy,
                            orig_hw=(hs, ws), mask_2d=m2d, corr_memo=corr_memo,
                        )
                        w.writerow(_make_row(dict(
                            module="9a_am", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                            overlap_status=oclass, backbone=args.backbone, treatment=trt, seed=sd,
                            h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=gt_bs, gt_bar_h_tgt=gt_bt,
                            det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                            crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                        ), met))
                        fp.flush()

            if idx % 35 == 0 or idx == len(recs):
                print(f"  [9a_am187 {args.backbone}] {idx}/{len(recs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp.close()

    # =========================================================================
    # 9B: Complete Fixed-Affine Table 5 (Real-24, CGT-35, Real EBC-24, Float-Logo 40)
    # =========================================================================
    if "9b_table5_complete" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm9_{args.backbone}_9b_table5.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        rp_list = [r for r in json.loads((args.arm6_data / "real_pairs.json").read_text(encoding="utf-8")) if r["overlap_status"] == "non_overlapping"][:lim]
        cgt_list = json.loads((args.arm6_data / "contrast_gt.json").read_text(encoding="utf-8"))[:lim]
        ebc_list = json.loads((args.ebc_data / "ebc_24.json").read_text(encoding="utf-8"))[:lim]
        inv_am = pd.read_csv(ROOT / "results/arm7/amalgamatch_187_inventory.csv").set_index("pair_id")
        fl40_recs = [r for r in am_loader.records if str(inv_am.loc[r.pair_id, "overlay_class"]) == "bar_free"][: (lim or 40)]
        print(f"[arm9:9b] backbone={args.backbone} real24={len(rp_list)} cgt={len(cgt_list)} ebc={len(ebc_list)} fl40={len(fl40_recs)}", flush=True)

        # (1) Real-24
        for item in rp_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            hs, ws, ht, wt = u8_s.shape[0], u8_s.shape[1], u8_t.shape[0], u8_t.shape[1]
            corr_memo = {}
            for trt in ("raw", "ocr_hybrid_tiled", "craft_unit_band", "pair_static_p4", "blind_bot18"):
                need_post = (trt == "raw")
                check_names = [trt] + (["iter2_12", "iter3_12", "iter2_20", "multi_h"] if need_post else [])
                if all(("9b_real24", pid, args.backbone, tn, "0") in done for tn in check_names):
                    if not (trt == "raw" and ("real24", pid, args.backbone, "matcher_2p0px") not in done_tau):
                        continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(
                    u8_s, u8_t, trt, item["gt_bar_h_src"], item["gt_bar_h_tgt"], det_cache, f"9br24|{pid}",
                    craft_cache=craft_cache, craft_keys=(f"real24|{pid}|src", f"real24|{pid}|tgt"),
                )
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, posts, corr_u, os_, ot_ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9br24|{pid}|{csig}"),
                    hs, ht, item["gt_bar_h_src"], item["gt_bar_h_tgt"],
                    mask_2d=m2d, corr_memo=corr_memo, return_post_variants=need_post,
                )
                base_c = dict(
                    module="9b_real24", dataset="real_nonvelox", vendor=item["vendor"], pair_id=pid,
                    overlap_status="non_overlapping", backbone=args.backbone, seed=0,
                    h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=item["gt_bar_h_src"], gt_bar_h_tgt=item["gt_bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                )
                for tn, md in [(trt, met)] + ([(k, posts[k]) for k in ("iter2_12", "iter3_12", "iter2_20", "multi_h")] if need_post else []):
                    if ("9b_real24", pid, args.backbone, tn, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": tn}, md))
                fp.flush()
                if trt == "raw":
                    _run_tau_ablations(w_tau, done_tau, "real24", pid, args.backbone, corr_u, os_, ot_, hs, ws, ht, wt, item["gt_bar_h_src"], item["gt_bar_h_tgt"], None, None, (hs, ws))
                    fp_tau.flush()

        # (2) Contrast-GT 35
        for item in cgt_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / item["gt_rel"])
            s_gt, t_gt = gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            hs, ws, ht, wt = u8_s.shape[0], u8_s.shape[1], u8_t.shape[0], u8_t.shape[1]
            orig_hw = (hs - item["bar_h_src"], ws)
            corr_memo = {}
            for trt in ("raw", "clean_cgt", "ocr_hybrid_tiled", "craft_unit_band", "pair_static_p4", "blind_bot18"):
                need_post = (trt == "raw")
                check_names = [trt] + (["iter2_12", "iter3_12", "iter2_20", "multi_h"] if need_post else [])
                if all(("9b_cgt35", pid, args.backbone, tn, "0") in done for tn in check_names):
                    continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(
                    u8_s, u8_t, trt, item["bar_h_src"], item["bar_h_tgt"], det_cache, f"9bcgt|{pid}",
                    craft_cache=craft_cache, craft_keys=(f"cgt35|{pid}|src", f"cgt35|{pid}|tgt"),
                )
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, posts, _, _, _ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9bcgt|{pid}|{csig}"),
                    hs, ht, item["bar_h_src"], item["bar_h_tgt"], src_gt=s_gt, tgt_gt=t_gt,
                    orig_hw=orig_hw, mask_2d=m2d, corr_memo=corr_memo, return_post_variants=need_post,
                )
                base_c = dict(
                    module="9b_cgt35", dataset="contrast_gt", vendor=item["vendor"], pair_id=pid,
                    overlap_status="overlapping_gt", backbone=args.backbone, seed=0,
                    h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=item["bar_h_src"], gt_bar_h_tgt=item["bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                )
                for tn, md in [(trt, met)] + ([(k, posts[k]) for k in ("iter2_12", "iter3_12", "iter2_20", "multi_h")] if need_post else []):
                    if ("9b_cgt35", pid, args.backbone, tn, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": tn}, md))
                fp.flush()

        # (3) Real EBC-24 (ALL Table 5 cells filled!)
        rng_ebc = np.random.default_rng(2026)
        for item in ebc_list:
            pid = item["id"]
            u8_s = cv2.imread(str(args.ebc_data / item["filename"]), cv2.IMREAD_GRAYSCALE)
            H, W = u8_s.shape[:2]
            dx, dy, ang = float(rng_ebc.uniform(-22, 22)), float(rng_ebc.uniform(-14, 14)), float(rng_ebc.uniform(-1.5, 1.5))
            M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
            M[0, 2] += dx; M[1, 2] += dy
            u8_t = cv2.warpAffine(u8_s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            u8_t = np.clip(u8_t.astype(np.float32) + rng_ebc.normal(0, 3.0, u8_t.shape), 0, 255).astype(np.uint8)
            ys_sp, xs_sp = np.where(u8_s > 30)
            sel = rng_ebc.choice(len(ys_sp), size=25, replace=False)
            s_gt = np.stack([xs_sp[sel], ys_sp[sel]], axis=1).astype(np.float64)
            t_gt = (s_gt @ M[:, :2].T) + M[:, 2]
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            corr_memo = {}
            for trt in ("raw", "ocr_hybrid_tiled", "craft_unit_band", "blind_bot18"):
                need_post = (trt == "raw")
                check_names = [trt] + (["iter2_12", "iter3_12", "iter2_20", "multi_h"] if need_post else [])
                if all(("9b_ebc24", pid, args.backbone, tn, "0") in done for tn in check_names):
                    continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(
                    u8_s, u8_t, trt, 0, 0, det_cache, f"9bebc|{pid}",
                    craft_cache=craft_cache, craft_keys=(f"ebc24|{item['filename']}", f"ebc24|{item['filename']}"),
                )
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, posts, _, _, _ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9bebc|{pid}|{csig}"),
                    H, H, 0, 0, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(H, W),
                    mask_2d=m2d, corr_memo=corr_memo, return_post_variants=need_post,
                )
                base_c = dict(
                    module="9b_ebc24", dataset="real_ebc_24", vendor="zeiss_barfree_resin", pair_id=pid,
                    overlap_status="real_resin", backbone=args.backbone, seed=0,
                    h_s=H, w_s=W, h_t=H, w_t=W, gt_bar_h_src=0, gt_bar_h_tgt=0,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                )
                for tn, md in [(trt, met)] + ([(k, posts[k]) for k in ("iter2_12", "iter3_12", "iter2_20", "multi_h")] if need_post else []):
                    if ("9b_ebc24", pid, args.backbone, tn, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": tn}, md))
                fp.flush()

        # (4) ALL 40 Floating-Logo pairs (fixes 39 vs 40 & fills EVERY Table 5 column!)
        for rec in fl40_recs:
            pid = rec.pair_id
            pair = get_pair("amalgamatch", pid)
            im_s, im_t = _to_u8(pair.source), _to_u8(pair.target)
            H0, W0 = min(im_s.shape[0], im_t.shape[0]), min(im_s.shape[1], im_t.shape[1])
            s0, t0 = im_s[:H0, :W0], im_t[:H0, :W0]
            sc = min(1.0, 2048.0 / max(H0, W0))
            if sc < 1.0:
                nh, nw = int(round(H0 * sc)), int(round(W0 * sc))
                s0 = cv2.resize(s0, (nw, nh), interpolation=cv2.INTER_AREA)
                t0 = cv2.resize(t0, (nw, nh), interpolation=cv2.INTER_AREA)
                s_gt, t_gt = pair.gt.src_xy * sc, pair.gt.tgt_xy * sc
            else:
                s_gt, t_gt = pair.gt.src_xy, pair.gt.tgt_xy
            s_ov = inject_overlay(s0, style="interior_overlay", seed=0)
            t_ov = inject_overlay(t0, style="interior_overlay", seed=0)
            s_ov = s_ov[0] if isinstance(s_ov, tuple) else s_ov
            t_ov = t_ov[0] if isinstance(t_ov, tuple) else t_ov
            s_f, t_f = _to_f32_rgb(s_ov), _to_f32_rgb(t_ov)
            H, W = s_ov.shape[:2]
            corr_memo = {}
            for trt in ("raw", "pair_static_p4", "ocr_hybrid_tiled"):
                need_post = (trt == "raw")
                check_names = [trt] + (["iter2_12", "iter3_12", "iter2_20", "multi_h"] if need_post else [])
                if all(("9b_fl40", pid, args.backbone, tn, "0") in done for tn in check_names):
                    continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(s_ov, t_ov, trt, 0, 0, det_cache, f"9bfl40|{pid}")
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, posts, _, _, _ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9bfl40|{pid}|{csig}"),
                    H, H, 0, 0, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(H, W),
                    mask_2d=m2d, corr_memo=corr_memo, return_post_variants=need_post,
                )
                base_c = dict(
                    module="9b_fl40", dataset="floating_logo_40", vendor=rec.subclass, pair_id=pid,
                    overlap_status="floating_logo", backbone=args.backbone, seed=0,
                    h_s=H, w_s=W, h_t=H, w_t=W, gt_bar_h_src=0, gt_bar_h_tgt=0,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                )
                for tn, md in [(trt, met)] + ([(k, posts[k]) for k in ("iter2_12", "iter3_12", "iter2_20", "multi_h")] if need_post else []):
                    if ("9b_fl40", pid, args.backbone, tn, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": tn}, md))
                fp.flush()
        fp.close()

    # =========================================================================
    # 9C: Prospective 126 End-to-End Lock Prevention + Warped Prospective GT (A-13, A-14)
    # =========================================================================
    if "9c_prosp126" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm9_{args.backbone}_9c_prosp126.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        man = json.loads((args.prosp126_data / "prosp126_manifest.json").read_text(encoding="utf-8"))
        nonov_list = man["prosp_nonov"][:lim]
        warp_list = man["prosp_warp"][:lim]
        print(f"[arm9:9c] backbone={args.backbone} prosp_nonov={len(nonov_list)} prosp_warp={len(warp_list)}", flush=True)

        trts_p = ("raw", "ocr_hybrid_tiled", "combined_ps_first", "combined_tiled_first", "craft_unit_band", "blind_bot18")

        # (1) Real Unmodified Non-Overlapping Prospective Pairs
        for idx, item in enumerate(nonov_list, 1):
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.prosp126_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.prosp126_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            hs, ws, ht, wt = u8_s.shape[0], u8_s.shape[1], u8_t.shape[0], u8_t.shape[1]
            ck_s = f"prosp126|{item['zenodo_id']}|{item['src_filename']}"
            ck_t = f"prosp126|{item['zenodo_id']}|{item['tgt_filename']}"
            corr_memo = {}
            for trt in trts_p:
                if ("9c_prosp_nonov", pid, args.backbone, trt, "0") in done:
                    continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(
                    u8_s, u8_t, trt, item["gt_bar_h_src"], item["gt_bar_h_tgt"], det_cache, f"9cpno|{pid}",
                    craft_cache=craft_cache, craft_keys=(ck_s, ck_t),
                )
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, _, _, _, _ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9cpno|{pid}|{csig}"),
                    hs, ht, item["gt_bar_h_src"], item["gt_bar_h_tgt"], mask_2d=m2d, corr_memo=corr_memo,
                )
                w.writerow(_make_row(dict(
                    module="9c_prosp_nonov", dataset="prosp_nonov", vendor=item["vendor"], pair_id=pid,
                    overlap_status=f"under_t={int(item['src_under_tiled_gt5'] or item['tgt_under_tiled_gt5'])}|under_ps={int(item['src_under_ps_gt5'] or item['tgt_under_ps_gt5'])}",
                    backbone=args.backbone, treatment=trt, seed=0,
                    h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=item["gt_bar_h_src"], gt_bar_h_tgt=item["gt_bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                ), met))
                fp.flush()

        # (2) 30 Warped Prospective GT Pairs (specimen warped, REAL untouched bottom vendor banner preserved!)
        rng_pw = np.random.default_rng(2029)
        for item in warp_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.prosp126_data / item["rel_path"]), cv2.IMREAD_GRAYSCALE)
            H, W = u8_s.shape[:2]
            bh = int(item["gt_bar_h"])
            spec_h = max(64, H - bh)
            spec = u8_s[:spec_h, :]
            bar = u8_s[spec_h:, :]
            ang = float(rng_pw.choice([-1.0, 1.0]) * rng_pw.uniform(10.0, 22.0))
            scl = float(rng_pw.uniform(0.90, 1.10))
            dx = float(rng_pw.uniform(-35.0, 35.0))
            dy = float(rng_pw.uniform(-25.0, 25.0))
            M = cv2.getRotationMatrix2D((W / 2.0, spec_h / 2.0), ang, scl)
            M[0, 2] += dx; M[1, 2] += dy
            spec_w = cv2.warpAffine(spec, M, (W, spec_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            # Mild illumination/gamma variation + shot noise (realistic multi-view shift)
            gamma = float(rng_pw.uniform(0.85, 1.18))
            spec_w = np.clip(((spec_w.astype(np.float32) / 255.0) ** gamma) * 255.0 + rng_pw.normal(0, 4.0, spec_w.shape), 0, 255).astype(np.uint8)
            u8_t = np.vstack([spec_w, bar])
            # 25 ground-truth correspondences strictly inside warped specimen overlap
            xs_g = np.linspace(0.22 * W, 0.78 * W, 5)
            ys_g = np.linspace(0.22 * spec_h, 0.78 * spec_h, 5)
            gx, gy = np.meshgrid(xs_g, ys_g)
            s_gt = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
            t_gt = (s_gt @ M[:, :2].T) + M[:, 2]
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            ck = f"prosp126|{item['zenodo_id']}|{item['filename']}"
            corr_memo = {}
            for trt in trts_p:
                if ("9c_prosp_warp", pid, args.backbone, trt, "0") in done:
                    continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(
                    u8_s, u8_t, trt, bh, bh, det_cache, f"9cpw|{pid}",
                    craft_cache=craft_cache, craft_keys=(ck, ck),
                )
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, _, _, _, _ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9cpw|{pid}|{csig}"),
                    H, H, bh, bh, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(spec_h, W),
                    mask_2d=m2d, corr_memo=corr_memo,
                )
                w.writerow(_make_row(dict(
                    module="9c_prosp_warp", dataset="prosp_warp", vendor=item["vendor"], pair_id=pid,
                    overlap_status=f"under_t={int(item['tiled_undercrop_gt5'])}|under_ps={int(item['routed_undercrop_gt5'])}",
                    backbone=args.backbone, treatment=trt, seed=0,
                    h_s=H, w_s=W, h_t=H, w_t=W, gt_bar_h_src=bh, gt_bar_h_tgt=bh,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                ), met))
                fp.flush()
        fp.close()

    # =========================================================================
    # 9D: Fixed-Affine NIST Serial-39 (H ~= H_frame QC Baseline & Auto-Ch2 Check)
    # =========================================================================
    if "9d_nist_serial" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm9_{args.backbone}_9d_nist.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        nist_recs = [r for r in ext_loader.records if "NIST" in r.pair_id.upper()]
        nist_by_alloy = {"IN625": [], "IN718": []}
        for r in nist_recs:
            nist_by_alloy["IN625" if "625" in r.pair_id else "IN718"].append(r)
        rng_n = np.random.default_rng(2027)
        serial_pairs = []
        for alloy, lst in nist_by_alloy.items():
            lst_s = sorted(lst, key=lambda x: x.pair_id)
            for k in range(len(lst_s) - 1):
                serial_pairs.append((alloy, lst_s[k], lst_s[k + 1]))
        serial_pairs = serial_pairs[:lim] if lim else serial_pairs
        print(f"[arm9:9d] backbone={args.backbone} nist_serial={len(serial_pairs)}", flush=True)
        for alloy, r1, r2 in serial_pairs:
            pid = f"{alloy}_serial_{r1.pair_id}_to_{r2.pair_id}"
            p1, p2 = get_pair("external", r1.pair_id), get_pair("external", r2.pair_id)
            u8_s, u8_t = _to_u8(p1.source), _to_u8(p2.source)
            if u8_s.shape != u8_t.shape:
                continue
            H, W = u8_s.shape[:2]
            dx, dy = float(rng_n.uniform(-2.5, 2.5)), float(rng_n.uniform(-2.5, 2.5))
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)
            u8_t_w = cv2.warpAffine(u8_t, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t_w)
            xs_g = np.linspace(0.15 * W, 0.85 * W, 5)
            ys_g = np.linspace(0.15 * H, 0.85 * H, 5)
            gx, gy = np.meshgrid(xs_g, ys_g)
            s_gt = np.stack([gx.ravel(), gy.ravel()], axis=1)
            t_gt = s_gt + np.array([dx, dy])
            corr_memo = {}
            for trt in ("raw", "pair_static_p4", "pair_static_auto_ch2"):
                if ("9d_nist", pid, args.backbone, trt, "0") in done:
                    continue
                cspec, m2d, ds_f, dt_f, m_str, af = _detect_rule_v9(u8_s, u8_t_w, trt)
                csig = f"{cspec[0]}_{cspec[1]}_{cspec[2]}"
                met, _, _, _, _ = _run_fit_v9(
                    matcher, s_f, t_f, cspec, pair_seed(0, f"9dnist|{pid}|{csig}"),
                    H, H, 0, 0, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(H, W), mask_2d=m2d, corr_memo=corr_memo,
                )
                w.writerow(_make_row(dict(
                    module="9d_nist", dataset="nist_serial", vendor=alloy, pair_id=pid,
                    overlap_status="serial_section", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=H, w_s=W, h_t=H, w_t=W, gt_bar_h_src=0, gt_bar_h_tgt=0,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=cspec[0], rows_src=cspec[1], rows_tgt=cspec[2], mask_area_frac=af, git_commit=commit,
                ), met))
                fp.flush()
        fp.close()

    fp_tau.close()
    _flush_cache()
    print(f"[arm9 DONE] backbone={args.backbone} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
