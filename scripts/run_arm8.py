"""Study 8 (Arm 8) GPU runner: Round-7 Tribunal v8 neural baselines, R09/R10/R12/R16/R17/R19/R20/R30.

Strictly preserves frozen `src/cma/` (commit `ef69de6`) and `scripts/v7_detectors.py` (commit `27b3084`).
Modules (`--modules`, default `8a_real_cgt,8b_velox_am187,8c_edge_ebc_nist,8d_diag_synth`):
  8a_real_cgt    : Real 24 non-overlapping + Contrast-GT 35 across:
                   raw (with inline iter2_ransac & iter3_ransac!), clean_cgt (banner-free solvability),
                   known_vendor_crop, ms1600, pair_static_p4, routed_p4.
                   Logs GRIC + fixed_affine + fixed_homography errors (R12).
  8b_velox_am187 : Velox-66 (+C103 = 67 bannered AM) across raw (+iter2/iter3 RANSAC), known_vendor_crop,
                   pair_static_p4, routed_p4, ms1600; remaining 120 AM-187 pairs under ms1600 & routed_p4;
                   5-seed blind_bot20 for dense matchers (matching 5-seed tiled/bot18 in Arm 7);
                   AND R10 dense-aware screening signals (C_cyc, CLAHE MI, NGF) on AM-187 tiled seed-0!
  8c_edge_ebc_nist : 24 Synthetic Edge Controls + 24 Real EBC Coating Cross-Sections on Real Dark Resin
                   across raw (+iter2_ransac on Edge-24), ocr_hybrid_tiled, pixel_band_adaptive,
                   blind_bot18, blind_bot20; PLUS R20 NIST serial-section Channel-2 downstream impact!
  8d_diag_synth  : R16 controlled same-image scale sweep (1.0x..3.0x on 10 NIST slices for MA-ELoFTR &
                   MINIMA-LoFTR); R12 GRIC spatial-thinning stability sweep (N=10k..500 on dense matchers);
                   R09 Synth 40x5 under ms1600; R30 RapidOCR timing benchmark.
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
from v6_detectors import detect_ocr_hybrid_tiled, detect_pixel_band_adaptive  # noqa: E402
from v7_detectors import detect_ocr_multiscale, detect_pair_static_overlay  # noqa: E402

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.detectors import extract_single_pass_detectors, spatial_inlier_metrics_extended  # noqa: E402
from cma.estimators.consensus import fit_all_models  # noqa: E402
from cma.matchers.base import Correspondences  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import CropRule, crop_overlay, inject_overlay, uncrop_homography  # noqa: E402
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

DENSE_BACKBONES = {"ma_roma", "romav2", "minima_roma"}
VENDOR_STYLES_5 = ("velox_same", "zeiss_same", "zeiss_diff", "jeol_same", "tescan_3line")

FIELDS = [
    "module", "dataset", "vendor", "pair_id", "overlap_status", "backbone", "treatment", "seed",
    "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    "ret_area_s", "ret_area_t", "gt_bar_h_src", "gt_bar_h_tgt",
    "det_flag_s", "det_flag_t", "det_mode", "crop_side", "rows_src", "rows_tgt", "mask_area_frac", "det_ms_total",
    "n_matches", "n_inliers", "valid_fit", "family", "mu_ed", "med_ed", "mu_ed_pct_diag",
    "mu_ed_aff", "mu_ed_hom", "s1", "mean_conf_inliers", "mean_inlier_residual", "hull_area_tgt_frac", "grid8_max",
    "f_border_12", "f_border_15", "f_border_18", "f_border_20",
    "f_inl_gtbar_any", "f_inl_gtbar_both", "inl_eig_ratio",
    "s_g_p050", "n_inl_g", "frame_lock_err_px",
    "runtime_fwd_s", "status", "error", "error_kind", "git_commit",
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


def _gt_banner_inlier_fracs(
    inl_src: np.ndarray, inl_tgt: np.ndarray, hs_orig: int, ht_orig: int,
    bar_h_src: int, bar_h_tgt: int, uncrop_rule: CropRule | None = None,
) -> tuple[float, float]:
    if len(inl_src) == 0 or (bar_h_src <= 0 and bar_h_tgt <= 0):
        return 0.0, 0.0
    ys = inl_src[:, 1].copy()
    yt = inl_tgt[:, 1].copy()
    if uncrop_rule is not None and uncrop_rule.side == "top":
        ys += float(uncrop_rule.rows_src)
        yt += float(uncrop_rule.rows_tgt)
    in_s = (ys >= (hs_orig - bar_h_src)) if bar_h_src > 0 else np.zeros(len(ys), dtype=bool)
    in_t = (yt >= (ht_orig - bar_h_tgt)) if bar_h_tgt > 0 else np.zeros(len(yt), dtype=bool)
    return float((in_s | in_t).mean()), float((in_s & in_t).mean())


def _inlier_collinearity_ratio(inl_tgt: np.ndarray, ht: int, wt: int) -> float:
    if len(inl_tgt) < 3:
        return 0.0
    pts = np.column_stack([inl_tgt[:, 0] / max(wt, 1), inl_tgt[:, 1] / max(ht, 1)])
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / max(len(pts), 1)
    ev = np.linalg.eigvalsh(cov)
    return float(max(0.0, ev[0] / ev[-1])) if ev[-1] > 1e-12 else 0.0


def _eval_est_dict(
    corr: Correspondences, fits: dict, rule: CropRule | None,
    hs_orig: int, ht_orig: int, h_se: int, w_se: int, h_te: int, w_te: int,
    bar_h_src: int, bar_h_tgt: int, src_gt, tgt_gt, orig_hw, dt: float,
) -> dict:
    est = fits["gric"]
    base = extract_single_pass_detectors(corr, est, h_se, w_se, h_te, w_te)
    in_mask = np.asarray(est.inliers, dtype=bool)
    inl_src = corr.a_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_tgt = corr.b_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    ext = spatial_inlier_metrics_extended(inl_src, inl_tgt, h_se, w_se, h_te, w_te, s1=base["s1"], n_inliers=int(est.n_inliers))
    mu_ed = med_ed = pct_diag = mu_aff = mu_hom = None
    if src_gt is not None and tgt_gt is not None:
        H_orig = uncrop_homography(est.as_3x3(), rule)
        m = registration_metrics(project(H_orig, tgt_gt), src_gt)
        mu_ed, med_ed = float(m.mu_err), float(m.med_err)
        hs0, ws0 = orig_hw if orig_hw is not None else (hs_orig, w_se)
        pct_diag = 100.0 * mu_ed / math.hypot(hs0, ws0)
        if "affine" in fits and fits["affine"] is not None:
            H_a = uncrop_homography(fits["affine"].as_3x3(), rule)
            mu_aff = float(registration_metrics(project(H_a, tgt_gt), src_gt).mu_err)
        if "homography" in fits and fits["homography"] is not None:
            H_h = uncrop_homography(fits["homography"].as_3x3(), rule)
            mu_hom = float(registration_metrics(project(H_h, tgt_gt), src_gt).mu_err)
    gb_any, gb_both = _gt_banner_inlier_fracs(inl_src, inl_tgt, hs_orig, ht_orig, bar_h_src, bar_h_tgt, rule)
    return dict(
        n_matches=int(len(corr)), n_inliers=int(est.n_inliers), valid_fit=1, family=est.family,
        mu_ed=_fmt(mu_ed, 4), med_ed=_fmt(med_ed, 4), mu_ed_pct_diag=_fmt(pct_diag, 4),
        mu_ed_aff=_fmt(mu_aff, 4), mu_ed_hom=_fmt(mu_hom, 4),
        s1=_fmt(base["s1"]), mean_conf_inliers=_fmt(base["mean_conf_inliers"]),
        mean_inlier_residual=_fmt(base["mean_inlier_residual"]),
        hull_area_tgt_frac=_fmt(base["hull_area_tgt_frac"]),
        grid8_max=_fmt(ext["grid8_max"]),
        f_border_12=_fmt(ext["f_border_12"]),
        f_border_15=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.15)),
        f_border_18=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.18)),
        f_border_20=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.20)),
        f_inl_gtbar_any=_fmt(gb_any), f_inl_gtbar_both=_fmt(gb_both),
        inl_eig_ratio=_fmt(_inlier_collinearity_ratio(inl_tgt, h_te, w_te)),
        s_g_p050=_fmt(ext["s_g_p050"]), n_inl_g=_fmt(ext["n_inl_g"], 4),
        frame_lock_err_px=_fmt(base["frame_lock_err_px"], 4),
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


def _run_fit_v8(
    matcher, s_in: np.ndarray, t_in: np.ndarray, rule: CropRule | None, seed_int: int,
    hs_orig: int, ht_orig: int, bar_h_src: int, bar_h_tgt: int,
    src_gt=None, tgt_gt=None, orig_hw=None, max_iters: int = 10_000,
    mask_2d: np.ndarray | None = None,
    corr_memo: dict | None = None,
    return_iter: bool = False,
) -> tuple[dict, dict | None, dict | None, Correspondences | None, dict | None]:
    """Run matcher + MAGSAC++ GRIC fit; optionally return iter2 & iter3 sequential RANSAC on same correspondences."""
    se, te = crop_overlay(s_in, t_in, rule) if rule is not None else (s_in, t_in)
    h_se, w_se = se.shape[:2]
    h_te, w_te = te.shape[:2]
    base_geom = dict(
        h_s_eff=h_se, w_s_eff=w_se, h_t_eff=h_te, w_t_eff=w_te,
        ret_area_s=_fmt((h_se * w_se) / max(hs_orig * s_in.shape[1], 1), 4),
        ret_area_t=_fmt((h_te * w_te) / max(ht_orig * t_in.shape[1], 1), 4),
    )
    crop_sig = (rule.side, int(rule.rows_src), int(rule.rows_tgt)) if rule is not None else ("none", 0, 0)
    mk = (crop_sig, seed_int)
    dt = 0.0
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

        corr_use = _filter_corr_by_mask(corr, mask_2d) if mask_2d is not None else corr
        if len(corr_use) < 4:
            raise ValueError(f"only {len(corr_use)} correspondences")
        fits = fit_all_models(corr_use.b_xy, corr_use.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=max_iters, confidence=0.999)
        out = {**base_geom, **_eval_est_dict(corr_use, fits, rule, hs_orig, ht_orig, h_se, w_se, h_te, w_te, bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, dt)}

        out_i2 = out_i3 = None
        if return_iter:
            cur_corr, cur_fits, cur_out = corr_use, fits, dict(out)
            for p_idx in (2, 3):
                fb12 = float(cur_out["f_border_12"]) if cur_out.get("valid_fit") else 0.0
                if cur_out.get("valid_fit") and fb12 > 0.50:
                    rem = ~np.asarray(cur_fits["gric"].inliers, dtype=bool)
                    if int(rem.sum()) >= 4:
                        cur_corr = Correspondences(cur_corr.a_xy[rem], cur_corr.b_xy[rem], cur_corr.confidence[rem])
                        try:
                            cur_fits = fit_all_models(cur_corr.b_xy, cur_corr.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=max_iters, confidence=0.999)
                            cur_out = {**base_geom, **_eval_est_dict(cur_corr, cur_fits, rule, hs_orig, ht_orig, h_se, w_se, h_te, w_te, bar_h_src, bar_h_tgt, src_gt, tgt_gt, orig_hw, dt)}
                        except Exception as e2:
                            cur_out = {**base_geom, "valid_fit": 0, "status": "failed", "error": str(e2)[:200], "error_kind": _classify_err(e2)}
                    else:
                        cur_out = {**base_geom, "valid_fit": 0, "status": "failed", "error": "only <4 correspondences after strip", "error_kind": "matcher_insufficient"}
                if p_idx == 2:
                    out_i2 = dict(cur_out)
                else:
                    out_i3 = dict(cur_out)
        return out, out_i2, out_i3, corr_use, fits
    except Exception as e:
        fail = {**base_geom, "valid_fit": 0, "status": "failed", "error": str(e)[:220], "error_kind": _classify_err(e)}
        return fail, (dict(fail) if return_iter else None), (dict(fail) if return_iter else None), None, None


def _detect_rule_v8(u8_s: np.ndarray, u8_t: np.ndarray, trt: str, gt_bs: int = 0, gt_bt: int = 0,
                    det_cache: dict | None = None, ckey: str = ""):
    """Return (CropRule|None, mask_2d|None, ds, dt, mode_str, mask_area_frac, det_ms)."""
    hs, ws = u8_s.shape[:2]
    ht, wt = u8_t.shape[:2]
    if trt == "raw":
        return None, None, 0, 0, "raw", 0.0, 0.0
    if trt == "clean_cgt":
        rule = CropRule("clean_cgt", "bottom", gt_bs, gt_bt) if (gt_bs > 0 or gt_bt > 0) else None
        return rule, None, int(gt_bs > 0), int(gt_bt > 0), "clean_cgt", 0.0, 0.0
    if trt == "known_vendor_crop":
        rs = (gt_bs + 4) if gt_bs > 0 else 0
        rt = (gt_bt + 4) if gt_bt > 0 else 0
        rule = CropRule("known_vendor_crop", "bottom", rs, rt) if (rs > 0 or rt > 0) else None
        return rule, None, int(rs > 0), int(rt > 0), "known_vendor_crop", 0.0, 0.0
    if trt == "blind_bot18":
        return CropRule("blind_bot18", "bottom", int(round(0.18 * hs)), int(round(0.18 * ht))), None, 1, 1, "blind_bot18", 0.18, 0.0
    if trt == "blind_bot20":
        return CropRule("blind_bot20", "bottom", int(round(0.20 * hs)), int(round(0.20 * ht))), None, 1, 1, "blind_bot20", 0.20, 0.0

    # Cache single-image OCR & adaptive band outputs across all 6 backbones (cuts ~25 min of redundant CPU OCR!)
    full_k = f"{ckey}|{trt}" if ckey else ""
    if det_cache is not None and full_k and trt in ("ocr_hybrid_tiled", "ms1600", "pixel_band_adaptive") and full_k in det_cache:
        c = det_cache[full_k]
        rule = CropRule(trt, c["side"], int(c["rs"]), int(c["rt"])) if c["side"] else None
        return rule, None, int(c["ds"]), int(c["dt"]), str(c["m"]), float(c["af"]), float(c["ms"])

    if trt in ("ocr_hybrid_tiled", "ms1600", "pixel_band_adaptive"):
        fn = {"ocr_hybrid_tiled": detect_ocr_hybrid_tiled, "ms1600": detect_ocr_multiscale, "pixel_band_adaptive": detect_pixel_band_adaptive}[trt]
        rs_r, rt_r = fn(u8_s), fn(u8_t)
        ms = round(float(rs_r.runtime_ms + rt_r.runtime_ms), 2)
        rule = None
        if rs_r.detected and rt_r.detected and rs_r.side == rt_r.side:
            rule = CropRule(trt, rs_r.side, int(rs_r.crop_h_px), int(rt_r.crop_h_px))
        elif rs_r.detected and not rt_r.detected:
            rule = CropRule(trt, rs_r.side, int(rs_r.crop_h_px), 0)
        elif rt_r.detected and not rs_r.detected:
            rule = CropRule(trt, rt_r.side, 0, int(rt_r.crop_h_px))
        af = round(0.5 * ((rule.rows_src / hs if rule else 0.0) + (rule.rows_tgt / ht if rule else 0.0)), 4)
        m_s = getattr(rs_r, "mode", trt)
        m_t = getattr(rt_r, "mode", trt)
        m_str = f"{m_s}|{m_t}"
        if det_cache is not None and full_k:
            det_cache[full_k] = dict(side=rule.side if rule else "", rs=rule.rows_src if rule else 0,
                                     rt=rule.rows_tgt if rule else 0, ds=int(rs_r.detected), dt=int(rt_r.detected),
                                     m=m_str, af=af, ms=ms)
        return rule, None, int(rs_r.detected), int(rt_r.detected), m_str, af, ms

    if trt in ("pair_static_p4", "routed_p4"):
        pr = detect_pair_static_overlay(u8_s, u8_t)
        if pr.detected and pr.raw_h_px > 0:
            rule = CropRule(trt, pr.side, int(pr.crop_h_px), int(pr.crop_h_px))
            return rule, None, 1, 1, f"ps_band_{pr.side}", float(pr.mask_area_frac), round(float(pr.runtime_ms), 2)
        if trt == "pair_static_p4":
            if pr.detected and pr.mask_2d is not None:
                m2d = cv2.dilate(pr.mask_2d.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
                return None, m2d, 1, 1, f"ps_2d_{pr.mode}", round(float(m2d.mean()), 4), round(float(pr.runtime_ms), 2)
            return None, None, 0, 0, "ps_none", 0.0, round(float(pr.runtime_ms), 2)
        # routed_p4: observable fallback to tiled OCR-hybrid when pair-static did not find a full-width static band
        rule, _, ds, dt, ms_mode, af, ocr_ms = _detect_rule_v8(u8_s, u8_t, "ocr_hybrid_tiled", det_cache=det_cache, ckey=ckey)
        return rule, None, ds, dt, f"routed_ocr({ms_mode})", af, round(float(pr.runtime_ms + ocr_ms), 2)

    raise ValueError(f"Unknown treatment {trt}")


def _compute_clahe_mi_ngf(u8_s: np.ndarray, u8_t: np.ndarray, H_t2s: np.ndarray) -> tuple[float, float, float]:
    """Compute CLAHE Normalized Mutual Information (NMI) and Normalized Gradient Field (NGF) on warped overlap."""
    hs, ws = u8_s.shape[:2]
    sc = min(1.0, 512.0 / max(hs, ws))
    S = np.diag([sc, sc, 1.0])
    H_s = S @ H_t2s @ np.linalg.inv(S)
    ws_r, hs_r = max(32, int(round(ws * sc))), max(32, int(round(hs * sc)))
    wt_r, ht_r = max(32, int(round(u8_t.shape[1] * sc))), max(32, int(round(u8_t.shape[0] * sc)))
    s_r = cv2.resize(u8_s, (ws_r, hs_r), interpolation=cv2.INTER_AREA)
    t_r = cv2.resize(u8_t, (wt_r, ht_r), interpolation=cv2.INTER_AREA)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    s_c = clahe.apply(s_r)
    t_c = clahe.apply(t_r)
    t_w = cv2.warpPerspective(t_c, H_s.astype(np.float64), (ws_r, hs_r), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full((ht_r, wt_r), 255, np.uint8), H_s.astype(np.float64), (ws_r, hs_r), flags=cv2.INTER_NEAREST) > 127
    ov_frac = float(mask.mean())
    if ov_frac < 0.02 or int(mask.sum()) < 256:
        return 0.0, 0.0, ov_frac
    sv = s_c[mask]
    tv = t_w[mask]
    # 64-bin NMI = (H(A) + H(B)) / H(A, B) - 1 in [0, 1]
    hist, _, _ = np.histogram2d(sv, tv, bins=64, range=[[0, 256], [0, 256]])
    pxy = hist / max(hist.sum(), 1.0)
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    hx = -float(np.sum(px[px > 0] * np.log(px[px > 0])))
    hy = -float(np.sum(py[py > 0] * np.log(py[py > 0])))
    hxy = -float(np.sum(pxy[pxy > 0] * np.log(pxy[pxy > 0])))
    nmi = (hx + hy) / hxy - 1.0 if hxy > 1e-9 else 0.0
    # Normalized Gradient Field (NGF): mean((grad_s . grad_t)^2 / ((|grad_s|^2 + e)(|grad_t|^2 + e)))
    gsx = cv2.Sobel(s_c.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gsy = cv2.Sobel(s_c.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    gtx = cv2.Sobel(t_w.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gty = cv2.Sobel(t_w.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    eps = 25.0
    dot = gsx[mask] * gtx[mask] + gsy[mask] * gty[mask]
    ns = gsx[mask] ** 2 + gsy[mask] ** 2 + eps
    nt = gtx[mask] ** 2 + gty[mask] ** 2 + eps
    ngf = float(np.mean((dot * dot) / (ns * nt)))
    return round(nmi, 5), round(ngf, 5), round(ov_frac, 4)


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
    ap.add_argument("--modules", default="8a_real_cgt,8b_velox_am187,8c_edge_ebc_nist,8d_diag_synth")
    ap.add_argument("--arm6-data", type=Path, required=True)
    ap.add_argument("--ebc-data", type=Path, required=True)
    ap.add_argument("--amalgamatch-root", type=Path, required=True)
    ap.add_argument("--external-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mods = {m.strip() for m in args.modules.split(",") if m.strip()}
    lim = args.limit if args.limit > 0 else None
    commit = git_commit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_p = args.out_dir / "arm8_det_cache.json"
    det_cache = json.loads(cache_p.read_text(encoding="utf-8")) if cache_p.is_file() else {}
    def _flush_cache():
        tmp = cache_p.with_suffix(".tmp")
        tmp.write_text(json.dumps(det_cache), encoding="utf-8")
        tmp.replace(cache_p)
    matcher = make_matcher(args.backbone, device=args.device)
    t_all = time.perf_counter()

    # =========================================================================
    # 8A: Real 24 non-overlapping + Contrast-GT 35 (raw+iter2/3, clean, kv, ms1600, pair_static_p4, routed_p4)
    # =========================================================================
    if "8a_real_cgt" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm8_{args.backbone}_8a_real_cgt.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        rp_list = [r for r in json.loads((args.arm6_data / "real_pairs.json").read_text(encoding="utf-8")) if r["overlap_status"] == "non_overlapping"][:lim]
        cgt_list = json.loads((args.arm6_data / "contrast_gt.json").read_text(encoding="utf-8"))[:lim]
        print(f"[arm8:8a] backbone={args.backbone} non_ov={len(rp_list)} cgt={len(cgt_list)}", flush=True)

        for item in rp_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            corr_memo = {}
            for trt in ("raw", "known_vendor_crop", "ms1600", "pair_static_p4", "routed_p4"):
                if trt != "raw" and ("8a_nonov", pid, args.backbone, trt, "0") in done:
                    continue
                if trt == "raw" and all(("8a_nonov", pid, args.backbone, t_, "0") in done for t_ in ("raw", "iter2_ransac", "iter3_ransac")):
                    continue
                rule, m2d, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t, trt, item["gt_bar_h_src"], item["gt_bar_h_tgt"], det_cache, f"8an|{pid}")
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met, m2, m3, _, _ = _run_fit_v8(
                    matcher, s_f, t_f, rule, pair_seed(0, f"8an|{pid}|{csig}"),
                    u8_s.shape[0], u8_t.shape[0], item["gt_bar_h_src"], item["gt_bar_h_tgt"],
                    mask_2d=m2d, corr_memo=corr_memo, return_iter=(trt == "raw"),
                )
                base_common = dict(
                    module="8a_nonov", dataset="real_nonvelox", vendor=item["vendor"], pair_id=pid,
                    overlap_status="non_overlapping", backbone=args.backbone, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=item["gt_bar_h_src"], gt_bar_h_tgt=item["gt_bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                )
                for t_name, m_dict in [(trt, met)] + ([("iter2_ransac", m2), ("iter3_ransac", m3)] if trt == "raw" else []):
                    if ("8a_nonov", pid, args.backbone, t_name, "0") not in done:
                        w.writerow(_make_row({**base_common, "treatment": t_name}, m_dict))
                fp.flush()

        for item in cgt_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / item["gt_rel"])
            s_gt, t_gt = gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            orig_hw = (u8_s.shape[0] - item["bar_h_src"], u8_s.shape[1])
            corr_memo = {}
            for trt in ("raw", "clean_cgt", "known_vendor_crop", "ms1600", "pair_static_p4", "routed_p4"):
                if trt != "raw" and ("8a_cgt", pid, args.backbone, trt, "0") in done:
                    continue
                if trt == "raw" and all(("8a_cgt", pid, args.backbone, t_, "0") in done for t_ in ("raw", "iter2_ransac", "iter3_ransac")):
                    continue
                rule, m2d, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t, trt, item["bar_h_src"], item["bar_h_tgt"], det_cache, f"8ac|{pid}")
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met, m2, m3, _, _ = _run_fit_v8(
                    matcher, s_f, t_f, rule, pair_seed(0, f"8ac|{pid}|{csig}"),
                    u8_s.shape[0], u8_t.shape[0], item["bar_h_src"], item["bar_h_tgt"],
                    src_gt=s_gt, tgt_gt=t_gt, orig_hw=orig_hw, mask_2d=m2d, corr_memo=corr_memo, return_iter=(trt == "raw"),
                )
                base_common = dict(
                    module="8a_cgt", dataset="contrast_gt", vendor=item["vendor"], pair_id=pid,
                    overlap_status="overlapping_gt", backbone=args.backbone, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=item["bar_h_src"], gt_bar_h_tgt=item["bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                )
                for t_name, m_dict in [(trt, met)] + ([("iter2_ransac", m2), ("iter3_ransac", m3)] if trt == "raw" else []):
                    if ("8a_cgt", pid, args.backbone, t_name, "0") not in done:
                        w.writerow(_make_row({**base_common, "treatment": t_name}, m_dict))
                fp.flush()
        fp.close()

    # Load AmalgaMatch / External if needed
    need_am = bool({"8b_velox_am187", "8d_diag_synth"} & mods)
    need_ext = bool({"8c_edge_ebc_nist", "8d_diag_synth"} & mods)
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
    # 8B: Velox-66 / AM-187 (R09/R10/R12/R17/R20) + Dense QC (C_cyc, CLAHE MI, NGF) + GRIC Thinning
    # =========================================================================
    if "8b_velox_am187" in mods:
        inv_am = pd.read_csv(ROOT / "results/arm7/amalgamatch_187_inventory.csv").set_index("pair_id")
        fp, w, done = _open_csv(args.out_dir / f"arm8_{args.backbone}_8b_velox_am187.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))

        # Dense QC file (R10: C_cyc, CLAHE MI, NGF on cropped AM-187 seed-0)
        qc_fields = ["pair_id", "backbone", "overlay_class", "valid_fit", "mu_ed", "n_inliers", "f_border_12",
                     "clahe_nmi", "ngf", "ov_frac", "rev_valid", "c_cyc_med_px", "c_cyc_p75_px"]
        fp_qc = w_qc = done_qc = None
        if args.backbone in DENSE_BACKBONES:
            fp_qc, w_qc, done_qc = _open_csv(args.out_dir / f"arm8_{args.backbone}_8b_dense_qc.csv", qc_fields, ("pair_id", "backbone"))

        # GRIC spatial-thinning file (R12: N in {10000, 5000, 2000, 500} on cropped Velox-66)
        thin_fields = ["pair_id", "backbone", "n_sub", "family", "mu_ed", "mu_ed_aff", "mu_ed_hom", "n_inliers"]
        fp_th = w_th = done_th = None
        if args.backbone in DENSE_BACKBONES:
            fp_th, w_th, done_th = _open_csv(args.out_dir / f"arm8_{args.backbone}_8b_gric_thin.csv", thin_fields, ("pair_id", "backbone", "n_sub"))

        all_recs = am_loader.records
        if lim is not None:
            v_first = [r for r in all_recs if r.pair_id in inv_am.index and str(inv_am.loc[r.pair_id, "overlay_class"]) == "velox_bottom_banner"]
            other = [r for r in all_recs if r not in v_first]
            recs = (v_first + other)[:lim]
        else:
            recs = all_recs
        print(f"[arm8:8b] backbone={args.backbone} AM pairs={len(recs)}", flush=True)
        for idx, rec in enumerate(recs, 1):
            pid = rec.pair_id
            oclass = str(inv_am.loc[pid, "overlay_class"]) if pid in inv_am.index else "bar_free"
            is_velox = (oclass == "velox_bottom_banner")
            pair = get_pair("amalgamatch", pid)
            u8_s, u8_t = _to_u8(pair.source), _to_u8(pair.target)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            gt_bh = 188 if ("MoTaTiZrHf" in rec.subclass and u8_s.shape[0] >= 2150) else (144 if "MoTaTiZrHf" in rec.subclass else 0)
            corr_memo = {}

            trts = ("raw", "known_vendor_crop", "pair_static_p4", "routed_p4", "ms1600") if is_velox else ("ms1600", "routed_p4")
            for trt in trts:
                if trt != "raw" and ("8b_am", pid, args.backbone, trt, "0") in done:
                    continue
                if trt == "raw" and all(("8b_am", pid, args.backbone, t_, "0") in done for t_ in ("raw", "iter2_ransac", "iter3_ransac")):
                    continue
                rule, m2d, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t, trt, gt_bh, gt_bh, det_cache, f"8bam|{pid}")
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met, m2, m3, corr_u, fits_u = _run_fit_v8(
                    matcher, pair.source, pair.target, rule, pair_seed(0, f"8bam|{pid}|{csig}"),
                    u8_s.shape[0], u8_t.shape[0], gt_bh, gt_bh,
                    src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw,
                    mask_2d=m2d, corr_memo=corr_memo, return_iter=(trt == "raw"),
                )
                base_c = dict(
                    module="8b_am", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                    overlap_status=oclass, backbone=args.backbone, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=gt_bh, gt_bar_h_tgt=gt_bh,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                )
                for t_name, m_dict in [(trt, met)] + ([("iter2_ransac", m2), ("iter3_ransac", m3)] if trt == "raw" else []):
                    if ("8b_am", pid, args.backbone, t_name, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": t_name}, m_dict))
                fp.flush()

                # R12 GRIC spatial-thinning stability sweep on cropped Velox-66 (zero extra GPU forwards!)
                if is_velox and trt == "known_vendor_crop" and args.backbone in DENSE_BACKBONES and corr_u is not None and len(corr_u) >= 500:
                    rng_th = np.random.default_rng(pair_seed(99, pid))
                    for n_sub in (10000, 5000, 2000, 500):
                        if (pid, args.backbone, str(n_sub)) in done_th:
                            continue
                        if len(corr_u) > n_sub:
                            sel = rng_th.choice(len(corr_u), size=n_sub, replace=False)
                            c_sub = Correspondences(corr_u.a_xy[sel], corr_u.b_xy[sel], corr_u.confidence[sel])
                        else:
                            c_sub = corr_u
                        try:
                            ft_s = fit_all_models(c_sub.b_xy, c_sub.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=10_000, confidence=0.999)
                            H_g = uncrop_homography(ft_s["gric"].as_3x3(), rule)
                            H_a = uncrop_homography(ft_s["affine"].as_3x3(), rule)
                            H_h = uncrop_homography(ft_s["homography"].as_3x3(), rule)
                            w_th.writerow(dict(
                                pair_id=pid, backbone=args.backbone, n_sub=n_sub, family=ft_s["gric"].family,
                                mu_ed=_fmt(registration_metrics(project(H_g, pair.gt.tgt_xy), pair.gt.src_xy).mu_err, 4),
                                mu_ed_aff=_fmt(registration_metrics(project(H_a, pair.gt.tgt_xy), pair.gt.src_xy).mu_err, 4),
                                mu_ed_hom=_fmt(registration_metrics(project(H_h, pair.gt.tgt_xy), pair.gt.src_xy).mu_err, 4),
                                n_inliers=int(ft_s["gric"].n_inliers),
                            ))
                            fp_th.flush()
                        except Exception:
                            pass

            # R17 5-seed blind_bot20 for dense matchers (matches 5-seed ocr_hybrid_tiled & blind_bot18 from Arm 7!)
            if args.backbone in DENSE_BACKBONES:
                rule20, _, ds20, dt20, m20, af20, _ = _detect_rule_v8(u8_s, u8_t, "blind_bot20")
                for sd in (1, 2, 3, 4):
                    if ("8b_am", pid, args.backbone, "blind_bot20", str(sd)) in done:
                        continue
                    met20, _, _, _, _ = _run_fit_v8(
                        matcher, pair.source, pair.target, rule20, pair_seed(sd, f"7bam|{pid}|bottom_{rule20.rows_src}_{rule20.rows_tgt}"),
                        u8_s.shape[0], u8_t.shape[0], gt_bh, gt_bh,
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw,
                    )
                    w.writerow(_make_row(dict(
                        module="8b_am", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                        overlap_status=oclass, backbone=args.backbone, treatment="blind_bot20", seed=sd,
                        h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                        gt_bar_h_src=gt_bh, gt_bar_h_tgt=gt_bh, det_flag_s=ds20, det_flag_t=dt20, det_mode=m20,
                        crop_side="bottom", rows_src=rule20.rows_src, rows_tgt=rule20.rows_tgt, mask_area_frac=af20,
                        det_ms_total=0.0, git_commit=commit,
                    ), met20))
                    fp.flush()

                # R10 dense-aware screening (CLAHE NMI, NGF, C_cyc) on ocr_hybrid_tiled seed-0 AM-187
                if (pid, args.backbone) not in done_qc:
                    rule_o, _, _, _, _, _, _ = _detect_rule_v8(u8_s, u8_t, "ocr_hybrid_tiled", det_cache=det_cache, ckey=f"8bam|{pid}")
                    csig_o = f"{rule_o.side}_{rule_o.rows_src}_{rule_o.rows_tgt}" if rule_o else "none_0_0"
                    met_f, _, _, _, fits_f = _run_fit_v8(
                        matcher, pair.source, pair.target, rule_o, pair_seed(0, f"8bam|{pid}|{csig_o}"),
                        u8_s.shape[0], u8_t.shape[0], gt_bh, gt_bh,
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw, corr_memo=corr_memo,
                    )
                    nmi = ngf = ovf = 0.0
                    rev_ok = 0
                    cc_med = cc_p75 = float("inf")
                    if met_f.get("valid_fit") and fits_f is not None:
                        se_u8 = crop_overlay(u8_s, u8_t, rule_o)[0] if rule_o else u8_s
                        te_u8 = crop_overlay(u8_s, u8_t, rule_o)[1] if rule_o else u8_t
                        H_ab = fits_f["gric"].as_3x3()  # maps te -> se
                        nmi, ngf, ovf = _compute_clahe_mi_ngf(se_u8, te_u8, H_ab)
                        # Reverse pass: match (te, se) -> H_ba maps se -> te
                        try:
                            se_f, te_f = crop_overlay(pair.source, pair.target, rule_o) if rule_o else (pair.source, pair.target)
                            seed_everything(pair_seed(77, f"8bqc|{pid}|{csig_o}"))
                            corr_rev = matcher.match(te_f, se_f)
                            if len(corr_rev) >= 4:
                                est_rev = fit_all_models(corr_rev.b_xy, corr_rev.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=5000, confidence=0.999)["gric"]
                                H_ba = est_rev.as_3x3()  # maps se -> te
                                xs_g = np.linspace(0.1 * te_u8.shape[1], 0.9 * te_u8.shape[1], 10)
                                ys_g = np.linspace(0.1 * te_u8.shape[0], 0.9 * te_u8.shape[0], 10)
                                gx, gy = np.meshgrid(xs_g, ys_g)
                                pts_t = np.stack([gx.ravel(), gy.ravel()], axis=1)
                                cyc_pts = project(H_ba, project(H_ab, pts_t))
                                errs = np.linalg.norm(cyc_pts - pts_t, axis=1)
                                cc_med = float(np.median(errs))
                                cc_p75 = float(np.quantile(errs, 0.75))
                                rev_ok = 1
                        except Exception:
                            pass
                    w_qc.writerow(dict(
                        pair_id=pid, backbone=args.backbone, overlay_class=oclass,
                        valid_fit=met_f.get("valid_fit", 0), mu_ed=met_f.get("mu_ed", ""),
                        n_inliers=met_f.get("n_inliers", 0), f_border_12=met_f.get("f_border_12", ""),
                        clahe_nmi=nmi, ngf=ngf, ov_frac=ovf, rev_valid=rev_ok,
                        c_cyc_med_px=_fmt(cc_med, 3), c_cyc_p75_px=_fmt(cc_p75, 3),
                    ))
                    fp_qc.flush()

            if idx % 40 == 0 or idx == len(recs):
                print(f"  [8b_am187 {args.backbone}] {idx}/{len(recs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp.close()
        if fp_qc:
            fp_qc.close()
        if fp_th:
            fp_th.close()

    # =========================================================================
    # 8C: Synthetic Edge-24 + Real Dark-Resin EBC-24 + R20 NIST Serial-Section Impact
    # =========================================================================
    if "8c_edge_ebc_nist" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm8_{args.backbone}_8c_edge_ebc_nist.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        edge_list = json.loads((args.arm6_data / "edge_controls.json").read_text(encoding="utf-8"))[:lim]
        ebc_list = json.loads((args.ebc_data / "ebc_24.json").read_text(encoding="utf-8"))[:lim]
        print(f"[arm8:8c] backbone={args.backbone} edge={len(edge_list)} ebc={len(ebc_list)}", flush=True)

        # (i) Synthetic Edge Controls (24 pairs)
        for item in edge_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / item["gt_rel"])
            s_gt, t_gt = gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            corr_memo = {}
            for trt in ("raw", "ocr_hybrid_tiled", "pixel_band_adaptive", "blind_bot18", "blind_bot20"):
                if trt != "raw" and ("8c_edge", pid, args.backbone, trt, "0") in done:
                    continue
                if trt == "raw" and all(("8c_edge", pid, args.backbone, t_, "0") in done for t_ in ("raw", "iter2_ransac")):
                    continue
                rule, m2d, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t, trt, det_cache=det_cache, ckey=f"8ce|{pid}")
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met, m2, _, _, _ = _run_fit_v8(
                    matcher, s_f, t_f, rule, pair_seed(0, f"8ce|{pid}|{csig}"),
                    u8_s.shape[0], u8_t.shape[0], 0, 0, src_gt=s_gt, tgt_gt=t_gt,
                    orig_hw=u8_s.shape[:2], mask_2d=m2d, corr_memo=corr_memo, return_iter=(trt == "raw"),
                )
                base_c = dict(
                    module="8c_edge", dataset="edge_controls", vendor=item["edge_side"], pair_id=pid,
                    overlap_status="edge_control", backbone=args.backbone, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=0, gt_bar_h_tgt=0, det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                )
                for t_name, m_dict in [(trt, met)] + ([("iter2_ransac", m2)] if trt == "raw" else []):
                    if ("8c_edge", pid, args.backbone, t_name, "0") not in done:
                        w.writerow(_make_row({**base_c, "treatment": t_name}, m_dict))
                fp.flush()

        # (ii) Real 24 EBC Coating Cross-Sections on Real Dark Mounting Resin (deterministic RNG seed 2026)
        rng_ebc = np.random.default_rng(2026)
        for item in ebc_list:
            pid = item["id"]
            u8_s = cv2.imread(str(args.ebc_data / item["filename"]), cv2.IMREAD_GRAYSCALE)
            H, W = u8_s.shape[:2]
            dx, dy, ang = float(rng_ebc.uniform(-22, 22)), float(rng_ebc.uniform(-14, 14)), float(rng_ebc.uniform(-1.5, 1.5))
            M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
            M[0, 2] += dx
            M[1, 2] += dy
            u8_t = cv2.warpAffine(u8_s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            u8_t = np.clip(u8_t.astype(np.float32) + rng_ebc.normal(0, 3.0, u8_t.shape), 0, 255).astype(np.uint8)
            ys_sp, xs_sp = np.where(u8_s > 30)
            sel = rng_ebc.choice(len(ys_sp), size=25, replace=False)
            s_gt = np.stack([xs_sp[sel], ys_sp[sel]], axis=1).astype(np.float64)
            t_gt = (s_gt @ M[:, :2].T) + M[:, 2]
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            corr_memo = {}
            for trt in ("raw", "ocr_hybrid_tiled", "pixel_band_adaptive", "blind_bot18", "blind_bot20"):
                if ("8c_ebc", pid, args.backbone, trt, "0") in done:
                    continue
                rule, m2d, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t, trt, det_cache=det_cache, ckey=f"8ce|{pid}")
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met, _, _, _, _ = _run_fit_v8(
                    matcher, s_f, t_f, rule, pair_seed(0, f"8ceb|{pid}|{csig}"),
                    H, H, 0, 0, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(H, W), mask_2d=m2d, corr_memo=corr_memo,
                )
                w.writerow(_make_row(dict(
                    module="8c_ebc", dataset="real_ebc_24", vendor="zeiss_barfree_resin", pair_id=pid,
                    overlap_status="real_resin", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=H, w_s=W, h_t=H, w_t=W, gt_bar_h_src=0, gt_bar_h_tgt=0,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                ), met))
                fp.flush()

        # (iii) R20 NIST Serial-Section Pair-Static Channel-2 Downstream Impact (consecutive same-shape NIST slices!)
        nist_recs = [r for r in ext_loader.records if "NIST" in r.pair_id.upper()]
        nist_by_alloy = {"IN625": [], "IN718": []}
        for r in nist_recs:
            key = "IN625" if "625" in r.pair_id else "IN718"
            nist_by_alloy[key].append(r)
        rng_n = np.random.default_rng(2027)
        serial_pairs = []
        for alloy, lst in nist_by_alloy.items():
            lst_s = sorted(lst, key=lambda x: x.pair_id)
            for k in range(len(lst_s) - 1):
                serial_pairs.append((alloy, lst_s[k], lst_s[k + 1]))
        serial_pairs = serial_pairs[:lim] if lim else serial_pairs
        for alloy, r1, r2 in serial_pairs:
            pid = f"{alloy}_serial_{r1.pair_id}_to_{r2.pair_id}"
            p1 = get_pair("external", r1.pair_id)
            p2 = get_pair("external", r2.pair_id)
            u8_s, u8_t = _to_u8(p1.source), _to_u8(p2.source)
            if u8_s.shape != u8_t.shape:
                continue
            H, W = u8_s.shape[:2]
            # Authentic slow-drift serial-section test (<= 2.5 px stage drift so Channel-2 static triggers occur naturally!)
            dx, dy = float(rng_n.uniform(-2.5, 2.5)), float(rng_n.uniform(-2.5, 2.5))
            M = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float64)
            u8_t_w = cv2.warpAffine(u8_t, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            # Check raw vs pair_static_p4 vs routed_p4: compare transform delta vs raw & GT shift on consecutive slices!
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t_w)
            corr_memo = {}
            # First run raw to establish reference displacement between consecutive real slices
            for trt in ("raw", "pair_static_p4", "routed_p4"):
                if ("8c_nist_serial", pid, args.backbone, trt, "0") in done:
                    continue
                rule, m2d, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t_w, trt)
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                # Grid GT points on exact shift (note: consecutive slices have real microstructure evolution ~2-5 px)
                xs_g = np.linspace(0.15 * W, 0.85 * W, 5)
                ys_g = np.linspace(0.15 * H, 0.85 * H, 5)
                gx, gy = np.meshgrid(xs_g, ys_g)
                s_gt = np.stack([gx.ravel(), gy.ravel()], axis=1)
                t_gt = s_gt + np.array([dx, dy])
                met, _, _, _, _ = _run_fit_v8(
                    matcher, s_f, t_f, rule, pair_seed(0, f"8cns|{pid}|{csig}"),
                    H, H, 0, 0, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(H, W), mask_2d=m2d, corr_memo=corr_memo,
                )
                w.writerow(_make_row(dict(
                    module="8c_nist_serial", dataset="nist_serial_r20", vendor=alloy, pair_id=pid,
                    overlap_status="serial_section", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=H, w_s=W, h_t=H, w_t=W, gt_bar_h_src=0, gt_bar_h_tgt=0,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                ), met))
                fp.flush()
        fp.close()

    # =========================================================================
    # 8D: R16 Scale Sweep + R09 Synth 40x5 ms1600 + R30 OCR Timing
    # =========================================================================
    if "8d_diag_synth" in mods:
        # (i) R16 Controlled same-image scale sweep for matchanything (MA-ELoFTR) & minima_loftr
        if args.backbone in ("matchanything", "minima_loftr"):
            sc_fields = ["pair_id", "backbone", "scale", "valid_fit", "n_matches", "n_inliers", "mu_ed", "acc_20px"]
            fp_sc, w_sc, done_sc = _open_csv(args.out_dir / f"arm8_{args.backbone}_8d_scale_sweep.csv", sc_fields, ("pair_id", "backbone", "scale"))
            nist625 = sorted([r for r in ext_loader.records if "NIST_625" in r.pair_id], key=lambda x: x.pair_id)[: (lim or 10)]
            for rec in nist625:
                pair = get_pair("external", rec.pair_id)
                u8_s = _to_u8(pair.source)
                H, W = u8_s.shape[:2]
                s_f = _to_f32_rgb(u8_s)
                for sc_val in (1.0, 1.5, 2.0, 2.25, 2.5, 3.0):
                    if (rec.pair_id, args.backbone, f"{sc_val:.2f}") in done_sc:
                        continue
                    cw, ch = int(round(W / sc_val)), int(round(H / sc_val))
                    x0, y0 = (W - cw) // 2, (H - ch) // 2
                    crop = u8_s[y0:y0 + ch, x0:x0 + cw]
                    t_u8 = cv2.resize(crop, (W, H), interpolation=cv2.INTER_LINEAR)
                    xs_g = np.linspace(0.15 * W, 0.85 * W, 5)
                    ys_g = np.linspace(0.15 * H, 0.85 * H, 5)
                    gx, gy = np.meshgrid(xs_g, ys_g)
                    t_gt = np.stack([gx.ravel(), gy.ravel()], axis=1)
                    s_gt = np.stack([x0 + t_gt[:, 0] * (cw / W), y0 + t_gt[:, 1] * (ch / H)], axis=1)
                    met, _, _, _, _ = _run_fit_v8(
                        matcher, s_f, _to_f32_rgb(t_u8), None, pair_seed(0, f"8dsc|{rec.pair_id}|{sc_val}"),
                        H, H, 0, 0, src_gt=s_gt, tgt_gt=t_gt, orig_hw=(H, W),
                    )
                    mu = float(met["mu_ed"]) if met.get("mu_ed") else float("inf")
                    w_sc.writerow(dict(
                        pair_id=rec.pair_id, backbone=args.backbone, scale=f"{sc_val:.2f}",
                        valid_fit=met.get("valid_fit", 0), n_matches=met.get("n_matches", 0),
                        n_inliers=met.get("n_inliers", 0), mu_ed=met.get("mu_ed", ""),
                        acc_20px=int(met.get("valid_fit", 0) and mu <= 20.0),
                    ))
                    fp_sc.flush()
            fp_sc.close()

        # (ii) R09 Synth 40x5 under Multi-scale OCR (1,600 px)
        fp_sy, w_sy, done_sy = _open_csv(args.out_dir / f"arm8_{args.backbone}_8d_synth_ms1600.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        mv40 = [tuple(ln.strip().split("|", 1)) for ln in (ROOT / "results/arm4/pairs_multivendor.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:lim]
        print(f"[arm8:8d_synth_ms1600] backbone={args.backbone} pairs={len(mv40)} x 5 styles", flush=True)
        for idx, (ds, pid) in enumerate(mv40, 1):
            pair = get_pair(ds, pid)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            for style in VENDOR_STYLES_5:
                trt = f"{style}__ms1600"
                if ("8d_synth", pid, args.backbone, trt, "0") in done_sy:
                    continue
                p_seed = pair_seed(0, f"inj|{ds}|{pid}|{style}")
                s_inj, bh_s = inject_overlay(pair.source, style, variant="src", seed=p_seed)
                t_inj, bh_t = inject_overlay(pair.target, style, variant="tgt", seed=p_seed)
                u8_s, u8_t = _to_u8(s_inj), _to_u8(t_inj)
                rule, _, ds_f, dt_f, m_str, af, ms_d = _detect_rule_v8(u8_s, u8_t, "ms1600", det_cache=det_cache, ckey=f"8dsy|{ds}|{pid}|{style}")
                csig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met, _, _, _, _ = _run_fit_v8(
                    matcher, s_inj, t_inj, rule, pair_seed(0, f"8dsy|{pid}|{style}|{csig}"),
                    s_inj.shape[0], t_inj.shape[0], int(bh_s), int(bh_t),
                    src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw,
                )
                w_sy.writerow(_make_row(dict(
                    module="8d_synth", dataset=ds, vendor=style, pair_id=pid,
                    overlap_status="synthetic_gt", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=s_inj.shape[0], w_s=s_inj.shape[1], h_t=t_inj.shape[0], w_t=t_inj.shape[1],
                    gt_bar_h_src=int(bh_s), gt_bar_h_tgt=int(bh_t),
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, mask_area_frac=af, det_ms_total=ms_d, git_commit=commit,
                ), met))
                fp_sy.flush()
            if idx % 10 == 0 or idx == len(mv40):
                print(f"  [8d_synth {args.backbone}] {idx}/{len(mv40)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp_sy.close()

        # (iii) R30 RapidOCR Timing Benchmark (once on minima_sp_lg)
        if args.backbone == "minima_sp_lg" and lim is None:
            rp = json.loads((args.arm6_data / "real_pairs.json").read_text(encoding="utf-8"))[:25]
            imgs = [cv2.imread(str(args.arm6_data / r["src_rel"]), cv2.IMREAD_GRAYSCALE) for r in rp]
            # Warmup
            detect_ocr_hybrid_tiled(imgs[0])
            detect_ocr_multiscale(imgs[0])
            t_ti = [detect_ocr_hybrid_tiled(im).runtime_ms for im in imgs]
            t_ms = [detect_ocr_multiscale(im).runtime_ms for im in imgs]
            import onnxruntime as ort
            timing = dict(
                n_images=len(imgs),
                ort_providers=ort.get_available_providers(),
                tiled_ocr_med_ms=round(float(np.median(t_ti)), 1),
                tiled_ocr_mean_ms=round(float(np.mean(t_ti)), 1),
                ms1600_ocr_med_ms=round(float(np.median(t_ms)), 1),
                ms1600_ocr_mean_ms=round(float(np.mean(t_ms)), 1),
            )
            (args.out_dir / "arm8_r30_ocr_timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")

    _flush_cache()
    print(f"[arm8 DONE] backbone={args.backbone} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
