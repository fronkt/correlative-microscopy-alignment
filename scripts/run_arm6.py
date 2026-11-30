"""Study 6 (Arm 6) GPU runner: End-to-end deployed OCR-hybrid remediation, blind-15% crop baseline,
5-vendor real & cross-modal-perturbed GT pairs, edge-feature controls, and 5-seed decoupled tau_fit/tau_QC.

All pipeline code under `src/cma/` stays strictly untouched at ef69de6.
Modules (`--modules`, default `6a_real,6b_cgt_edge,6c_synth_e2e,6d_am_blind_e2e,6e_5seed_tau`):
  6a_real       : 43 unmodified real microscope pairs (19 overlapping + 24 non-overlapping across 5 SEM vendors)
                  under raw (+ free ocr_hybrid_mask), ocr_crop, ocr_hybrid_crop (Box 1), and blind_crop15.
  6b_cgt_edge   : 35 cross-modal contrast-perturbed real-banner GT pairs across all 5 SEM vendors
                  (raw + free ocr_hybrid_mask, ocr_hybrid_crop, blind_crop15)
                  + 24 bar-free edge-localized microstructure control pairs (raw + OCR FPR check).
  6c_synth_e2e  : 40-pair synthetic multi-vendor suite (velox_same, zeiss_same, zeiss_diff, jeol_same,
                  tescan_3line, interior_overlay) under LIVE deployed ocr_hybrid_crop, blind_crop15,
                  and full-frame OCR correspondence masking (ocr_full_mask) on interior_overlay.
  6d_am_blind_e2e: All 187 AmalgaMatch pairs routed BLINDLY (zero oracle labels) through deployed
                  ocr_hybrid_crop + blind_crop15 baseline.
  6e_5seed_tau  : 5 paired seeds (0..4 for dense; seed 0 for sparse/semi-dense) on blind-routed
                  AmalgaMatch (187) + External-58 (58) with decoupled tau_fit x tau_QC evaluated on
                  ONE identical correspondence set per (pair, seed), plus 5-seed 24-pair 4-vendor
                  remediation comparison (raw/mask/crop/fill) for dense matchers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_baselines_A import RANSAC_PX, make_matcher  # noqa: E402
from v5_ocr_detector import (  # noqa: E402
    detect_ocr_fullframe_boxes,
    detect_ocr_hybrid,
    detect_ocr_standalone,
)

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.detectors import (  # noqa: E402
    extract_single_pass_detectors,
    mask_border_correspondences,
    spatial_inlier_metrics_extended,
)
from cma.estimators.consensus import fit_all_models  # noqa: E402
from cma.matchers.base import Correspondences  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from collections import OrderedDict
import gc
from cma.overlay import (  # noqa: E402
    CropRule,
    crop_overlay,
    inject_overlay,
    inpaint_overlay,
    read_gray_u8,
    uncrop_homography,
)
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

DENSE_BACKBONES = {"ma_roma", "romav2", "minima_roma"}
VENDOR_STYLES_5 = ("velox_same", "zeiss_same", "zeiss_diff", "jeol_same", "tescan_3line")
REMEDY_VENDORS_4 = ("velox_same", "zeiss_same", "zeiss_diff", "tescan_3line")

FIELDS_MAIN = [
    "module", "dataset", "vendor", "pair_id", "overlap_status", "backbone", "treatment", "seed",
    "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    "gt_bar_h_src", "gt_bar_h_tgt", "det_flag_s", "det_flag_t", "det_mode", "crop_side", "rows_src", "rows_tgt",
    "n_matches", "n_inliers", "valid_fit", "family", "mu_ed", "med_ed", "mu_ed_pct_diag",
    "s1", "mean_conf_inliers", "mean_inlier_residual",
    "hull_area_tgt_frac", "grid8_max",
    "f_border_12", "f_border_15", "f_border_18", "f_border_20",
    "f_inl_gtbar_any", "f_inl_gtbar_both", "inl_eig_ratio",
    "s_g_p050", "n_inl_g", "frame_lock_err_px",
    "mask_applied", "mask_n_inliers", "mask_mu_ed", "mask_frame_lock_px", "mask_f_border_12",
    "mask_f_inl_gtbar_both", "mask_s_g", "mask_n_inl_g",
    "runtime_fwd_s", "status", "error", "error_kind", "git_commit",
]

FIELDS_6E_TAU = [
    "dataset", "pair_id", "scene", "group", "cluster", "backbone", "seed",
    "tau_fit_name", "tau_fit_px", "tau_qc_name", "tau_qc_px",
    "h_s", "w_s", "h_t", "w_t", "det_cropped",
    "valid_fit", "family", "n_matches", "n_inliers_fit", "n_inliers_qc",
    "mu_ed", "med_ed", "mu_ed_pct_diag",
    "s1_qc", "hull_area_tgt_qc", "mean_conf_inliers_qc", "mean_inlier_residual_qc",
    "grid8_max_qc", "f_border_12_qc", "s_g_qc", "n_inl_g_qc",
    "frame_lock_err_px", "status", "git_commit",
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
    if f.ndim == 2:
        return np.repeat(f[..., None], 3, axis=2)
    return f


def _open_csv(path: Path, fields: list[str], key_cols: tuple[str, ...]):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done.add(tuple(r.get(c, "") for c in key_cols))
    need_hdr = not path.exists() or path.stat().st_size == 0
    fp = path.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(fp, fieldnames=fields)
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
    """Non-circular fraction of MAGSAC++ inliers inside the exact ground-truth bottom banner mask."""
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
    """Eigenvalue ratio lambda_min / lambda_max of normalized target inlier coordinates (catches horizontal scale bars)."""
    if len(inl_tgt) < 3:
        return 0.0
    pts = np.column_stack([inl_tgt[:, 0] / max(wt, 1), inl_tgt[:, 1] / max(ht, 1)])
    pts = pts - pts.mean(axis=0, keepdims=True)
    cov = (pts.T @ pts) / max(len(pts), 1)
    ev = np.linalg.eigvalsh(cov)
    if ev[-1] <= 1e-12:
        return 0.0
    return float(max(0.0, ev[0] / ev[-1]))


def _make_pair_ocr_rule(
    u8_s: np.ndarray, u8_t: np.ndarray, mode: str,
    cache: dict | None = None, cache_key: str | None = None,
) -> tuple[CropRule | None, int, int, str]:
    """Compute deployed OCR-based CropRule (either standalone OCR or Box 1 OCR-hybrid), with optional persistent cache."""
    if cache is not None and cache_key is not None and cache_key in cache:
        c = cache[cache_key]
        rule = CropRule("overlay_ocr", c["side"], int(c["rs"]), int(c["rt"])) if c["side"] else None
        return rule, int(c["ds"]), int(c["dt"]), str(c["m"])
    fn = detect_ocr_hybrid if mode == "hybrid" else detect_ocr_standalone
    rs = fn(u8_s)
    rt = fn(u8_t)
    det_s, det_t = int(rs.detected), int(rt.detected)
    m_str = f"{rs.mode}|{rt.mode}"
    rule = None
    if rs.detected and rt.detected and rs.side == rt.side:
        rule = CropRule("overlay_ocr", rs.side, int(rs.crop_h_px), int(rt.crop_h_px))
    elif rs.detected and not rt.detected:
        rule = CropRule("overlay_ocr", rs.side, int(rs.crop_h_px), 0)
    elif rt.detected and not rs.detected:
        rule = CropRule("overlay_ocr", rt.side, 0, int(rt.crop_h_px))
    if cache is not None and cache_key is not None:
        cache[cache_key] = dict(
            side=rule.side if rule else "", rs=int(rule.rows_src) if rule else 0,
            rt=int(rule.rows_tgt) if rule else 0, ds=det_s, dt=det_t, m=m_str,
            ms_s=round(float(rs.runtime_ms), 1), ms_t=round(float(rt.runtime_ms), 1),
        )
    return rule, det_s, det_t, m_str


def _load_ocr_cache(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_ocr_cache(path: Path, cache: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache), encoding="utf-8")
    tmp.replace(path)


def _apply_blind_crop15(s_arr: np.ndarray, t_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, CropRule]:
    """Simple blind outer-15% bottom crop baseline with zero detector."""
    rs = int(round(0.15 * s_arr.shape[0]))
    rt = int(round(0.15 * t_arr.shape[0]))
    rule = CropRule("blind15", "bottom", rs, rt)
    sc, tc = crop_overlay(s_arr, t_arr, rule)
    return sc, tc, rule


def _mask_boxes_corr(corr: Correspondences, boxes_s: list[tuple[int, int, int, int]], boxes_t: list[tuple[int, int, int, int]]) -> Correspondences:
    keep = np.ones(len(corr), dtype=bool)
    for x0, y0, x1, y1 in boxes_s:
        in_b = (corr.a_xy[:, 0] >= x0) & (corr.a_xy[:, 0] <= x1) & (corr.a_xy[:, 1] >= y0) & (corr.a_xy[:, 1] <= y1)
        keep &= ~in_b
    for x0, y0, x1, y1 in boxes_t:
        in_b = (corr.b_xy[:, 0] >= x0) & (corr.b_xy[:, 0] <= x1) & (corr.b_xy[:, 1] >= y0) & (corr.b_xy[:, 1] <= y1)
        keep &= ~in_b
    return Correspondences(corr.a_xy[keep], corr.b_xy[keep], corr.confidence[keep])


def _eval_fit_full(
    corr: Correspondences, est, h_se: int, w_se: int, h_te: int, w_te: int,
    hs_orig: int, ht_orig: int, bar_h_src: int, bar_h_tgt: int,
    src_gt=None, tgt_gt=None, uncrop_rule=None, orig_hw=None,
) -> dict:
    base = extract_single_pass_detectors(corr, est, h_se, w_se, h_te, w_te)
    in_mask = np.asarray(est.inliers, dtype=bool)
    inl_src = corr.a_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_tgt = corr.b_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    ext = spatial_inlier_metrics_extended(
        inl_src, inl_tgt, h_se, w_se, h_te, w_te, s1=base["s1"], n_inliers=int(est.n_inliers)
    )
    H_eff = est.as_3x3()
    mu_ed = med_ed = pct_diag = None
    if src_gt is not None and tgt_gt is not None:
        H_orig = uncrop_homography(H_eff, uncrop_rule)
        m = registration_metrics(project(H_orig, tgt_gt), src_gt)
        mu_ed, med_ed = float(m.mu_err), float(m.med_err)
        hs0, ws0 = orig_hw if orig_hw is not None else (hs_orig, w_se)
        pct_diag = 100.0 * mu_ed / math.hypot(hs0, ws0)
    gb_any, gb_both = _gt_banner_inlier_fracs(inl_src, inl_tgt, hs_orig, ht_orig, bar_h_src, bar_h_tgt, uncrop_rule)
    return dict(
        n_matches=int(len(corr)), n_inliers=int(est.n_inliers), valid_fit=1, family=est.family,
        mu_ed=_fmt(mu_ed, 4), med_ed=_fmt(med_ed, 4), mu_ed_pct_diag=_fmt(pct_diag, 4),
        s1=_fmt(base["s1"]), mean_conf_inliers=_fmt(base["mean_conf_inliers"]),
        mean_inlier_residual=_fmt(base["mean_inlier_residual"]),
        hull_area_tgt_frac=_fmt(base["hull_area_tgt_frac"]),
        grid8_max=_fmt(ext["grid8_max"]),
        f_border_12=_fmt(ext["f_border_12"]),
        f_border_15=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.15)),
        f_border_18=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.18)),
        f_border_20=_fmt(_border_frac_at(inl_src, inl_tgt, h_se, w_se, h_te, w_te, 0.20)),
        f_inl_gtbar_any=_fmt(gb_any),
        f_inl_gtbar_both=_fmt(gb_both),
        inl_eig_ratio=_fmt(_inlier_collinearity_ratio(inl_tgt, h_te, w_te)),
        s_g_p050=_fmt(ext["s_g_p050"]),
        n_inl_g=_fmt(ext["n_inl_g"], 4),
        frame_lock_err_px=_fmt(base["frame_lock_err_px"], 4),
    )


def _run_one_main(
    matcher, src_eff: np.ndarray, tgt_eff: np.ndarray, seed_int: int,
    hs_orig: int, ht_orig: int, bar_h_src: int, bar_h_tgt: int,
    src_gt=None, tgt_gt=None, uncrop_rule=None, orig_hw=None,
    mask_rule: CropRule | None = None,
    full_boxes_s=None, full_boxes_t=None,
) -> dict:
    h_se, w_se = src_eff.shape[:2]
    h_te, w_te = tgt_eff.shape[:2]
    seed_everything(seed_int)
    t0 = time.perf_counter()
    corr = matcher.match(src_eff, tgt_eff)
    dt = time.perf_counter() - t0
    if len(corr) < 4:
        raise ValueError(f"only {len(corr)} correspondences")
    est = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=10_000, confidence=0.999)["gric"]
    row = _eval_fit_full(
        corr, est, h_se, w_se, h_te, w_te, hs_orig, ht_orig, bar_h_src, bar_h_tgt,
        src_gt=src_gt, tgt_gt=tgt_gt, uncrop_rule=uncrop_rule, orig_hw=orig_hw,
    )
    row.update(runtime_fwd_s=_fmt(dt, 4), status="ok", error="", error_kind="")

    # Optional FREE correspondence masking (either edge band OR full-frame OCR boxes!)
    if mask_rule is not None or (full_boxes_s is not None and (len(full_boxes_s) > 0 or len(full_boxes_t or []) > 0)):
        row["mask_applied"] = 1
        try:
            if full_boxes_s is not None:
                cm = _mask_boxes_corr(corr, full_boxes_s, full_boxes_t or [])
            else:
                cm = mask_border_correspondences(corr, mask_rule.side, mask_rule.rows_src, mask_rule.side, mask_rule.rows_tgt, h_se, h_te)
            if len(cm) >= 4:
                em = fit_all_models(cm.b_xy, cm.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=10_000, confidence=0.999)["gric"]
                mr = _eval_fit_full(
                    cm, em, h_se, w_se, h_te, w_te, hs_orig, ht_orig, bar_h_src, bar_h_tgt,
                    src_gt=src_gt, tgt_gt=tgt_gt, uncrop_rule=None, orig_hw=orig_hw,
                )
                row.update(
                    mask_n_inliers=mr["n_inliers"], mask_mu_ed=mr["mu_ed"],
                    mask_frame_lock_px=mr["frame_lock_err_px"], mask_f_border_12=mr["f_border_12"],
                    mask_f_inl_gtbar_both=mr["f_inl_gtbar_both"], mask_s_g=mr["s_g_p050"], mask_n_inl_g=mr["n_inl_g"],
                )
            else:
                row.update(mask_n_inliers=0, mask_mu_ed="inf", mask_frame_lock_px="inf", mask_f_border_12="1.0", mask_f_inl_gtbar_both="0.0", mask_s_g="0.0", mask_n_inl_g="0.0")
        except Exception:
            row.update(mask_n_inliers=0, mask_mu_ed="inf", mask_frame_lock_px="inf", mask_f_border_12="1.0", mask_f_inl_gtbar_both="0.0", mask_s_g="0.0", mask_n_inl_g="0.0")
    else:
        row["mask_applied"] = 0
    return row


def _compute_decoupled_qc(corr: Correspondences, H_eff: np.ndarray, h_se: int, w_se: int, h_te: int, w_te: int, tau_qc_px: float) -> dict:
    """Re-evaluate geometric inliers & spatial QC scores for fixed transform H_eff at an independent tau_qc_px."""
    proj_src = project(H_eff, corr.b_xy)
    res = np.linalg.norm(proj_src - corr.a_xy, axis=1)
    in_mask = np.isfinite(res) & (res <= tau_qc_px)
    n_inl = int(in_mask.sum())
    s1 = float(n_inl / max(len(corr), 1))
    inl_src = corr.a_xy[in_mask] if n_inl > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_tgt = corr.b_xy[in_mask] if n_inl > 0 else np.zeros((0, 2), dtype=np.float64)
    ext = spatial_inlier_metrics_extended(inl_src, inl_tgt, h_se, w_se, h_te, w_te, s1=s1, n_inliers=n_inl)
    mean_conf = float(np.mean(corr.confidence[in_mask])) if n_inl > 0 else float("nan")
    mean_res = float(np.mean(res[in_mask])) if n_inl > 0 else float("inf")
    from cma.detectors import _hull_area_frac
    hull_t = _hull_area_frac(inl_tgt, h_te, w_te) if n_inl >= 3 else 0.0
    return dict(
        n_inliers_qc=n_inl,
        s1_qc=_fmt(s1),
        hull_area_tgt_qc=_fmt(hull_t),
        mean_conf_inliers_qc=_fmt(mean_conf),
        mean_inlier_residual_qc=_fmt(mean_res, 4),
        grid8_max_qc=_fmt(ext["grid8_max"]),
        f_border_12_qc=_fmt(ext["f_border_12"]),
        s_g_qc=_fmt(ext["s_g_p050"]),
        n_inl_g_qc=_fmt(ext["n_inl_g"], 4),
    )


def _free_mem() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main() -> None:
    cv2.setNumThreads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--modules", default="6a_real,6b_cgt_edge,6c_synth_e2e,6d_am_blind_e2e,6e_5seed_tau")
    ap.add_argument("--arm6-data", type=Path, required=True)
    ap.add_argument("--amalgamatch-root", type=Path, required=True)
    ap.add_argument("--external-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--ocr-cache", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mods = {m.strip() for m in args.modules.split(",") if m.strip()}
    lim = args.limit if args.limit > 0 else None
    commit = git_commit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ocr_cache_path = args.ocr_cache or (args.out_dir / "ocr_cache.json")
    ocr_cache = _load_ocr_cache(ocr_cache_path)
    matcher = make_matcher(args.backbone, device=args.device)
    t_all = time.perf_counter()

    # =========================================================================
    # 6A_REAL: 43 unmodified real microscope pairs (19 overlapping + 24 non-overlapping)
    # =========================================================================
    if "6a_real" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm6_{args.backbone}_6a_real.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        rp_list = json.loads((args.arm6_data / "real_pairs.json").read_text(encoding="utf-8"))[:lim]
        print(f"[arm6:6a_real] backbone={args.backbone} pairs={len(rp_list)}", flush=True)
        for item in rp_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            r_hyb, hs_d, ht_d, hm = _make_pair_ocr_rule(u8_s, u8_t, "hybrid", ocr_cache, f"6a|{pid}|hyb")
            r_ocr, os_d, ot_d, om = _make_pair_ocr_rule(u8_s, u8_t, "standalone", ocr_cache, f"6a|{pid}|ocr")
            for trt in ("raw", "ocr_crop", "ocr_hybrid_crop", "blind_crop15"):
                key = ("6a_real", pid, args.backbone, trt)
                if key in done:
                    continue
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="6a_real", dataset="real_nonvelox", vendor=item["vendor"], pair_id=pid,
                    overlap_status=item["overlap_status"], backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=item["gt_bar_h_src"], gt_bar_h_tgt=item["gt_bar_h_tgt"], git_commit=commit,
                )
                try:
                    mask_r = None
                    uncrop_r = None
                    if trt == "raw":
                        se, te = s_f, t_f
                        mask_r = r_hyb
                        row.update(det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm)
                    elif trt == "ocr_crop":
                        row.update(det_flag_s=os_d, det_flag_t=ot_d, det_mode=om)
                        if r_ocr is not None:
                            se, te = crop_overlay(s_f, t_f, r_ocr)
                            uncrop_r = r_ocr
                            row.update(crop_side=r_ocr.side, rows_src=r_ocr.rows_src, rows_tgt=r_ocr.rows_tgt)
                        else:
                            se, te = s_f, t_f
                    elif trt == "ocr_hybrid_crop":
                        row.update(det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm)
                        if r_hyb is not None:
                            se, te = crop_overlay(s_f, t_f, r_hyb)
                            uncrop_r = r_hyb
                            row.update(crop_side=r_hyb.side, rows_src=r_hyb.rows_src, rows_tgt=r_hyb.rows_tgt)
                        else:
                            se, te = s_f, t_f
                    else:  # blind_crop15
                        se, te, b_r = _apply_blind_crop15(s_f, t_f)
                        uncrop_r = b_r
                        row.update(det_flag_s=1, det_flag_t=1, det_mode="blind15", crop_side="bottom", rows_src=b_r.rows_src, rows_tgt=b_r.rows_tgt)
                    row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                    met = _run_one_main(
                        matcher, se, te, pair_seed(0, f"6ar|{pid}|{trt}"),
                        u8_s.shape[0], u8_t.shape[0], item["gt_bar_h_src"], item["gt_bar_h_tgt"],
                        uncrop_rule=uncrop_r, mask_rule=mask_r,
                    )
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()
        fp.close()
        _save_ocr_cache(ocr_cache_path, ocr_cache)

    # =========================================================================
    # 6B_CGT_EDGE: 35 contrast-perturbed real-banner GT + 24 edge-feature controls
    # =========================================================================
    if "6b_cgt_edge" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm6_{args.backbone}_6b_cgt_edge.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        cgt_list = json.loads((args.arm6_data / "contrast_gt.json").read_text(encoding="utf-8"))[:lim]
        edge_list = json.loads((args.arm6_data / "edge_controls.json").read_text(encoding="utf-8"))[:lim]
        print(f"[arm6:6b_cgt_edge] backbone={args.backbone} cgt={len(cgt_list)} edge={len(edge_list)}", flush=True)

        for item in cgt_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / item["gt_rel"])
            s_gt, t_gt = gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            r_hyb, hs_d, ht_d, hm = _make_pair_ocr_rule(u8_s, u8_t, "hybrid", ocr_cache, f"6b_cgt|{pid}|hyb")
            orig_hw = (u8_s.shape[0] - item["bar_h_src"], u8_s.shape[1])

            for trt in ("raw", "ocr_hybrid_crop", "blind_crop15"):
                key = ("6b_cgt", pid, args.backbone, trt)
                if key in done:
                    continue
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="6b_cgt", dataset="contrast_gt", vendor=item["vendor"], pair_id=pid,
                    overlap_status="overlapping_gt", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=item["bar_h_src"], gt_bar_h_tgt=item["bar_h_tgt"], git_commit=commit,
                )
                try:
                    mask_r = uncrop_r = None
                    if trt == "raw":
                        se, te = s_f, t_f
                        mask_r = r_hyb
                        row.update(det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm)
                    elif trt == "ocr_hybrid_crop":
                        row.update(det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm)
                        if r_hyb is not None:
                            se, te = crop_overlay(s_f, t_f, r_hyb)
                            uncrop_r = r_hyb
                            row.update(crop_side=r_hyb.side, rows_src=r_hyb.rows_src, rows_tgt=r_hyb.rows_tgt)
                        else:
                            se, te = s_f, t_f
                    else:
                        se, te, b_r = _apply_blind_crop15(s_f, t_f)
                        uncrop_r = b_r
                        row.update(det_flag_s=1, det_flag_t=1, det_mode="blind15", crop_side="bottom", rows_src=b_r.rows_src, rows_tgt=b_r.rows_tgt)
                    row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                    met = _run_one_main(
                        matcher, se, te, pair_seed(0, f"6bc|{pid}|{trt}"),
                        u8_s.shape[0], u8_t.shape[0], item["bar_h_src"], item["bar_h_tgt"],
                        src_gt=s_gt, tgt_gt=t_gt, uncrop_rule=uncrop_r, orig_hw=orig_hw, mask_rule=mask_r,
                    )
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()

        for item in edge_list:
            pid = item["pair_id"]
            key = ("6b_edge", pid, args.backbone, "raw")
            if key in done:
                continue
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / item["gt_rel"])
            s_gt, t_gt = gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            _, hs_d, ht_d, hm = _make_pair_ocr_rule(u8_s, u8_t, "hybrid", ocr_cache, f"6b_edge|{pid}|hyb")
            row = {k: "" for k in FIELDS_MAIN}
            row.update(
                module="6b_edge", dataset="edge_controls", vendor=item["edge_side"], pair_id=pid,
                overlap_status="edge_microstructure_gt", backbone=args.backbone, treatment="raw", seed=0,
                h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                h_s_eff=u8_s.shape[0], w_s_eff=u8_s.shape[1], h_t_eff=u8_t.shape[0], w_t_eff=u8_t.shape[1],
                gt_bar_h_src=0, gt_bar_h_tgt=0, det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm, git_commit=commit,
            )
            try:
                met = _run_one_main(
                    matcher, s_f, t_f, pair_seed(0, f"6be|{pid}"),
                    u8_s.shape[0], u8_t.shape[0], 0, 0,
                    src_gt=s_gt, tgt_gt=t_gt, orig_hw=(u8_s.shape[0], u8_s.shape[1]),
                )
                row.update(met)
            except Exception as e:
                row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
            writer.writerow(row)
            fp.flush()
        fp.close()
        _save_ocr_cache(ocr_cache_path, ocr_cache)

    # Load AmalgaMatch & External only if needed
    need_am_ext = any(m in mods for m in ("6c_synth_e2e", "6d_am_blind_e2e", "6e_5seed_tau"))
    if need_am_ext:
        am_loader = AmalgaMatchLoader(args.amalgamatch_root)
        ext_loader = MaterialsPoolLoader(args.external_root)
        am_by_id = {r.pair_id: r for r in am_loader.records}
        ext_by_id = {r.pair_id: r for r in ext_loader.records}
        am_cache: OrderedDict[str, object] = OrderedDict()
        ext_cache: OrderedDict[str, object] = OrderedDict()
        MAX_PAIR_CACHE = 2

        def get_pair(ds: str, pid: str):
            cache = am_cache if ds == "amalgamatch" else ext_cache
            if pid in cache:
                cache.move_to_end(pid)
                return cache[pid]
            loader = am_loader if ds == "amalgamatch" else ext_loader
            rec_map = am_by_id if ds == "amalgamatch" else ext_by_id
            while len(cache) >= MAX_PAIR_CACHE:
                cache.popitem(last=False)
                gc.collect()
            val = loader.load_pair(rec_map[pid])
            cache[pid] = val
            return val

    # =========================================================================
    # 6C_SYNTH_E2E: 40-pair synthetic suite under LIVE deployed ocr_hybrid_crop,
    # blind_crop15, and full-frame OCR masking on floating interior bars (S04, S07, S16)
    # =========================================================================
    if "6c_synth_e2e" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm6_{args.backbone}_6c_synth_e2e.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        mv40 = [tuple(ln.strip().split("|", 1)) for ln in (ROOT / "results/arm4/pairs_multivendor.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:lim]
        print(f"[arm6:6c_synth_e2e] backbone={args.backbone} pairs={len(mv40)}", flush=True)

        for ds, pid in mv40:
            pair = get_pair(ds, pid)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])

            # 1. Five vendor bar styles -> LIVE deployed ocr_hybrid_crop + blind_crop15
            for style in VENDOR_STYLES_5:
                p_seed = pair_seed(0, f"inj|{ds}|{pid}|{style}")
                s_inj, bh_s = inject_overlay(pair.source, style, variant="src", seed=p_seed)
                t_inj, bh_t = inject_overlay(pair.target, style, variant="tgt", seed=p_seed)
                u8_s, u8_t = _to_u8(s_inj), _to_u8(t_inj)
                r_hyb, hs_d, ht_d, hm = _make_pair_ocr_rule(u8_s, u8_t, "hybrid", ocr_cache, f"6c|{ds}|{pid}|{style}|hyb")

                for mode in ("ocr_hybrid_crop", "blind_crop15"):
                    trt = f"{style}__{mode}"
                    key = ("6c_synth", pid, args.backbone, trt)
                    if key in done:
                        continue
                    row = {k: "" for k in FIELDS_MAIN}
                    row.update(
                        module="6c_synth", dataset=ds, vendor=style, pair_id=pid,
                        overlap_status="synthetic_gt", backbone=args.backbone, treatment=trt, seed=0,
                        h_s=s_inj.shape[0], w_s=s_inj.shape[1], h_t=t_inj.shape[0], w_t=t_inj.shape[1],
                        gt_bar_h_src=bh_s, gt_bar_h_tgt=bh_t, git_commit=commit,
                    )
                    try:
                        uncrop_r = None
                        if mode == "ocr_hybrid_crop":
                            row.update(det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm)
                            if r_hyb is not None:
                                se, te = crop_overlay(s_inj, t_inj, r_hyb)
                                uncrop_r = r_hyb
                                row.update(crop_side=r_hyb.side, rows_src=r_hyb.rows_src, rows_tgt=r_hyb.rows_tgt)
                            else:
                                se, te = s_inj, t_inj
                        else:
                            se, te, b_r = _apply_blind_crop15(s_inj, t_inj)
                            uncrop_r = b_r
                            row.update(det_flag_s=1, det_flag_t=1, det_mode="blind15", crop_side="bottom", rows_src=b_r.rows_src, rows_tgt=b_r.rows_tgt)
                        row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                        met = _run_one_main(
                            matcher, se, te, pair_seed(0, f"6cs|{ds}|{pid}|{trt}"),
                            s_inj.shape[0], t_inj.shape[0], bh_s, bh_t,
                            src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, uncrop_rule=uncrop_r, orig_hw=orig_hw,
                        )
                        row.update(met)
                    except Exception as e:
                        row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                    writer.writerow(row)
                    fp.flush()

            # 2. Floating interior scale bar + corner logo -> raw + full-frame OCR box masking!
            trt_int = "interior_overlay__full_ocr_mask"
            key = ("6c_synth", pid, args.backbone, trt_int)
            if key not in done:
                p_seed = pair_seed(0, f"inj|{ds}|{pid}|interior_overlay")
                s_inj, bh_s = inject_overlay(pair.source, "interior_overlay", variant="src", seed=p_seed)
                t_inj, bh_t = inject_overlay(pair.target, "interior_overlay", variant="tgt", seed=p_seed)
                u8_s, u8_t = _to_u8(s_inj), _to_u8(t_inj)
                fk = f"6c_full|{ds}|{pid}"
                if fk in ocr_cache:
                    boxes_s = [tuple(b) for b in ocr_cache[fk]["bs"]]
                    boxes_t = [tuple(b) for b in ocr_cache[fk]["bt"]]
                else:
                    boxes_s, _ = detect_ocr_fullframe_boxes(u8_s)
                    boxes_t, _ = detect_ocr_fullframe_boxes(u8_t)
                    ocr_cache[fk] = dict(bs=[list(b) for b in boxes_s], bt=[list(b) for b in boxes_t])
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="6c_synth", dataset=ds, vendor="interior_overlay", pair_id=pid,
                    overlap_status="synthetic_gt", backbone=args.backbone, treatment=trt_int, seed=0,
                    h_s=s_inj.shape[0], w_s=s_inj.shape[1], h_t=t_inj.shape[0], w_t=t_inj.shape[1],
                    h_s_eff=s_inj.shape[0], w_s_eff=s_inj.shape[1], h_t_eff=t_inj.shape[0], w_t_eff=t_inj.shape[1],
                    gt_bar_h_src=0, gt_bar_h_tgt=0, det_flag_s=int(len(boxes_s) > 0), det_flag_t=int(len(boxes_t) > 0),
                    det_mode=f"full_ocr:{len(boxes_s)}|{len(boxes_t)}", git_commit=commit,
                )
                try:
                    met = _run_one_main(
                        matcher, s_inj, t_inj, pair_seed(0, f"6cs|{ds}|{pid}|{trt_int}"),
                        s_inj.shape[0], t_inj.shape[0], 0, 0,
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw,
                        full_boxes_s=boxes_s, full_boxes_t=boxes_t,
                    )
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()
        fp.close()
        _save_ocr_cache(ocr_cache_path, ocr_cache)

    # =========================================================================
    # 6D_AM_BLIND_E2E: Blind-routed AmalgaMatch (187) under deployed ocr_hybrid_crop + blind_crop15
    # =========================================================================
    am_ocr_rules: dict[str, tuple[CropRule | None, int, int, str]] = {}
    if "6d_am_blind_e2e" in mods or "6e_5seed_tau" in mods:
        print(f"[arm6] Computing deployed OCR-hybrid routing on AmalgaMatch ({len(am_loader.records[:lim])} pairs)...", flush=True)
        path_ocr_cache: dict[str, object] = {}
        for idx_r, rec in enumerate(am_loader.records[:lim], 1):
            sp, tp = str(rec.source_path), str(rec.target_path)
            ck_p = f"6d_am|{rec.pair_id}|hyb"
            if ck_p in ocr_cache:
                c = ocr_cache[ck_p]
                rule = CropRule("overlay_ocr", c["side"], int(c["rs"]), int(c["rt"])) if c["side"] else None
                am_ocr_rules[rec.pair_id] = (rule, int(c["ds"]), int(c["dt"]), str(c["m"]))
                continue
            if sp not in path_ocr_cache:
                g_s = read_gray_u8(Path(sp))
                path_ocr_cache[sp] = detect_ocr_hybrid(g_s)
                del g_s
            if tp not in path_ocr_cache:
                g_t = read_gray_u8(Path(tp))
                path_ocr_cache[tp] = detect_ocr_hybrid(g_t)
                del g_t
            rs, rt = path_ocr_cache[sp], path_ocr_cache[tp]
            det_s, det_t = int(rs.detected), int(rt.detected)
            m_str = f"{rs.mode}|{rt.mode}"
            if rs.detected and rt.detected and rs.side == rt.side:
                rule = CropRule("overlay_ocr", rs.side, int(rs.crop_h_px), int(rt.crop_h_px))
            elif rs.detected and not rt.detected:
                rule = CropRule("overlay_ocr", rs.side, int(rs.crop_h_px), 0)
            elif rt.detected and not rs.detected:
                rule = CropRule("overlay_ocr", rt.side, 0, int(rt.crop_h_px))
            else:
                rule = None
            ocr_cache[ck_p] = dict(
                side=rule.side if rule else "", rs=int(rule.rows_src) if rule else 0,
                rt=int(rule.rows_tgt) if rule else 0, ds=det_s, dt=det_t, m=m_str,
                ms_s=round(float(rs.runtime_ms), 1), ms_t=round(float(rt.runtime_ms), 1),
            )
            am_ocr_rules[rec.pair_id] = (rule, det_s, det_t, m_str)
            if idx_r % 30 == 0:
                _save_ocr_cache(ocr_cache_path, ocr_cache)
                gc.collect()
        _save_ocr_cache(ocr_cache_path, ocr_cache)

    if "6d_am_blind_e2e" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm6_{args.backbone}_6d_am_blind.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        print(f"[arm6:6d_am_blind_e2e] backbone={args.backbone} pairs={len(am_ocr_rules)}", flush=True)
        for rec in am_loader.records[:lim]:
            pid = rec.pair_id
            pair = get_pair("amalgamatch", pid)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            r_hyb, hs_d, ht_d, hm = am_ocr_rules[pid]
            gt_bh = 188 if "MoTaTiZrHf" in rec.subclass else 0
            for trt in ("ocr_hybrid_e2e", "blind_crop15"):
                key = ("6d_am", pid, args.backbone, trt)
                if key in done:
                    continue
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="6d_am", dataset="amalgamatch", vendor=rec.group, pair_id=pid,
                    overlap_status="am_gt", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=orig_hw[0], w_s=orig_hw[1], h_t=pair.target.shape[0], w_t=pair.target.shape[1],
                    gt_bar_h_src=gt_bh, gt_bar_h_tgt=gt_bh, git_commit=commit,
                )
                try:
                    uncrop_r = None
                    if trt == "ocr_hybrid_e2e":
                        row.update(det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm)
                        if r_hyb is not None:
                            se, te = crop_overlay(pair.source, pair.target, r_hyb)
                            uncrop_r = r_hyb
                            row.update(crop_side=r_hyb.side, rows_src=r_hyb.rows_src, rows_tgt=r_hyb.rows_tgt)
                        else:
                            se, te = pair.source, pair.target
                    else:
                        se, te, b_r = _apply_blind_crop15(pair.source, pair.target)
                        uncrop_r = b_r
                        row.update(det_flag_s=1, det_flag_t=1, det_mode="blind15", crop_side="bottom", rows_src=b_r.rows_src, rows_tgt=b_r.rows_tgt)
                    row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                    met = _run_one_main(
                        matcher, se, te, pair_seed(0, f"6d|{pid}|{trt}"),
                        orig_hw[0], pair.target.shape[0], gt_bh, gt_bh,
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, uncrop_rule=uncrop_r, orig_hw=orig_hw,
                    )
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()
        fp.close()

    # =========================================================================
    # 6E_5SEED_TAU: 5 paired seeds (dense) / 1 seed (sparse/semi) on blind-routed
    # AmalgaMatch (187) + External-58 (58) with DECOUPLED tau_fit x tau_QC on ONE
    # fixed correspondence set per (pair, seed), PLUS 5-seed 24-pair 4-vendor remedies!
    # =========================================================================
    if "6e_5seed_tau" in mods:
        fp, writer, done = _open_csv(
            args.out_dir / f"arm6_{args.backbone}_6e_tau.csv",
            FIELDS_6E_TAU,
            ("dataset", "pair_id", "backbone", "seed", "tau_fit_name", "tau_qc_name"),
        )
        seeds = [0, 1, 2, 3, 4] if args.backbone in DENSE_BACKBONES else [0]
        d4a_ref = pd.read_csv(ROOT / "results/arm4/arm4_ma_roma_4a.csv")
        ext58_ids = sorted(d4a_ref[d4a_ref["dataset"] != "amalgamatch"]["pair_id"].unique())
        q_items = [("amalgamatch", r.pair_id) for r in am_loader.records[:lim]] + [("external", pid) for pid in ext58_ids[:lim]]
        print(f"[arm6:6e_5seed_tau] backbone={args.backbone} items={len(q_items)} x seeds={seeds}", flush=True)

        for idx_q, (ds, pid) in enumerate(q_items, 1):
            pair = get_pair(ds, pid)
            rec = am_by_id[pid] if ds == "amalgamatch" else ext_by_id[pid]
            hs0, ws0 = pair.source.shape[:2]
            ht0, wt0 = pair.target.shape[:2]
            diag0 = math.hypot(hs0, ws0)
            mpx_scale = max(hs0, ws0) / 832.0
            tau_fits = [
                ("t5p5", 5.5),
                ("t2mpx", max(2.5, 2.0 * mpx_scale)),
                ("t03pct", max(2.5, 0.003 * diag0)),
            ]
            # Blind deployed routing on AM; bar-free on Ext-58
            uncrop_r = None
            se, te = pair.source, pair.target
            if ds == "amalgamatch":
                r_hyb, _, _, _ = am_ocr_rules[pid]
                if r_hyb is not None:
                    se, te = crop_overlay(pair.source, pair.target, r_hyb)
                    uncrop_r = r_hyb
            h_se, w_se = se.shape[:2]
            h_te, w_te = te.shape[:2]
            scene = rec.subclass if ds == "amalgamatch" else rec.cluster
            grp = rec.group if ds == "amalgamatch" else rec.component
            cl = rec.subclass if ds == "amalgamatch" else rec.cluster

            for sd in seeds:
                # Check if all tau combos for this (ds, pid, sd) are already done
                all_done = True
                for tf_n, _ in tau_fits:
                    for tq_n in ("coupled", "qc5p5", "qc2mpx"):
                        if (ds, pid, args.backbone, str(sd), tf_n, tq_n) not in done:
                            all_done = False
                            break
                if all_done:
                    continue

                seed_everything(pair_seed(sd, f"6e|{ds}|{pid}|s{sd}"))
                try:
                    corr = matcher.match(se, te)
                except Exception:
                    corr = Correspondences(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))

                for tf_n, tf_px in tau_fits:
                    est = None
                    H_eff = None
                    mu_ed = med_ed = pct_diag = fl_px = None
                    if len(corr) >= 4:
                        try:
                            est = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=tf_px, max_iters=3_000, confidence=0.999)["gric"]
                            H_eff = est.as_3x3()
                            H_orig = uncrop_homography(H_eff, uncrop_r)
                            rm = registration_metrics(project(H_orig, pair.gt.tgt_xy), pair.gt.src_xy)
                            mu_ed, med_ed = float(rm.mu_err), float(rm.med_err)
                            pct_diag = 100.0 * mu_ed / diag0
                            base0 = extract_single_pass_detectors(corr, est, h_se, w_se, h_te, w_te)
                            fl_px = base0["frame_lock_err_px"]
                        except Exception:
                            est = None

                    qc_specs = [
                        ("coupled", tf_px),
                        ("qc5p5", 5.5),
                        ("qc2mpx", max(2.5, 2.0 * mpx_scale)),
                    ]
                    for tq_n, tq_px in qc_specs:
                        key = (ds, pid, args.backbone, str(sd), tf_n, tq_n)
                        if key in done:
                            continue
                        row = {k: "" for k in FIELDS_6E_TAU}
                        row.update(
                            dataset=ds, pair_id=pid, scene=scene, group=grp, cluster=cl,
                            backbone=args.backbone, seed=sd,
                            tau_fit_name=tf_n, tau_fit_px=_fmt(tf_px, 3),
                            tau_qc_name=tq_n, tau_qc_px=_fmt(tq_px, 3),
                            h_s=hs0, w_s=ws0, h_t=ht0, w_t=wt0, det_cropped=int(uncrop_r is not None),
                            n_matches=len(corr), git_commit=commit,
                        )
                        if est is not None and H_eff is not None:
                            qcm = _compute_decoupled_qc(corr, H_eff, h_se, w_se, h_te, w_te, tq_px)
                            row.update(
                                valid_fit=1, family=est.family, n_inliers_fit=int(est.n_inliers),
                                mu_ed=_fmt(mu_ed, 4), med_ed=_fmt(med_ed, 4), mu_ed_pct_diag=_fmt(pct_diag, 4),
                                frame_lock_err_px=_fmt(fl_px, 4), status="ok", **qcm,
                            )
                        else:
                            row.update(valid_fit=0, n_inliers_fit=0, n_inliers_qc=0, status="failed")
                        writer.writerow(row)
                fp.flush()
            if idx_q % 20 == 0:
                _free_mem()
            if idx_q % 40 == 0 or idx_q == len(q_items):
                print(f"  [6e_tau|{idx_q}/{len(q_items)}|{time.perf_counter()-t_all:6.1f}s] {args.backbone}", flush=True)
        fp.close()

        # 5-seed 24-pair 4-vendor remediation comparison for dense matchers (S03 TOST & remedy-vs-remedy!)
        if args.backbone in DENSE_BACKBONES:
            fp2, w2, done2 = _open_csv(args.out_dir / f"arm6_{args.backbone}_6e_remedy5s.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment", "seed"))
            mv24 = [tuple(ln.strip().split("|", 1)) for ln in (ROOT / "results/arm4/pairs_multivendor_remedy.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:lim]
            print(f"[arm6:6e_remedy5s] backbone={args.backbone} 24-pair x 4 vendors x 5 seeds", flush=True)
            for ds, pid in mv24:
                pair = get_pair(ds, pid)
                orig_hw = (pair.source.shape[0], pair.source.shape[1])
                for style in REMEDY_VENDORS_4:
                    p_seed = pair_seed(0, f"inj|{ds}|{pid}|{style}")
                    s_inj, bh_s = inject_overlay(pair.source, style, variant="src", seed=p_seed)
                    t_inj, bh_t = inject_overlay(pair.target, style, variant="tgt", seed=p_seed)
                    u8_s, u8_t = _to_u8(s_inj), _to_u8(t_inj)
                    r_hyb, hs_d, ht_d, hm = _make_pair_ocr_rule(u8_s, u8_t, "hybrid", ocr_cache, f"6c|{ds}|{pid}|{style}|hyb")
                    for sd in (0, 1, 2, 3, 4):
                        for rmode in ("raw", "ocr_hybrid_crop", "ocr_hybrid_fill"):
                            trt = f"{style}__{rmode}"
                            key = ("6e_rem", pid, args.backbone, trt, str(sd))
                            if key in done2:
                                continue
                            row = {k: "" for k in FIELDS_MAIN}
                            row.update(
                                module="6e_rem", dataset=ds, vendor=style, pair_id=pid,
                                overlap_status="remedy24_5seed", backbone=args.backbone, treatment=trt, seed=sd,
                                h_s=s_inj.shape[0], w_s=s_inj.shape[1], h_t=t_inj.shape[0], w_t=t_inj.shape[1],
                                gt_bar_h_src=bh_s, gt_bar_h_tgt=bh_t, det_flag_s=hs_d, det_flag_t=ht_d, det_mode=hm,
                                git_commit=commit,
                            )
                            try:
                                mask_r = uncrop_r = None
                                if rmode == "raw":
                                    se, te = s_inj, t_inj
                                    mask_r = r_hyb
                                elif rmode == "ocr_hybrid_crop":
                                    if r_hyb is not None:
                                        se, te = crop_overlay(s_inj, t_inj, r_hyb)
                                        uncrop_r = r_hyb
                                        row.update(crop_side=r_hyb.side, rows_src=r_hyb.rows_src, rows_tgt=r_hyb.rows_tgt)
                                    else:
                                        se, te = s_inj, t_inj
                                else:
                                    if r_hyb is not None:
                                        se, te = inpaint_overlay(s_inj, t_inj, r_hyb, seed=pair_seed(sd, f"fill|{pid}|{style}"))
                                        row.update(crop_side=r_hyb.side, rows_src=r_hyb.rows_src, rows_tgt=r_hyb.rows_tgt)
                                    else:
                                        se, te = s_inj, t_inj
                                row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                                met = _run_one_main(
                                    matcher, se, te, pair_seed(sd, f"6er|{ds}|{pid}|{trt}|s{sd}"),
                                    s_inj.shape[0], t_inj.shape[0], bh_s, bh_t,
                                    src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, uncrop_rule=uncrop_r, orig_hw=orig_hw,
                                    mask_rule=mask_r,
                                )
                                row.update(met)
                            except Exception as e:
                                row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                            w2.writerow(row)
                    fp2.flush()
                    _free_mem()
            fp2.close()

    _save_ocr_cache(ocr_cache_path, ocr_cache)
    print(f"[arm6] DONE backbone={args.backbone} in {time.perf_counter()-t_all:.1f}s (ocr_cache={len(ocr_cache)} keys)", flush=True)


if __name__ == "__main__":
    main()
