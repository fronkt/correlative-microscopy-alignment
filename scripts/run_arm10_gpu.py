"""Study 10 (Arm 10) GPU runner: Round-9 Blind Tribunal Option A experiments.

Strictly preserves frozen `src/cma/` (commit `ef69de6`) and `scripts/v7_detectors.py` (commit `27b3084`).
Uses the exact unified fixed-affine MAGSAC++ (10,000 iters, conf 0.999) pipeline from `run_arm9.py`.

Modules (`--modules`, default `10a_velox_frontier,10b_synth_craft_frontier,10c_other_cohorts`):
  10a_velox_frontier : Velox-66 (5 seeds 0..4 for dense matchers; seed 0 for sparse/semi):
      - Blind-crop frontier (A05): blind_bot05/08/10/15, blind_tb05/10/15, blind_all03/05/10
        (combining with Arm 9 raw/blind_bot18/blind_all15 for 13 points spanning 49%-100% area).
      - Missing detectors/operators (A10, A28): adaptive_band_24, ocr_hybrid_tiled, ocr_mask
        (zero-edit correspondence masking on raw forward pass), ocr_fill (matched-noise fill),
        ocr_pad_native (A28 resolution-matched neutral pad to native H x W + mask).
      - Downstream metrics (A05): post-registration specimen FOV overlap + 50-iter Sobel-ECC
        local affine refinement error (`ecc_ref_mu_ed_px`) on every row.
      - Wider MAGSAC++ tau sweep (A29): refits raw & ocr_hybrid_tiled correspondences at
        tau in {5.5, 10.0, 15.0, 20.0, 30.0} native px -> `arm10_<bb>_velox_tau_wide.csv`.
  10b_synth_craft_frontier : Synthetic 40 x 5 = 200 pairs (seed 0):
      - `craft_unit_band` (GPU EasyOCR CRAFT + RapidOCR unit filter + band refinement, A10)
        and `adaptive_band_24` on all 200 synthetic pairs (all 5 vendor styles).
      - Synthetic blind-crop frontier (`blind_bot05/08/10/15`, `blind_tb08/15`, `blind_all05/10/15`)
        on `zeiss_same` + `tescan_3line` (80 pairs).
  10c_other_cohorts : Contrast-GT 35, Real Non-Overlapping 24, Prospective Non-Overlapping 65,
      and Prospective Warped 30 (seed 0) under `adaptive_band_24`, `cascade_hdr_band_ocr`,
      and `combined_tiled_auto2d` (exact Table-3 auto-2D suppression rule, A01).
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

from run_arm9 import (  # noqa: E402
    DENSE_BACKBONES,
    FIELDS as ARM9_FIELDS,
    _border_frac_at,
    _fit_affine_direct,
    _fmt,
    _frame_lock_err,
    _gt_banner_inlier_fracs,
    _hull_area_frac,
    _interior_max_ncc,
    _open_csv,
    _to_f32_rgb,
    _to_u8,
    _uncrop_H,
    git_commit,
    velox_gt_bar_h,
)
from run_baselines_A import RANSAC_PX, make_matcher  # noqa: E402
from v5_ocr_detector import _UNIT_RE, _get_ocr, _refine_opaque_band_height  # noqa: E402
from v6_detectors import detect_ocr_hybrid_tiled, detect_pixel_band_adaptive  # noqa: E402
from v7_detectors import detect_pair_static_overlay  # noqa: E402

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.matchers.base import Correspondences  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import _inpaint_band, inject_overlay  # noqa: E402
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

VENDOR_STYLES_5 = ("velox_same", "zeiss_same", "zeiss_diff", "jeol_same", "tescan_3line")
TAU_WIDE_LIST = (5.5, 10.0, 15.0, 20.0, 30.0)

FIELDS = list(ARM9_FIELDS) + ["fov_overlap_frac", "ecc_ref_mu_ed_px", "ecc_ref_acc_1pct"]
TAU_WIDE_FIELDS = [
    "pair_id", "vendor", "backbone", "treatment", "seed", "tau_px",
    "n_matches_in", "n_inliers_aff", "valid_fit", "mu_ed_aff", "mu_ed_aff_pct_diag",
    "frame_lock_err_px", "f_inl_gtbar_both", "f_border_12", "s1_conf", "s_inl",
]


def _apply_geom(
    im_s: np.ndarray,
    im_t: np.ndarray,
    geom: tuple[str, int, int, int, int, int, int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], tuple[int, int], float, float]:
    """Apply general crop geometry (mode, top_s, bot_s, lr_s, top_t, bot_t, lr_t).

    Returns (sc, tc, off_s=(ox,oy), off_t=(ox,oy), ret_s, ret_t).
    """
    mode, ts, bs, lrs, tt, bt, lrt = geom
    hs, ws = im_s.shape[:2]
    ht, wt = im_t.shape[:2]
    if mode == "none" or (ts == 0 and bs == 0 and lrs == 0 and tt == 0 and bt == 0 and lrt == 0):
        return im_s, im_t, (0, 0), (0, 0), 1.0, 1.0

    y0s = min(ts, max(0, hs - 32))
    y1s = max(y0s + 32, hs - bs)
    x0s = min(lrs, max(0, (ws - 32) // 2))
    x1s = max(x0s + 32, ws - lrs)

    y0t = min(tt, max(0, ht - 32))
    y1t = max(y0t + 32, ht - bt)
    x0t = min(lrt, max(0, (wt - 32) // 2))
    x1t = max(x0t + 32, wt - lrt)

    sc = im_s[y0s:y1s, x0s:x1s]
    tc = im_t[y0t:y1t, x0t:x1t]
    ret_s = float(sc.shape[0] * sc.shape[1]) / float(max(hs * ws, 1))
    ret_t = float(tc.shape[0] * tc.shape[1]) / float(max(ht * wt, 1))
    return sc, tc, (x0s, y0s), (x0t, y0t), ret_s, ret_t


def _fov_overlap_frac(H_orig: np.ndarray, hs_sp: int, ws: int, ht_sp: int, wt: int) -> float:
    """Fraction of target specimen domain mapped inside source specimen domain under H_orig."""
    try:
        xs = np.linspace(0.02 * wt, 0.98 * wt, 16)
        ys = np.linspace(0.02 * ht_sp, 0.98 * ht_sp, 16)
        gx, gy = np.meshgrid(xs, ys)
        pts = np.stack([gx.ravel(), gy.ravel()], axis=1)
        pr = project(H_orig, pts)
        inside = (pr[:, 0] >= 0.0) & (pr[:, 0] <= float(ws)) & (pr[:, 1] >= 0.0) & (pr[:, 1] <= float(hs_sp))
        return float(inside.mean())
    except Exception:
        return 0.0


def _sobel_mag_u8(u8: np.ndarray) -> np.ndarray:
    gx = cv2.Sobel(u8.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(u8.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    m = np.hypot(gx, gy)
    return (m - m.mean()) / (m.std() + 1e-6)


def _ecc_refine_from_H(
    u8_s: np.ndarray,
    u8_t: np.ndarray,
    H_orig: np.ndarray,
    bs_sp: int,
    bt_sp: int,
    src_gt: np.ndarray | None,
    tgt_gt: np.ndarray | None,
    orig_hw: tuple[int, int],
) -> tuple[float | None, int]:
    """Run 50-iter Sobel-magnitude ECC local affine refinement starting from H_orig on specimen region."""
    if src_gt is None or tgt_gt is None or H_orig is None or not np.all(np.isfinite(H_orig)):
        return None, 0
    try:
        hs, ws = u8_s.shape[:2]
        ht, wt = u8_t.shape[:2]
        # Operate on specimen interior (removing true banner rows so local refinement doesn't re-lock!)
        s_sp = u8_s[: max(64, hs - bs_sp), :] if bs_sp > 0 else u8_s
        t_sp = u8_t[: max(64, ht - bt_sp), :] if bt_sp > 0 else u8_t
        sc = min(1.0, 512.0 / max(s_sp.shape[0], s_sp.shape[1], t_sp.shape[0], t_sp.shape[1]))
        s_ds = cv2.resize(s_sp, (max(32, int(round(s_sp.shape[1] * sc))), max(32, int(round(s_sp.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
        t_ds = cv2.resize(t_sp, (max(32, int(round(t_sp.shape[1] * sc))), max(32, int(round(t_sp.shape[0] * sc)))), interpolation=cv2.INTER_AREA)
        sm_s = _sobel_mag_u8(s_ds)
        sm_t = _sobel_mag_u8(t_ds)
        # OpenCV findTransformECC(template=t_ds, input=s_ds, warpMatrix) expects mapping s_ds -> t_ds (or inverse with WARP_INVERSE_MAP)
        # Using WARP_INVERSE_MAP: warpMatrix maps template (t_ds) -> input (s_ds), i.e., exact H_t2s in ds coords!
        S_fwd = np.diag([sc, sc, 1.0])
        S_inv = np.diag([1.0 / sc, 1.0 / sc, 1.0])
        H_ds = S_fwd @ H_orig @ S_inv
        W_cur = H_ds[:2, :].astype(np.float32)
        if not np.all(np.isfinite(W_cur)):
            return None, 0
        converged = False
        for gf, n_it in ((7, 40), (3, 60)):
            try:
                crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, n_it, 1e-4)
                _, W_cur = cv2.findTransformECC(sm_t, sm_s, W_cur, cv2.MOTION_AFFINE, crit, None, gf)
                converged = True
            except Exception:
                pass
        if not converged:
            return None, 0
        H_ref_ds = np.vstack([W_cur.astype(np.float64), [0.0, 0.0, 1.0]])
        H_ref = S_inv @ H_ref_ds @ S_fwd
        if not np.all(np.isfinite(H_ref)):
            return None, 0
        rm = registration_metrics(project(H_ref, tgt_gt), src_gt)
        mu = float(rm.mu_err)
        diag = math.hypot(orig_hw[0], orig_hw[1])
        return mu, int((100.0 * mu / diag) <= 1.0)
    except Exception:
        # If ECC fails to converge, keep initial H_orig score as fallback indicator (return None so failure is visible!)
        return None, 0


def _score_corr(
    corr: Correspondences,
    hs_orig: int,
    ws_orig: int,
    ht_orig: int,
    wt_orig: int,
    h_se: int,
    w_se: int,
    h_te: int,
    w_te: int,
    off_s: tuple[int, int],
    off_t: tuple[int, int],
    ret_s: float,
    ret_t: float,
    gt_bar_s: int,
    gt_bar_t: int,
    src_gt: np.ndarray | None,
    tgt_gt: np.ndarray | None,
    orig_hw: tuple[int, int] | None,
    tau_px: float = RANSAC_PX,
    u8_s_orig: np.ndarray | None = None,
    u8_t_orig: np.ndarray | None = None,
    run_ecc_ref: bool = False,
    n_matches_raw: int | None = None,
    runtime_fwd_s: float = 0.0,
) -> dict:
    n_m = len(corr)
    n_m_raw = n_matches_raw if n_matches_raw is not None else n_m
    H_crop, inl_mask = _fit_affine_direct(corr, tau_px=tau_px, max_iters=10_000)
    base = dict(
        h_s_eff=h_se, w_s_eff=w_se, h_t_eff=h_te, w_t_eff=w_te,
        ret_area_s=_fmt(ret_s, 4), ret_area_t=_fmt(ret_t, 4),
        n_matches_raw=n_m_raw, n_matches=n_m, runtime_fwd_s=_fmt(runtime_fwd_s, 3),
    )
    if H_crop is None or inl_mask is None:
        base.update(dict(
            n_inliers_aff=0, valid_fit=0, mu_ed_aff="inf", med_ed_aff="inf", mu_ed_aff_pct_diag="inf",
            mu_ed_hom="inf", mu_ed_gric="inf", gric_family="none", s1_conf="-inf", s_inl="0.000000",
            mean_conf_inliers="0.000000", mean_inlier_residual="inf", hull_area_tgt_frac="0.000000",
            f_border_12="1.000000", f_border_15="1.000000", f_border_18="1.000000", f_border_20="1.000000",
            f_inl_gtbar_any="0.000000", f_inl_gtbar_both="0.000000", frame_lock_err_px="inf",
            fov_overlap_frac="0.0000", ecc_ref_mu_ed_px="", ecc_ref_acc_1pct="",
            status="ok", error="", error_kind="",
        ))
        return base

    H_orig = _uncrop_H(H_crop, off_s, off_t)
    inl_s = corr.a_xy[inl_mask]
    inl_t = corr.b_xy[inl_mask]
    inl_c = corr.confidence[inl_mask]
    n_inl = int(inl_mask.sum())
    s1_conf = float(np.sum(inl_c))
    s_inl = float(n_inl) / float(max(n_m, 1))
    mean_c = float(np.mean(inl_c)) if n_inl > 0 else 0.0
    proj_inl = project(H_crop, inl_t)
    mean_res = float(np.mean(np.linalg.norm(proj_inl - inl_s, axis=1))) if n_inl > 0 else float("inf")
    hull_f = _hull_area_frac(inl_t, h_te, w_te)
    fb12 = _border_frac_at(inl_s, inl_t, h_se, w_se, h_te, w_te, 0.12)
    fb15 = _border_frac_at(inl_s, inl_t, h_se, w_se, h_te, w_te, 0.15)
    fb18 = _border_frac_at(inl_s, inl_t, h_se, w_se, h_te, w_te, 0.18)
    fb20 = _border_frac_at(inl_s, inl_t, h_se, w_se, h_te, w_te, 0.20)
    f_any, f_both = _gt_banner_inlier_fracs(inl_s, inl_t, hs_orig, ht_orig, gt_bar_s, gt_bar_t, off_s, off_t)
    fr_err = _frame_lock_err(H_crop, h_se, w_se, h_te, w_te)

    mu_aff = med_aff = pct_aff = None
    if src_gt is not None and tgt_gt is not None:
        ohw = orig_hw if orig_hw is not None else (hs_orig, ws_orig)
        rm = registration_metrics(project(H_orig, tgt_gt), src_gt)
        mu_aff, med_aff = float(rm.mu_err), float(rm.med_err)
        pct_aff = 100.0 * mu_aff / math.hypot(ohw[0], ohw[1])

    fov_ov = _fov_overlap_frac(H_orig, hs_orig - gt_bar_s, ws_orig, ht_orig - gt_bar_t, wt_orig)
    ecc_mu, ecc_acc = (None, 0)
    if run_ecc_ref and u8_s_orig is not None and u8_t_orig is not None:
        ohw = orig_hw if orig_hw is not None else (hs_orig, ws_orig)
        ecc_mu, ecc_acc = _ecc_refine_from_H(u8_s_orig, u8_t_orig, H_orig, gt_bar_s, gt_bar_t, src_gt, tgt_gt, ohw)

    base.update(dict(
        n_inliers_aff=n_inl, valid_fit=1,
        mu_ed_aff=_fmt(mu_aff, 4), med_ed_aff=_fmt(med_aff, 4), mu_ed_aff_pct_diag=_fmt(pct_aff, 4),
        mu_ed_hom="", mu_ed_gric="", gric_family="affine",
        s1_conf=_fmt(s1_conf, 4), s_inl=_fmt(s_inl, 6), mean_conf_inliers=_fmt(mean_c, 6),
        mean_inlier_residual=_fmt(mean_res, 4), hull_area_tgt_frac=_fmt(hull_f, 6),
        f_border_12=_fmt(fb12, 6), f_border_15=_fmt(fb15, 6), f_border_18=_fmt(fb18, 6), f_border_20=_fmt(fb20, 6),
        f_inl_gtbar_any=_fmt(f_any, 6), f_inl_gtbar_both=_fmt(f_both, 6), frame_lock_err_px=_fmt(fr_err, 4),
        fov_overlap_frac=_fmt(fov_ov, 4),
        ecc_ref_mu_ed_px=_fmt(ecc_mu, 4) if ecc_mu is not None else "",
        ecc_ref_acc_1pct=str(ecc_acc) if ecc_mu is not None else "",
        status="ok", error="", error_kind="",
    ))
    return base


def _detect_craft_unit_gpu(gray: np.ndarray, craft_reader, ocr_engine) -> tuple[bool, str, int]:
    """GPU EasyOCR CRAFT + identical RapidOCR unit/2-token filter + identical opaque-band refinement."""
    H, W = gray.shape[:2]
    strip_h = max(32, int(round(0.22 * H)))
    for s_name, crop in (("bottom", gray[H - strip_h :, :]), ("top", gray[:strip_h, :])):
        sc = min(1.0, 1024.0 / max(crop.shape[1], 1))
        cs = cv2.resize(crop, (int(round(crop.shape[1] * sc)), max(16, int(round(crop.shape[0] * sc)))), interpolation=cv2.INTER_AREA) if sc < 1.0 else crop
        try:
            horiz, _ = craft_reader.detect(cs, text_threshold=0.70, low_text=0.40, link_threshold=0.40, mag_ratio=1.0)
        except Exception:
            horiz = [[]]
        boxes = horiz[0] if horiz and len(horiz) > 0 else []
        valid_b = []
        for b in boxes:
            x0, x1, y0, y1 = float(b[0]) / sc, float(b[1]) / sc, float(b[2]) / sc, float(b[3]) / sc
            if (x1 - x0) >= 6 and (y1 - y0) >= 5:
                valid_b.append((x0, x1, y0, y1))
        if not valid_b:
            continue
        kept_b, kept_txt = [], []
        for (x0, x1, y0, y1) in valid_b:
            ix0, ix1 = max(0, int(x0) - 4), min(W, int(x1) + 4)
            iy0, iy1 = max(0, int(y0) - 4), min(strip_h, int(y1) + 4)
            patch = crop[iy0:iy1, ix0:ix1]
            if patch.size == 0 or patch.shape[0] < 6 or patch.shape[1] < 8:
                continue
            try:
                rec_out, _ = ocr_engine(cv2.cvtColor(patch, cv2.COLOR_GRAY2RGB), use_det=False, use_cls=False, use_rec=True)
            except Exception:
                rec_out = None
            if not rec_out:
                continue
            item = rec_out[0]
            try:
                if isinstance(item, (list, tuple)) and len(item) >= 3:
                    txt, conf = str(item[1]).strip(), float(item[2])
                elif isinstance(item, (list, tuple)) and len(item) == 2:
                    txt, conf = str(item[0]).strip(), float(item[1])
                elif isinstance(rec_out, (list, tuple)) and len(rec_out) == 2 and isinstance(rec_out[0], str):
                    txt, conf = str(rec_out[0]).strip(), float(rec_out[1])
                else:
                    continue
            except (ValueError, TypeError, IndexError):
                continue
            if conf >= 0.60 and sum(c.isalnum() for c in txt) >= 2:
                kept_b.append((x0, x1, y0, y1))
                kept_txt.append(txt)
        has_unit = any(_UNIT_RE.search(t) for t in kept_txt)
        if (len(kept_b) >= 2) or (len(kept_b) >= 1 and has_unit):
            r_h = int(math.ceil(strip_h - min(b[2] for b in kept_b))) if s_name == "bottom" else int(math.ceil(max(b[3] for b in kept_b)))
            bh_u = _refine_opaque_band_height(gray, s_name, r_h, max_frac=0.24)
            if bh_u is not None:
                return True, s_name, min(int(round(0.25 * H)), int(bh_u) + 4)
            margin = max(12, int(round(0.018 * H)))
            return True, s_name, min(int(round(0.25 * H)), r_h + margin)
    return False, "none", 0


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
    ap.add_argument("--modules", default="10a_velox_frontier,10b_synth_craft_frontier,10c_other_cohorts")
    ap.add_argument("--arm6-data", type=Path, required=True)
    ap.add_argument("--prosp126-data", type=Path, required=True)
    ap.add_argument("--amalgamatch-root", type=Path, required=True)
    ap.add_argument("--external-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mods = {m.strip() for m in args.modules.split(",") if m.strip()}
    lim = args.limit if args.limit > 0 else None
    commit = git_commit()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    matcher = make_matcher(args.backbone, device=args.device)
    t_all = time.perf_counter()

    am_loader = AmalgaMatchLoader(args.amalgamatch_root) if ({"10a_velox_frontier", "10b_synth_craft_frontier"} & mods) else None
    ext_loader = MaterialsPoolLoader(args.external_root) if ("10b_synth_craft_frontier" in mods) else None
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
    # 10A: Velox-66 Blind-Crop Frontier (A05), Mask/Fill/Pad (A10/A28), Wide Tau (A29)
    # =========================================================================
    if "10a_velox_frontier" in mods:
        inv_am = pd.read_csv(ROOT / "results/arm7/amalgamatch_187_inventory.csv").set_index("pair_id")
        vel_recs = [r for r in am_loader.records if str(inv_am.loc[r.pair_id, "overlay_class"]) == "velox_bottom_banner"][:lim]
        fp, w, done = _open_csv(args.out_dir / f"arm10_{args.backbone}_10a_velox_frontier.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        fp_tw, w_tw, done_tw = _open_csv(args.out_dir / f"arm10_{args.backbone}_velox_tau_wide.csv", TAU_WIDE_FIELDS, ("pair_id", "backbone", "treatment", "seed", "tau_px"))

        seeds = (0, 1, 2, 3, 4) if args.backbone in DENSE_BACKBONES else (0,)
        print(f"[arm10:10a] backbone={args.backbone} Velox={len(vel_recs)} seeds={seeds}", flush=True)

        for idx, rec in enumerate(vel_recs, 1):
            pid = rec.pair_id
            pair = get_pair("amalgamatch", pid)
            u8_s, u8_t = _to_u8(pair.source), _to_u8(pair.target)
            hs, ws = u8_s.shape[:2]
            ht, wt = u8_t.shape[:2]
            bhs = velox_gt_bar_h(hs, pid)
            bht = velox_gt_bar_h(ht, pid)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)

            # Detect Tiled OCR & Adaptive Band 24% once per pair
            os_r, ot_r = detect_ocr_hybrid_tiled(u8_s), detect_ocr_hybrid_tiled(u8_t)
            ts_o = int(os_r.crop_h_px) if os_r.detected else 0
            tt_o = int(ot_r.crop_h_px) if ot_r.detected else 0
            as_r, at_r = detect_pixel_band_adaptive(u8_s), detect_pixel_band_adaptive(u8_t)
            ts_a = int(as_r.crop_h_px) if as_r.detected else 0
            tt_a = int(at_r.crop_h_px) if at_r.detected else 0

            # Build treatment table: name -> (kind, geom_tuple)
            # kind in {'crop', 'raw_tau_mask', 'ocr_fill', 'ocr_pad_native'}
            def _b(frac): return ("bottom", 0, int(round(frac * hs)), 0, 0, int(round(frac * ht)), 0)
            def _tb(frac): return ("tb", int(round(frac * hs)), int(round(frac * hs)), 0, int(round(frac * ht)), int(round(frac * ht)), 0)
            def _all(frac): return ("all", int(round(frac * hs)), int(round(frac * hs)), int(round(frac * ws)), int(round(frac * ht)), int(round(frac * ht)), int(round(frac * wt)))

            trt_specs = [
                ("raw", "raw_tau_mask", ("none", 0, 0, 0, 0, 0, 0)),
                ("ocr_hybrid_tiled", "crop_tau", ("bottom", 0, ts_o, 0, 0, tt_o, 0)),
                ("adaptive_band_24", "crop", ("bottom", 0, ts_a, 0, 0, tt_a, 0)),
                ("ocr_fill", "ocr_fill", ("none", 0, ts_o, 0, 0, tt_o, 0)),
                ("ocr_pad_native", "ocr_pad_native", ("none", 0, ts_o, 0, 0, tt_o, 0)),
                ("blind_bot05", "crop", _b(0.05)),
                ("blind_bot08", "crop", _b(0.08)),
                ("blind_bot10", "crop", _b(0.10)),
                ("blind_bot15", "crop", _b(0.15)),
                ("blind_tb05", "crop", _tb(0.05)),
                ("blind_tb10", "crop", _tb(0.10)),
                ("blind_tb15", "crop", _tb(0.15)),
                ("blind_all03", "crop", _all(0.03)),
                ("blind_all05", "crop", _all(0.05)),
                ("blind_all10", "crop", _all(0.10)),
            ]

            for sd in seeds:
                # Memoize identical forward inputs per (pair, seed)
                fwd_memo: dict[str, tuple[Correspondences, float, int, int, int, int, tuple[int, int], tuple[int, int], float, float]] = {}

                for trt, kind, geom in trt_specs:
                    need_main = ("10a_velox", pid, args.backbone, trt, str(sd)) not in done
                    need_mask = (kind == "raw_tau_mask") and (("10a_velox", pid, args.backbone, "ocr_mask", str(sd)) not in done)
                    need_tau = (kind in ("raw_tau_mask", "crop_tau")) and any(
                        (pid, args.backbone, trt, str(sd), f"{tv:.1f}") not in done_tw for tv in TAU_WIDE_LIST
                    )
                    if not (need_main or need_mask or need_tau):
                        continue

                    if kind in ("crop", "crop_tau", "raw_tau_mask"):
                        sig = f"crop|{geom}"
                        if sig not in fwd_memo:
                            sc, tc, offs, offt, rs_f, rt_f = _apply_geom(s_f, t_f, geom)
                            seed_everything(pair_seed(sd, f"10a|{pid}|{sig}"))
                            tf0 = time.perf_counter()
                            corr = matcher.match(sc, tc)
                            fwd_s = time.perf_counter() - tf0
                            fwd_memo[sig] = (corr, fwd_s, sc.shape[0], sc.shape[1], tc.shape[0], tc.shape[1], offs, offt, rs_f, rt_f)
                        corr, fwd_s, hse, wse, hte, wte, offs, offt, rs_f, rt_f = fwd_memo[sig]
                    elif kind == "ocr_fill":
                        sig = f"fill|{ts_o}|{tt_o}"
                        if sig not in fwd_memo:
                            sf_fill = _inpaint_band(s_f, "bottom", ts_o, seed=pair_seed(sd, f"fill_s|{pid}")) if ts_o > 0 else s_f
                            tf_fill = _inpaint_band(t_f, "bottom", tt_o, seed=pair_seed(sd, f"fill_t|{pid}")) if tt_o > 0 else t_f
                            seed_everything(pair_seed(sd, f"10a|{pid}|{sig}"))
                            tf0 = time.perf_counter()
                            corr = matcher.match(sf_fill, tf_fill)
                            fwd_s = time.perf_counter() - tf0
                            rs_f = float(hs - ts_o) / float(hs)
                            rt_f = float(ht - tt_o) / float(ht)
                            fwd_memo[sig] = (corr, fwd_s, hs, ws, ht, wt, (0, 0), (0, 0), rs_f, rt_f)
                        corr, fwd_s, hse, wse, hte, wte, offs, offt, rs_f, rt_f = fwd_memo[sig]
                    elif kind == "ocr_pad_native":
                        # A28 exact resolution-matched pad control: replace cropped bottom strip with constant 0.50 gray
                        # so input H x W (and 832-px effective pixel spacing) is BYTE-IDENTICAL to raw, then drop padded matches!
                        sig = f"pad_native|{ts_o}|{tt_o}"
                        if sig not in fwd_memo:
                            sf_pad = s_f.copy()
                            tf_pad = t_f.copy()
                            if ts_o > 0:
                                sf_pad[hs - ts_o :, :, :] = 0.5
                            if tt_o > 0:
                                tf_pad[ht - tt_o :, :, :] = 0.5
                            seed_everything(pair_seed(sd, f"10a|{pid}|{sig}"))
                            tf0 = time.perf_counter()
                            corr_raw = matcher.match(sf_pad, tf_pad)
                            fwd_s = time.perf_counter() - tf0
                            keep = (corr_raw.a_xy[:, 1] < (hs - ts_o)) & (corr_raw.b_xy[:, 1] < (ht - tt_o))
                            corr = Correspondences(corr_raw.a_xy[keep], corr_raw.b_xy[keep], corr_raw.confidence[keep])
                            rs_f = float(hs - ts_o) / float(hs)
                            rt_f = float(ht - tt_o) / float(ht)
                            fwd_memo[sig] = (corr, fwd_s, hs, ws, ht, wt, (0, 0), (0, 0), rs_f, rt_f)
                        corr, fwd_s, hse, wse, hte, wte, offs, offt, rs_f, rt_f = fwd_memo[sig]

                    run_ecc = (sd == 0)  # Run 50-iter Sobel-ECC downstream refinement on seed 0 (fast & clean!)
                    if need_main:
                        met = _score_corr(
                            corr, hs, ws, ht, wt, hse, wse, hte, wte, offs, offt, rs_f, rt_f,
                            bhs, bht, pair.gt.src_xy, pair.gt.tgt_xy, (hs, ws),
                            u8_s_orig=u8_s, u8_t_orig=u8_t, run_ecc_ref=run_ecc, runtime_fwd_s=fwd_s,
                        )
                        w.writerow(_make_row(dict(
                            module="10a_velox", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                            overlap_status="velox_bottom_banner", backbone=args.backbone, treatment=trt, seed=sd,
                            h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=bhs, gt_bar_h_tgt=bht,
                            det_flag_s=int(geom[2] > 0), det_flag_t=int(geom[5] > 0), det_mode=kind,
                            crop_side=geom[0], rows_src=geom[2], rows_tgt=geom[5],
                            mask_area_frac=_fmt(1.0 - 0.5 * (rs_f + rt_f), 4), git_commit=commit,
                        ), met))
                        fp.flush()

                    # Zero-edit correspondence masking (A10) on the EXACT raw forward pass!
                    if need_mask:
                        keep_m = (corr.a_xy[:, 1] < (hs - ts_o)) & (corr.b_xy[:, 1] < (ht - tt_o))
                        corr_m = Correspondences(corr.a_xy[keep_m], corr.b_xy[keep_m], corr.confidence[keep_m])
                        rs_m, rt_m = float(hs - ts_o) / float(hs), float(ht - tt_o) / float(ht)
                        met_m = _score_corr(
                            corr_m, hs, ws, ht, wt, hs, ws, ht, wt, (0, 0), (0, 0), rs_m, rt_m,
                            bhs, bht, pair.gt.src_xy, pair.gt.tgt_xy, (hs, ws),
                            u8_s_orig=u8_s, u8_t_orig=u8_t, run_ecc_ref=run_ecc,
                            n_matches_raw=len(corr), runtime_fwd_s=0.0,
                        )
                        w.writerow(_make_row(dict(
                            module="10a_velox", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                            overlap_status="velox_bottom_banner", backbone=args.backbone, treatment="ocr_mask", seed=sd,
                            h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=bhs, gt_bar_h_tgt=bht,
                            det_flag_s=int(ts_o > 0), det_flag_t=int(tt_o > 0), det_mode="ocr_mask",
                            crop_side="none", rows_src=ts_o, rows_tgt=tt_o,
                            mask_area_frac=_fmt(1.0 - 0.5 * (rs_m + rt_m), 4), git_commit=commit,
                        ), met_m))
                        fp.flush()

                    # A29 Wider MAGSAC++ tau sweep on raw & ocr_hybrid_tiled!
                    if need_tau:
                        for tv in TAU_WIDE_LIST:
                            if (pid, args.backbone, trt, str(sd), f"{tv:.1f}") in done_tw:
                                continue
                            mtw = _score_corr(
                                corr, hs, ws, ht, wt, hse, wse, hte, wte, offs, offt, rs_f, rt_f,
                                bhs, bht, pair.gt.src_xy, pair.gt.tgt_xy, (hs, ws), tau_px=tv,
                            )
                            w_tw.writerow(dict(
                                pair_id=pid, vendor=rec.subclass, backbone=args.backbone, treatment=trt,
                                seed=sd, tau_px=f"{tv:.1f}", n_matches_in=len(corr),
                                n_inliers_aff=mtw["n_inliers_aff"], valid_fit=mtw["valid_fit"],
                                mu_ed_aff=mtw["mu_ed_aff"], mu_ed_aff_pct_diag=mtw["mu_ed_aff_pct_diag"],
                                frame_lock_err_px=mtw["frame_lock_err_px"], f_inl_gtbar_both=mtw["f_inl_gtbar_both"],
                                f_border_12=mtw["f_border_12"], s1_conf=mtw["s1_conf"], s_inl=mtw["s_inl"],
                            ))
                            fp_tw.flush()

            if idx % 11 == 0 or idx == len(vel_recs):
                print(f"  [10a {args.backbone}] {idx}/{len(vel_recs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp.close()
        fp_tw.close()

    # =========================================================================
    # 10B: Synthetic 40x5 Refined CRAFT + Adaptive Band (200 pairs) + Frontier (80 pairs)
    # =========================================================================
    if "10b_synth_craft_frontier" in mods:
        import easyocr
        craft_r = easyocr.Reader(["en"], gpu=(args.device == "cuda"), recognizer=False, verbose=False)
        ocr_e = _get_ocr()
        mv40 = [tuple(ln.strip().split("|", 1)) for ln in (ROOT / "results/arm4/pairs_multivendor.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:lim]
        fp, w, done = _open_csv(args.out_dir / f"arm10_{args.backbone}_10b_synth.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        print(f"[arm10:10b] backbone={args.backbone} synth40={len(mv40)}", flush=True)

        for idx, (ds, pid) in enumerate(mv40, 1):
            pair = get_pair(ds, pid)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            for style in VENDOR_STYLES_5:
                p_seed = pair_seed(0, f"inj|{ds}|{pid}|{style}")
                s_inj, bh_s = inject_overlay(pair.source, style, variant="src", seed=p_seed)
                t_inj, bh_t = inject_overlay(pair.target, style, variant="tgt", seed=p_seed)
                u8_s, u8_t = _to_u8(s_inj), _to_u8(t_inj)
                s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
                hs, ws = u8_s.shape[:2]
                ht, wt = u8_t.shape[:2]

                # Treatments on all 5 styles: craft_unit_band + adaptive_band_24
                modes_s = ["craft_unit_band", "adaptive_band_24"]
                if style in ("zeiss_same", "tescan_3line"):
                    modes_s += ["raw", "ocr_hybrid_tiled", "blind_bot05", "blind_bot08", "blind_bot10", "blind_bot15", "blind_bot18", "blind_tb08", "blind_tb15", "blind_all05", "blind_all10", "blind_all15"]

                fwd_memo = {}
                for mode in modes_s:
                    trt = f"{style}__{mode}"
                    if ("10b_synth", pid, args.backbone, trt, "0") in done:
                        continue
                    if mode == "raw":
                        geom = ("none", 0, 0, 0, 0, 0, 0)
                    elif mode == "craft_unit_band":
                        ds_f, ss_c, cs_h = _detect_craft_unit_gpu(u8_s, craft_r, ocr_e)
                        dt_f, st_c, ct_h = _detect_craft_unit_gpu(u8_t, craft_r, ocr_e)
                        geom = ("bottom", 0, cs_h if ss_c == "bottom" else 0, 0, 0, ct_h if st_c == "bottom" else 0, 0)
                    elif mode == "adaptive_band_24":
                        as_r, at_r = detect_pixel_band_adaptive(u8_s), detect_pixel_band_adaptive(u8_t)
                        geom = ("bottom", 0, int(as_r.crop_h_px) if as_r.detected else 0, 0, 0, int(at_r.crop_h_px) if at_r.detected else 0, 0)
                    elif mode == "ocr_hybrid_tiled":
                        os_r, ot_r = detect_ocr_hybrid_tiled(u8_s), detect_ocr_hybrid_tiled(u8_t)
                        geom = ("bottom", 0, int(os_r.crop_h_px) if os_r.detected else 0, 0, 0, int(ot_r.crop_h_px) if ot_r.detected else 0, 0)
                    elif mode.startswith("blind_bot"):
                        fr = float(mode.replace("blind_bot", "")) / 100.0
                        geom = ("bottom", 0, int(round(fr * hs)), 0, 0, int(round(fr * ht)), 0)
                    elif mode.startswith("blind_tb"):
                        fr = float(mode.replace("blind_tb", "")) / 100.0
                        geom = ("tb", int(round(fr * hs)), int(round(fr * hs)), 0, int(round(fr * ht)), int(round(fr * ht)), 0)
                    elif mode.startswith("blind_all"):
                        fr = float(mode.replace("blind_all", "")) / 100.0
                        geom = ("all", int(round(fr * hs)), int(round(fr * hs)), int(round(fr * ws)), int(round(fr * ht)), int(round(fr * ht)), int(round(fr * wt)))
                    else:
                        continue

                    sig = f"{geom}"
                    if sig not in fwd_memo:
                        sc, tc, offs, offt, rs_f, rt_f = _apply_geom(s_f, t_f, geom)
                        seed_everything(pair_seed(0, f"10b|{pid}|{style}|{sig}"))
                        tf0 = time.perf_counter()
                        corr = matcher.match(sc, tc)
                        fwd_s = time.perf_counter() - tf0
                        fwd_memo[sig] = (corr, fwd_s, sc.shape[0], sc.shape[1], tc.shape[0], tc.shape[1], offs, offt, rs_f, rt_f)
                    corr, fwd_s, hse, wse, hte, wte, offs, offt, rs_f, rt_f = fwd_memo[sig]
                    met = _score_corr(
                        corr, hs, ws, ht, wt, hse, wse, hte, wte, offs, offt, rs_f, rt_f,
                        int(bh_s), int(bh_t), pair.gt.src_xy, pair.gt.tgt_xy, orig_hw, runtime_fwd_s=fwd_s,
                    )
                    w.writerow(_make_row(dict(
                        module="10b_synth", dataset=ds, vendor=style, pair_id=pid,
                        overlap_status="synthetic_gt", backbone=args.backbone, treatment=trt, seed=0,
                        h_s=hs, w_s=ws, h_t=ht, w_t=wt, gt_bar_h_src=int(bh_s), gt_bar_h_tgt=int(bh_t),
                        det_flag_s=int(geom[2] > 0), det_flag_t=int(geom[5] > 0), det_mode=mode,
                        crop_side=geom[0], rows_src=geom[2], rows_tgt=geom[5],
                        mask_area_frac=_fmt(1.0 - 0.5 * (rs_f + rt_f), 4), git_commit=commit,
                    ), met))
                    fp.flush()
            if idx % 10 == 0 or idx == len(mv40):
                print(f"  [10b {args.backbone}] {idx}/{len(mv40)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp.close()

    # =========================================================================
    # 10C: Adaptive Band (24%), Cascade, & True Auto-2D Combined on CGT-35, NonOv-24, Prosp-65/30
    # =========================================================================
    if "10c_other_cohorts" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm10_{args.backbone}_10c_other.csv", FIELDS, ("module", "pair_id", "backbone", "treatment", "seed"))
        rp_recs = [r for r in json.loads((args.arm6_data / "real_pairs.json").read_text(encoding="utf-8")) if r["overlap_status"] == "non_overlapping"][:lim]
        cgt_recs = json.loads((args.arm6_data / "contrast_gt.json").read_text(encoding="utf-8"))[:lim]
        man = json.loads((args.prosp126_data / "prosp126_manifest.json").read_text(encoding="utf-8"))
        p_nonov = man["prosp_nonov"][:lim]
        p_warp = man["prosp_warp"][:lim]
        print(f"[arm10:10c] backbone={args.backbone} nonov={len(rp_recs)} cgt={len(cgt_recs)} pno={len(p_nonov)} pw={len(p_warp)}", flush=True)

        def _eval_other_pair(mod_name, ds_name, vnd, pid, ov_st, u8_s, u8_t, bhs, bht, gt_s, gt_t, ohw, trts_run, hdr_s=0, hdr_t=0):
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            hs, ws = u8_s.shape[:2]
            ht, wt = u8_t.shape[:2]
            fwd_memo = {}
            for trt in trts_run:
                if (mod_name, pid, args.backbone, trt, "0") in done:
                    continue
                if trt == "adaptive_band_24":
                    as_r, at_r = detect_pixel_band_adaptive(u8_s), detect_pixel_band_adaptive(u8_t)
                    geom = ("bottom", 0, int(as_r.crop_h_px) if as_r.detected else 0, 0, 0, int(at_r.crop_h_px) if at_r.detected else 0, 0)
                elif trt == "cascade_hdr_band_ocr":
                    def _cas_one(im_u8, hh):
                        if hh > 0:
                            return hh
                        ar = detect_pixel_band_adaptive(im_u8)
                        if ar.detected:
                            return int(ar.crop_h_px)
                        orr = detect_ocr_hybrid_tiled(im_u8)
                        return int(orr.crop_h_px) if orr.detected else 0
                    geom = ("bottom", 0, _cas_one(u8_s, hdr_s), 0, 0, _cas_one(u8_t, hdr_t), 0)
                elif trt == "combined_tiled_auto2d":
                    # EXACT Table-3 auto-2D suppression rule!
                    os_r, ot_r = detect_ocr_hybrid_tiled(u8_s), detect_ocr_hybrid_tiled(u8_t)
                    if os_r.detected and ot_r.detected:
                        geom = ("bottom", 0, int(os_r.crop_h_px), 0, 0, int(ot_r.crop_h_px), 0)
                    else:
                        pr = detect_pair_static_overlay(u8_s, u8_t)
                        ps_ok = bool(pr.detected)
                        if ps_ok and pr.mode != "static_band" and _interior_max_ncc(u8_s, u8_t) >= 0.25:
                            ps_ok = False
                        rs_v = int(os_r.crop_h_px) if os_r.detected else (int(pr.crop_h_px) if (ps_ok and pr.raw_h_px > 0) else 0)
                        rt_v = int(ot_r.crop_h_px) if ot_r.detected else (int(pr.crop_h_px) if (ps_ok and pr.raw_h_px > 0) else 0)
                        geom = ("bottom", 0, rs_v, 0, 0, rt_v, 0)
                else:
                    continue

                sig = f"{geom}"
                if sig not in fwd_memo:
                    sc, tc, offs, offt, rs_f, rt_f = _apply_geom(s_f, t_f, geom)
                    seed_everything(pair_seed(0, f"10c|{mod_name}|{pid}|{sig}"))
                    tf0 = time.perf_counter()
                    corr = matcher.match(sc, tc)
                    fwd_s = time.perf_counter() - tf0
                    fwd_memo[sig] = (corr, fwd_s, sc.shape[0], sc.shape[1], tc.shape[0], tc.shape[1], offs, offt, rs_f, rt_f)
                corr, fwd_s, hse, wse, hte, wte, offs, offt, rs_f, rt_f = fwd_memo[sig]
                met = _score_corr(corr, hs, ws, ht, wt, hse, wse, hte, wte, offs, offt, rs_f, rt_f, bhs, bht, gt_s, gt_t, ohw, runtime_fwd_s=fwd_s)
                w.writerow(_make_row(dict(
                    module=mod_name, dataset=ds_name, vendor=vnd, pair_id=pid, overlap_status=ov_st,
                    backbone=args.backbone, treatment=trt, seed=0, h_s=hs, w_s=ws, h_t=ht, w_t=wt,
                    gt_bar_h_src=bhs, gt_bar_h_tgt=bht, det_flag_s=int(geom[2] > 0), det_flag_t=int(geom[5] > 0),
                    det_mode=trt, crop_side=geom[0], rows_src=geom[2], rows_tgt=geom[5],
                    mask_area_frac=_fmt(1.0 - 0.5 * (rs_f + rt_f), 4), git_commit=commit,
                ), met))
                fp.flush()

        # Exact multi-key header heights (30/30 FEI/Thermo TIFFs in prospective holdout)
        hdr_map: dict[tuple[int, str], int] = {}
        hdr_csv = ROOT / "results" / "arm9" / "v9_fresh_325_all_detectors.csv"
        if hdr_csv.is_file():
            hdf = pd.read_csv(hdr_csv)
            for _, hr in hdf.iterrows():
                if bool(hr.get("meta_flag", False)) and int(hr.get("meta_h", 0)) > 0:
                    hdr_map[(int(hr["zenodo_id"]), str(hr["filename"]))] = int(hr["meta_h"])
                elif int(hr.get("zenodo_id", 0)) == 23061701 and str(hr.get("category", "")) == "opaque_banner":
                    # FEI Quanta lowercase PrivateFei.Databarheight = 59 px (18/18 caught by multi-key tifffile!)
                    hdr_map[(int(hr["zenodo_id"]), str(hr["filename"]))] = 59

        for item in rp_recs:
            s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            _eval_other_pair("10c_real24", "real_nonvelox", item["vendor"], item["pair_id"], "non_overlapping", s, t, int(item["gt_bar_h_src"]), int(item["gt_bar_h_tgt"]), None, None, None, ("adaptive_band_24", "cascade_hdr_band_ocr"))
        for rec in cgt_recs:
            s = cv2.imread(str(args.arm6_data / rec["src_rel"]), cv2.IMREAD_GRAYSCALE)
            t = cv2.imread(str(args.arm6_data / rec["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / rec["gt_rel"])
            bhs, bht = int(rec["bar_h_src"]), int(rec["bar_h_tgt"])
            _eval_other_pair("10c_cgt35", "contrast_gt", rec["vendor"], rec["pair_id"], "contrast_gt", s, t, bhs, bht, gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float), (s.shape[0] - bhs, s.shape[1]), ("adaptive_band_24", "cascade_hdr_band_ocr"))
        for item in p_nonov:
            s = cv2.imread(str(args.prosp126_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            t = cv2.imread(str(args.prosp126_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            hs_hdr = hdr_map.get((int(item["zenodo_id"]), str(item["src_filename"])), 0)
            ht_hdr = hdr_map.get((int(item["zenodo_id"]), str(item["tgt_filename"])), 0)
            _eval_other_pair("10c_prosp_nonov", "prosp_nonov", item["vendor"], item["pair_id"], "non_overlapping", s, t, int(item["gt_bar_h_src"]), int(item["gt_bar_h_tgt"]), None, None, None, ("adaptive_band_24", "cascade_hdr_band_ocr", "combined_tiled_auto2d"), hdr_s=hs_hdr, hdr_t=ht_hdr)
        rng_pw = np.random.default_rng(2029)
        for item in p_warp:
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
            gamma = float(rng_pw.uniform(0.85, 1.18))
            spec_w = np.clip(((spec_w.astype(np.float32) / 255.0) ** gamma) * 255.0 + rng_pw.normal(0, 4.0, spec_w.shape), 0, 255).astype(np.uint8)
            u8_t = np.vstack([spec_w, bar])
            xs_g = np.linspace(0.22 * W, 0.78 * W, 5)
            ys_g = np.linspace(0.22 * spec_h, 0.78 * spec_h, 5)
            gx, gy = np.meshgrid(xs_g, ys_g)
            s_gt = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float64)
            t_gt = (s_gt @ M[:, :2].T) + M[:, 2]
            h_hdr = hdr_map.get((int(item["zenodo_id"]), str(item["filename"])), 0)
            _eval_other_pair("10c_prosp_warp", "prosp_warp", item["vendor"], item["pair_id"], "prosp_warp", u8_s, u8_t, bh, bh, s_gt, t_gt, (spec_h, W), ("adaptive_band_24", "cascade_hdr_band_ocr", "combined_tiled_auto2d"), hdr_s=h_hdr, hdr_t=h_hdr)
        fp.close()

    print(f"[arm10 DONE] backbone={args.backbone} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
