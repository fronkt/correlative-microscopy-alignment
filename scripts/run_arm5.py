"""Study 5 (Arm 5) GPU runner: Real non-Velox multi-vendor holdout, realistic asymmetric controls,
NIST optical-to-BSE expansion, and end-to-end threshold-scaling QC audit.

All pipeline code in `src/cma/` is strictly frozen at pre-inspection commit ef69de6.
Modules (`--modules`, default `5b_real,5b_gt,5c,5d,5e`):
  5b_real : 29 genuine unmodified real non-Velox microscope pairs (Zeiss, TESCAN, Hitachi, JEOL)
  5b_gt   : 32 exact-GT pairs carrying verbatim real non-Velox vendor banners (4 vendors)
  5c      : 40-pair suite under realistic fixed-pixel-height, single-sided, and mismatched-vendor bars
  5d      : 40 NIST optical-to-BSE pairs (20 BSE1-vs-OM + 20 BSE2-vs-OM) + manual landmark scoring
  5e      : 245 pairs (187 exact-cropped AM + 58 Ext) full QC scoring across tau in {5.5, 10.0, 2mpx, 0.3% diag}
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines_A import RANSAC_PX, make_matcher  # noqa: E402

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.detectors import (  # noqa: E402
    extract_single_pass_detectors,
    frame_lock_diagnostics,
    mask_border_correspondences,
    spatial_inlier_metrics_extended,
)
from cma.estimators.consensus import fit_all_models  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import (  # noqa: E402
    V2_EXACT_MARGIN_PX,
    analyze_v2,
    crop_overlay,
    exact_crop_rule,
    inpaint_overlay,
    read_gray_u8,
    uncrop_homography,
)
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

FIELDS_MAIN = [
    "module", "dataset", "vendor", "pair_id", "pair_kind", "backbone", "treatment", "seed",
    "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    "bar_h_src", "bar_h_tgt", "v2_paired_det", "v2_single_det", "crop_side", "rows_src", "rows_tgt",
    "n_matches", "n_inliers", "valid_fit", "family", "mu_ed", "med_ed", "mu_ed_pct_diag", "mu_ed_manual",
    "s1", "mean_conf_inliers", "mean_inlier_residual",
    "hull_area_tgt_frac", "grid8_src", "grid8_tgt", "grid8_max",
    "f_border_12", "s_g_p050", "n_inl_g",
    "frame_lock_err_px", "frame_lock_err_diag", "identity_lock_err_px",
    "mask_applied", "mask_n_inliers", "mask_mu_ed", "mask_frame_lock_px", "mask_f_border_12", "mask_s_g", "mask_n_inl_g",
    "runtime_fwd_s", "status", "error", "error_kind", "git_commit",
]

FIELDS_5E = [
    "dataset", "pair_id", "scene", "group", "cluster", "backbone", "tau_name", "tau_px",
    "h_s", "w_s", "h_t", "w_t", "valid_fit", "family",
    "n_matches", "n_inliers", "mu_ed", "mu_ed_pct_diag",
    "s1", "mean_conf_inliers", "hull_area_tgt_frac", "grid8_max", "f_border_12", "s_g_p050", "n_inl_g",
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


def _append_fixed_banner(img: np.ndarray, banner_u8: np.ndarray) -> tuple[np.ndarray, int]:
    """Append real vendor banner at its FIXED native pixel height (resized horizontally only)."""
    arr = np.asarray(img)
    is_u8 = arr.dtype == np.uint8
    h, w = arr.shape[:2]
    bh = int(banner_u8.shape[0])
    if banner_u8.shape[1] == w:
        b = banner_u8.copy()
    else:
        b = cv2.resize(banner_u8, (w, bh), interpolation=cv2.INTER_AREA if w < banner_u8.shape[1] else cv2.INTER_LINEAR)
    b_typed = b if is_u8 else (b.astype(np.float32) / 255.0).astype(arr.dtype)
    if arr.ndim == 3:
        b_typed = np.repeat(b_typed[..., None], arr.shape[2], axis=2)
    return np.concatenate([arr, b_typed], axis=0), bh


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


def _eval_fit(corr, est, h_se: int, w_se: int, h_te: int, w_te: int, src_gt=None, tgt_gt=None, uncrop_rule=None, orig_hw=None):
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
        hs0, ws0 = orig_hw if orig_hw is not None else (h_se, w_se)
        pct_diag = 100.0 * mu_ed / math.hypot(hs0, ws0)
    return base, ext, H_eff, mu_ed, med_ed, pct_diag


def _run_one_main(
    matcher,
    src_eff: np.ndarray,
    tgt_eff: np.ndarray,
    seed_int: int,
    src_gt=None,
    tgt_gt=None,
    uncrop_rule=None,
    orig_hw=None,
    mask_rule=None,
) -> dict:
    h_se, w_se = src_eff.shape[:2]
    h_te, w_te = tgt_eff.shape[:2]
    seed_everything(seed_int)
    t0 = time.perf_counter()
    corr = matcher.match(src_eff, tgt_eff)
    dt = time.perf_counter() - t0
    if len(corr) < 4:
        raise ValueError(f"only {len(corr)} correspondences")
    fits = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=10_000, confidence=0.999)
    est = fits["gric"]
    base, ext, H_eff, mu_ed, med_ed, pct_diag = _eval_fit(
        corr, est, h_se, w_se, h_te, w_te, src_gt=src_gt, tgt_gt=tgt_gt, uncrop_rule=uncrop_rule, orig_hw=orig_hw
    )
    row = dict(
        n_matches=int(len(corr)),
        n_inliers=int(est.n_inliers),
        valid_fit=1,
        family=est.family,
        mu_ed=_fmt(mu_ed, 4),
        med_ed=_fmt(med_ed, 4),
        mu_ed_pct_diag=_fmt(pct_diag, 4),
        s1=_fmt(base["s1"]),
        mean_conf_inliers=_fmt(base["mean_conf_inliers"]),
        mean_inlier_residual=_fmt(base["mean_inlier_residual"]),
        hull_area_tgt_frac=_fmt(base["hull_area_tgt_frac"]),
        grid8_src=_fmt(ext["grid8_src"]),
        grid8_tgt=_fmt(ext["grid8_tgt"]),
        grid8_max=_fmt(ext["grid8_max"]),
        f_border_12=_fmt(ext["f_border_12"]),
        s_g_p050=_fmt(ext["s_g_p050"]),
        n_inl_g=_fmt(ext["n_inl_g"], 4),
        frame_lock_err_px=_fmt(base["frame_lock_err_px"], 4),
        frame_lock_err_diag=_fmt(base["frame_lock_err_diag"]),
        identity_lock_err_px=_fmt(base["identity_lock_err_px"], 4),
        runtime_fwd_s=_fmt(dt, 4),
        status="ok",
        error="",
        error_kind="",
    )
    if mask_rule is not None:
        row["mask_applied"] = 1
        try:
            cm = mask_border_correspondences(corr, mask_rule.side, mask_rule.rows_src, mask_rule.side, mask_rule.rows_tgt, h_se, h_te)
            if len(cm) >= 4:
                fm = fit_all_models(cm.b_xy, cm.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=10_000, confidence=0.999)
                em = fm["gric"]
                bm, exm, _, mu_m, _, _ = _eval_fit(cm, em, h_se, w_se, h_te, w_te, src_gt=src_gt, tgt_gt=tgt_gt, uncrop_rule=None, orig_hw=orig_hw)
                row.update(
                    mask_n_inliers=int(em.n_inliers),
                    mask_mu_ed=_fmt(mu_m, 4),
                    mask_frame_lock_px=_fmt(bm["frame_lock_err_px"], 4),
                    mask_f_border_12=_fmt(exm["f_border_12"]),
                    mask_s_g=_fmt(exm["s_g_p050"]),
                    mask_n_inl_g=_fmt(exm["n_inl_g"], 4),
                )
            else:
                row.update(mask_n_inliers=0, mask_mu_ed="inf", mask_frame_lock_px="inf", mask_f_border_12="1.0", mask_s_g="0.0", mask_n_inl_g="0.0")
        except Exception:
            row.update(mask_n_inliers=0, mask_mu_ed="inf", mask_frame_lock_px="inf", mask_f_border_12="1.0", mask_s_g="0.0", mask_n_inl_g="0.0")
    else:
        row["mask_applied"] = 0
    return row, H_eff


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--modules", default="5b_real,5b_gt,5c,5d,5e")
    ap.add_argument("--arm5-data", type=Path, required=True)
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

    # Load real vendor banners for 5C
    bdir = args.arm5_data / "real_banners"
    b_zeiss_src = cv2.imread(str(bdir / "zeiss_supra_src.png"), cv2.IMREAD_GRAYSCALE)
    b_zeiss_tgt = cv2.imread(str(bdir / "zeiss_supra_tgt.png"), cv2.IMREAD_GRAYSCALE)
    b_tesc_src = cv2.imread(str(bdir / "tescan_lyra3_src.png"), cv2.IMREAD_GRAYSCALE)
    b_tesc_tgt = cv2.imread(str(bdir / "tescan_lyra3_tgt.png"), cv2.IMREAD_GRAYSCALE)

    # =========================================================================
    # 5B_REAL: 29 genuine unmodified real non-Velox microscope pairs
    # =========================================================================
    if "5b_real" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm5_{args.backbone}_5b_real.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        rp_list = json.loads((args.arm5_data / "real_pairs.json").read_text(encoding="utf-8"))[:lim]
        print(f"[arm5:5b_real] backbone={args.backbone} pairs={len(rp_list)}", flush=True)
        for item in rp_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm5_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm5_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            a2s, a2t = analyze_v2(u8_s), analyze_v2(u8_t)
            r_pair = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX, require_shared=True)
            r_sng = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX, require_shared=False)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)

            for trt in ("raw", "v2_exact_crop", "v2_matched_noise"):
                key = ("5b_real", pid, args.backbone, trt)
                if key in done:
                    continue
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="5b_real", dataset="vendor_holdout", vendor=item["vendor"], pair_id=pid,
                    pair_kind=item["pair_kind"], backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    v2_paired_det=int(r_pair is not None), v2_single_det=int(r_sng is not None), git_commit=commit,
                )
                try:
                    mask_r = None
                    if trt == "raw":
                        se, te = s_f, t_f
                        mask_r = r_pair
                    elif trt == "v2_exact_crop":
                        if r_pair is None:
                            se, te = s_f, t_f
                        else:
                            se, te = crop_overlay(s_f, t_f, r_pair)
                            row.update(crop_side=r_pair.side, rows_src=r_pair.rows_src, rows_tgt=r_pair.rows_tgt)
                    else:
                        if r_pair is None:
                            se, te = s_f, t_f
                        else:
                            se, te = inpaint_overlay(s_f, t_f, r_pair, seed=pair_seed(0, pid))
                            row.update(crop_side=r_pair.side, rows_src=r_pair.rows_src, rows_tgt=r_pair.rows_tgt)
                    row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                    met, _ = _run_one_main(matcher, se, te, pair_seed(0, f"5br|{pid}|{trt}"), mask_rule=mask_r)
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()
        fp.close()

    # =========================================================================
    # 5B_GT: 32 exact-GT pairs with verbatim real vendor banners
    # =========================================================================
    if "5b_gt" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm5_{args.backbone}_5b_gt.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        gt_list = json.loads((args.arm5_data / "real_bar_gt.json").read_text(encoding="utf-8"))[:lim]
        print(f"[arm5:5b_gt] backbone={args.backbone} pairs={len(gt_list)}", flush=True)
        for item in gt_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm5_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm5_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm5_data / item["gt_rel"])
            s_gt = gdf[["src_x", "src_y"]].to_numpy(float)
            t_gt = gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            a2s, a2t = analyze_v2(u8_s), analyze_v2(u8_t)
            r_pair = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX, require_shared=True)
            r_sng = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX, require_shared=False)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            orig_hw = (u8_s.shape[0], u8_s.shape[1])

            for trt in ("raw", "v2_exact_crop", "v2_matched_noise"):
                key = ("5b_gt", pid, args.backbone, trt)
                if key in done:
                    continue
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="5b_gt", dataset="real_bar_gt", vendor=item["vendor"], pair_id=pid,
                    pair_kind="exact_gt_real_banner", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    bar_h_src=item["bar_h_src"], bar_h_tgt=item["bar_h_tgt"],
                    v2_paired_det=int(r_pair is not None), v2_single_det=int(r_sng is not None), git_commit=commit,
                )
                try:
                    uncrop_r = mask_r = None
                    if trt == "raw":
                        se, te = s_f, t_f
                        mask_r = r_pair
                    elif trt == "v2_exact_crop":
                        if r_pair is None:
                            se, te = s_f, t_f
                        else:
                            se, te = crop_overlay(s_f, t_f, r_pair)
                            uncrop_r = r_pair
                            row.update(crop_side=r_pair.side, rows_src=r_pair.rows_src, rows_tgt=r_pair.rows_tgt)
                    else:
                        if r_pair is None:
                            se, te = s_f, t_f
                        else:
                            se, te = inpaint_overlay(s_f, t_f, r_pair, seed=pair_seed(0, pid))
                            row.update(crop_side=r_pair.side, rows_src=r_pair.rows_src, rows_tgt=r_pair.rows_tgt)
                    row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                    met, _ = _run_one_main(
                        matcher, se, te, pair_seed(0, f"5bgt|{pid}|{trt}"),
                        src_gt=s_gt, tgt_gt=t_gt, uncrop_rule=uncrop_r, orig_hw=orig_hw, mask_rule=mask_r,
                    )
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()
        fp.close()

    # Load AmalgaMatch & External only if needed by 5c or 5e
    am_loader = ext_loader = None
    if "5c" in mods or "5e" in mods:
        am_loader = AmalgaMatchLoader(args.amalgamatch_root)
        ext_loader = MaterialsPoolLoader(args.external_root / "manifest.csv")
        am_by_id = {r.pair_id: r for r in am_loader.records}
        ext_by_id = {r.pair_id: r for r in ext_loader.records}

    # =========================================================================
    # 5C: Realistic fixed-px, single-sided, and mismatched-vendor controls (40 pairs)
    # =========================================================================
    if "5c" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm5_{args.backbone}_5c.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        mv40 = [ln.strip().split("|", 1) for ln in (ROOT / "results" / "arm4" / "pairs_multivendor.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:lim]
        trts_5c = ("fixed_px_zeiss", "fixed_px_tescan", "single_sided_zeiss", "single_sided_zeiss__single_crop", "mismatched_zeiss_tescan")
        print(f"[arm5:5c] backbone={args.backbone} pairs={len(mv40)} x {len(trts_5c)}", flush=True)
        for i_p, (ds, pid) in enumerate(mv40, 1):
            rec = am_by_id[pid] if ds == "amalgamatch" else ext_by_id[pid]
            pair = am_loader.load_pair(rec) if ds == "amalgamatch" else ext_loader.load_pair(rec)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            for trt in trts_5c:
                key = ("5c", pid, args.backbone, trt)
                if key in done:
                    continue
                row = {k: "" for k in FIELDS_MAIN}
                row.update(
                    module="5c", dataset=ds, vendor=trt, pair_id=pid, pair_kind="realistic_mv40",
                    backbone=args.backbone, treatment=trt, seed=0,
                    h_s=pair.source.shape[0], w_s=pair.source.shape[1], h_t=pair.target.shape[0], w_t=pair.target.shape[1],
                    git_commit=commit,
                )
                try:
                    bh_s = bh_t = 0
                    if trt == "fixed_px_zeiss":
                        s_in, bh_s = _append_fixed_banner(pair.source, b_zeiss_src)
                        t_in, bh_t = _append_fixed_banner(pair.target, b_zeiss_tgt)
                    elif trt == "fixed_px_tescan":
                        s_in, bh_s = _append_fixed_banner(pair.source, b_tesc_src)
                        t_in, bh_t = _append_fixed_banner(pair.target, b_tesc_tgt)
                    elif trt in ("single_sided_zeiss", "single_sided_zeiss__single_crop"):
                        s_in, bh_s = _append_fixed_banner(pair.source, b_zeiss_src)
                        t_in, bh_t = pair.target, 0
                    elif trt == "mismatched_zeiss_tescan":
                        s_in, bh_s = _append_fixed_banner(pair.source, b_zeiss_src)
                        t_in, bh_t = _append_fixed_banner(pair.target, b_tesc_tgt)
                    else:
                        raise ValueError(trt)

                    a2s, a2t = analyze_v2(_to_u8(s_in)), analyze_v2(_to_u8(t_in))
                    r_pair = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX, require_shared=True)
                    r_sng = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX, require_shared=False)
                    row.update(bar_h_src=bh_s, bar_h_tgt=bh_t, v2_paired_det=int(r_pair is not None), v2_single_det=int(r_sng is not None))

                    uncrop_r = None
                    mask_r = r_pair if trt != "single_sided_zeiss" else r_sng
                    if trt == "single_sided_zeiss__single_crop":
                        mask_r = None
                        if r_sng is not None:
                            se, te = crop_overlay(s_in, t_in, r_sng)
                            uncrop_r = r_sng
                            row.update(crop_side=r_sng.side, rows_src=r_sng.rows_src, rows_tgt=r_sng.rows_tgt)
                        else:
                            se, te = s_in, t_in
                    else:
                        se, te = s_in, t_in
                    row.update(h_s_eff=se.shape[0], w_s_eff=se.shape[1], h_t_eff=te.shape[0], w_t_eff=te.shape[1])
                    met, _ = _run_one_main(
                        matcher, se, te, pair_seed(0, f"5c|{pid}|{trt}"),
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, uncrop_rule=uncrop_r, orig_hw=orig_hw, mask_rule=mask_r,
                    )
                    row.update(met)
                except Exception as e:
                    row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
                writer.writerow(row)
                fp.flush()
            if i_p % 10 == 0 or i_p == len(mv40):
                print(f"  [5c|{i_p}/{len(mv40)}|{time.perf_counter()-t_all:6.1f}s] {args.backbone}", flush=True)
        fp.close()

    # =========================================================================
    # 5D: 40 NIST optical-to-BSE pairs + independent manual-landmark evaluation
    # =========================================================================
    if "5d" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm5_{args.backbone}_5d.csv", FIELDS_MAIN, ("module", "pair_id", "backbone", "treatment"))
        om_man = pd.read_csv(args.arm5_data / "nist_om" / "manifest_nist_om.csv")
        hc = pd.read_csv(args.arm5_data / "nist_om" / "handcheck_clicks.csv")
        hc_map = {}
        for h_pid, hg in hc.groupby("pair_id"):
            # Per arm2_report.md: left = target, right = source (pool PNG pixels)
            hc_map[f"{h_pid}#0"] = (
                hg[["x_right", "y_right"]].to_numpy(float),
                hg[["x_left", "y_left"]].to_numpy(float),
            )
        rows_om = list(om_man.itertuples(index=False))[:lim]
        print(f"[arm5:5d] backbone={args.backbone} nist_om={len(rows_om)}", flush=True)
        for mr in rows_om:
            pid = mr.pair_id
            key = ("5d", pid, args.backbone, "raw")
            if key in done:
                continue
            row = {k: "" for k in FIELDS_MAIN}
            row.update(
                module="5d", dataset="nist_om", vendor=mr.subclass, pair_id=pid, pair_kind=mr.cluster,
                backbone=args.backbone, treatment="raw", seed=0,
                h_s=int(mr.h_s), w_s=int(mr.w_s), h_t=int(mr.h_t), w_t=int(mr.w_t),
                h_s_eff=int(mr.h_s), w_s_eff=int(mr.w_s), h_t_eff=int(mr.h_t), w_t_eff=int(mr.w_t),
                v2_paired_det=0, v2_single_det=0, git_commit=commit,
            )
            try:
                s_u8 = read_gray_u8(args.arm5_data / mr.source_path)
                t_u8 = read_gray_u8(args.arm5_data / mr.target_path)
                gdf = pd.read_csv(args.arm5_data / mr.gt_path)
                s_gt = gdf[["src_x", "src_y"]].to_numpy(float)
                t_gt = gdf[["tgt_x", "tgt_y"]].to_numpy(float)
                met, H_eff = _run_one_main(
                    matcher, _to_f32_rgb(s_u8), _to_f32_rgb(t_u8), pair_seed(0, f"5d|{pid}"),
                    src_gt=s_gt, tgt_gt=t_gt, orig_hw=(s_u8.shape[0], s_u8.shape[1]),
                )
                if pid in hc_map and H_eff is not None:
                    s_man, t_man = hc_map[pid]
                    m_man = registration_metrics(project(H_eff, t_man), s_man)
                    met["mu_ed_manual"] = _fmt(float(m_man.mu_err), 4)
                row.update(met)
            except Exception as e:
                row.update(status="failed", error=str(e)[:220], error_kind=_classify_err(e), valid_fit=0)
            writer.writerow(row)
            fp.flush()
        fp.close()

    # =========================================================================
    # 5E: End-to-end tau sweep (5.5, 10.0, 2mpx, 0.3% diag) full QC metrics on AM-crop + Ext-58
    # =========================================================================
    if "5e" in mods:
        fp, writer, done = _open_csv(args.out_dir / f"arm5_{args.backbone}_5e.csv", FIELDS_5E, ("dataset", "pair_id", "backbone", "tau_name"))
        ov_pids = set((ROOT / "results" / "arm1" / "pairs_overlay.txt").read_text(encoding="utf-8").split())
        q_5e = [("amalgamatch", r.pair_id) for r in am_loader.records[:lim]] + [("external", r.pair_id) for r in ext_loader.records[:lim]]
        print(f"[arm5:5e] backbone={args.backbone} pairs={len(q_5e)} x 4 taus", flush=True)
        for i_q, (ds, pid) in enumerate(q_5e, 1):
            if all((ds, pid, args.backbone, tn) in done for tn in ("t5p5", "t10p0", "t2mpx", "t03pct")):
                continue
            rec = am_by_id[pid] if ds == "amalgamatch" else ext_by_id[pid]
            pair = am_loader.load_pair(rec) if ds == "amalgamatch" else ext_loader.load_pair(rec)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            uncrop_r = None
            se, te = pair.source, pair.target
            if ds == "amalgamatch" and pid in ov_pids:
                r_v2 = exact_crop_rule(analyze_v2(read_gray_u8(rec.source_path)), analyze_v2(read_gray_u8(rec.target_path)), margin_px=V2_EXACT_MARGIN_PX)
                if r_v2 is not None:
                    se, te = crop_overlay(pair.source, pair.target, r_v2)
                    uncrop_r = r_v2
            h_se, w_se = se.shape[:2]
            h_te, w_te = te.shape[:2]
            diag_s = math.hypot(orig_hw[0], orig_hw[1])
            tau_specs = [
                ("t5p5", 5.5),
                ("t10p0", 10.0),
                ("t2mpx", 2.0 * max(1.0, max(h_se, w_se) / 832.0)),
                ("t03pct", max(2.0, 0.003 * diag_s)),
            ]
            seed_everything(pair_seed(0, f"5e|{ds}|{pid}"))
            try:
                corr = matcher.match(se, te)
                n_m = int(len(corr))
            except Exception:
                corr = None
                n_m = 0
            for tn, tpx in tau_specs:
                if (ds, pid, args.backbone, tn) in done:
                    continue
                row = {k: "" for k in FIELDS_5E}
                row.update(
                    dataset=ds, pair_id=pid, scene=getattr(rec, "scene", pid.split("#")[0]),
                    group=getattr(rec, "group", ""), cluster=getattr(rec, "cluster", getattr(rec, "scene", pid.split("#")[0])),
                    backbone=args.backbone, tau_name=tn, tau_px=_fmt(tpx, 3),
                    h_s=orig_hw[0], w_s=orig_hw[1], h_t=pair.target.shape[0], w_t=pair.target.shape[1],
                    n_matches=n_m, git_commit=commit,
                )
                try:
                    if corr is None or len(corr) < 4:
                        raise ValueError("insufficient correspondences")
                    fits = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=tpx, max_iters=10_000, confidence=0.999)
                    est = fits["gric"]
                    base, ext, _, mu_ed, _, pct_diag = _eval_fit(
                        corr, est, h_se, w_se, h_te, w_te,
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, uncrop_rule=uncrop_r, orig_hw=orig_hw,
                    )
                    row.update(
                        valid_fit=1, family=est.family, n_inliers=int(est.n_inliers),
                        mu_ed=_fmt(mu_ed, 4), mu_ed_pct_diag=_fmt(pct_diag, 4),
                        s1=_fmt(base["s1"]), mean_conf_inliers=_fmt(base["mean_conf_inliers"]),
                        hull_area_tgt_frac=_fmt(base["hull_area_tgt_frac"]),
                        grid8_max=_fmt(ext["grid8_max"]), f_border_12=_fmt(ext["f_border_12"]),
                        s_g_p050=_fmt(ext["s_g_p050"]), n_inl_g=_fmt(ext["n_inl_g"], 4),
                        frame_lock_err_px=_fmt(base["frame_lock_err_px"], 4), status="ok",
                    )
                except Exception:
                    row.update(valid_fit=0, status="failed", mu_ed="inf", mu_ed_pct_diag="inf")
                writer.writerow(row)
                fp.flush()
            if i_q % 40 == 0 or i_q == len(q_5e):
                print(f"  [5e|{i_q}/{len(q_5e)}|{time.perf_counter()-t_all:6.1f}s] {args.backbone}", flush=True)
        fp.close()

    print(f"[arm5] DONE backbone={args.backbone} in {time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
