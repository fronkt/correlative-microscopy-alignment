"""Study 7 (Arm 7) GPU runner: Round-5 Tribunal v6 baselines, tiled OCR-hybrid, and exact synthetic BML.

Addresses Round-5 Chair actions A2, A6, A9, and A31 while keeping `src/cma/` strictly frozen at `ef69de6`.
Modules (`--modules`, default `7a_baselines_real_cgt,7b_baselines_am187,7c_synth40x5_v6`):
  7a_baselines_real_cgt : Real 24 non-overlapping + Contrast-GT 35 under `ocr_hybrid_tiled`,
                          `ocr_standalone`, `pixel_band_adaptive`, `blind_bot18`, `blind_bot20`.
  7b_baselines_am187    : Blind-routed AmalgaMatch-187 under `ocr_hybrid_tiled`, `ocr_standalone`,
                          `pixel_band_adaptive`, `blind_bot18`, `blind_bot20` (plus seeds 1..4 on
                          `blind_bot18` for dense matchers to propagate 5-seed variance, A31).
  7c_synth40x5_v6       : 40-pair x 5-vendor synthetic suite under:
                          - `raw` with EXACT ground-truth banner masks `f_inl_gtbar_both` (A9),
                          - `ocr_hybrid_tiled` (native-resolution edge tiling on >2,400 px frames, A6),
                          - `ocr_standalone`, `pixel_band_adaptive`, `blind_bot18`, `blind_bot20` (A2).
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
from v5_ocr_detector import detect_ocr_standalone  # noqa: E402
from v6_detectors import detect_ocr_hybrid_tiled, detect_pixel_band_adaptive  # noqa: E402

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
    "det_flag_s", "det_flag_t", "det_mode", "crop_side", "rows_src", "rows_tgt", "det_ms_total",
    "n_matches", "n_inliers", "valid_fit", "family", "mu_ed", "med_ed", "mu_ed_pct_diag",
    "s1", "mean_conf_inliers", "mean_inlier_residual", "hull_area_tgt_frac", "grid8_max",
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


def _open_csv(path: Path, key_cols: tuple[str, ...]):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                done.add(tuple(r.get(c, "") for c in key_cols))
    need_hdr = not path.exists() or path.stat().st_size == 0
    fp = path.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(fp, fieldnames=FIELDS)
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


def _detect_pair_rule(u8_s: np.ndarray, u8_t: np.ndarray, trt: str, det_cache: dict, ckey: str):
    """Return (CropRule | None, det_s, det_t, mode_str, det_ms_total)."""
    if trt == "raw":
        return None, 0, 0, "raw", 0.0
    if trt == "blind_bot18":
        rs, rt = int(round(0.18 * u8_s.shape[0])), int(round(0.18 * u8_t.shape[0]))
        return CropRule("blind_bot18", "bottom", rs, rt), 1, 1, "blind_bot18", 0.0
    if trt == "blind_bot20":
        rs, rt = int(round(0.20 * u8_s.shape[0])), int(round(0.20 * u8_t.shape[0]))
        return CropRule("blind_bot20", "bottom", rs, rt), 1, 1, "blind_bot20", 0.0

    full_k = f"{ckey}|{trt}"
    if full_k in det_cache:
        c = det_cache[full_k]
        rule = CropRule(trt, c["side"], int(c["rs"]), int(c["rt"])) if c["side"] else None
        return rule, int(c["ds"]), int(c["dt"]), str(c["m"]), float(c["ms"])

    if trt == "ocr_hybrid_tiled":
        rs_r, rt_r = detect_ocr_hybrid_tiled(u8_s), detect_ocr_hybrid_tiled(u8_t)
        m_str = f"{rs_r.mode}|{rt_r.mode}"
    elif trt == "ocr_standalone":
        rs_r, rt_r = detect_ocr_standalone(u8_s), detect_ocr_standalone(u8_t)
        m_str = f"{rs_r.mode}|{rt_r.mode}"
    elif trt == "pixel_band_adaptive":
        rs_r, rt_r = detect_pixel_band_adaptive(u8_s), detect_pixel_band_adaptive(u8_t)
        m_str = f"adap_{int(rs_r.detected)}|adap_{int(rt_r.detected)}"
    else:
        raise ValueError(f"Unknown treatment {trt}")

    det_s, det_t = int(rs_r.detected), int(rt_r.detected)
    ms_tot = round(float(rs_r.runtime_ms + rt_r.runtime_ms), 2)
    rule = None
    if rs_r.detected and rt_r.detected and rs_r.side == rt_r.side:
        rule = CropRule(trt, rs_r.side, int(rs_r.crop_h_px), int(rt_r.crop_h_px))
    elif rs_r.detected and not rt_r.detected:
        rule = CropRule(trt, rs_r.side, int(rs_r.crop_h_px), 0)
    elif rt_r.detected and not rs_r.detected:
        rule = CropRule(trt, rt_r.side, 0, int(rt_r.crop_h_px))
    det_cache[full_k] = dict(
        side=rule.side if rule else "", rs=int(rule.rows_src) if rule else 0,
        rt=int(rule.rows_tgt) if rule else 0, ds=det_s, dt=det_t, m=m_str, ms=ms_tot,
    )
    return rule, det_s, det_t, m_str, ms_tot


def _run_fit(
    matcher, s_in: np.ndarray, t_in: np.ndarray, rule: CropRule | None, seed_int: int,
    hs_orig: int, ht_orig: int, bar_h_src: int, bar_h_tgt: int,
    src_gt=None, tgt_gt=None, orig_hw=None, max_iters: int = 10_000,
    memo: dict | None = None,
) -> dict:
    crop_sig = (rule.side, int(rule.rows_src), int(rule.rows_tgt)) if rule is not None else ("none", 0, 0)
    memo_k = (crop_sig, seed_int, max_iters)
    if memo is not None and memo_k in memo:
        return dict(memo[memo_k])

    se, te = crop_overlay(s_in, t_in, rule) if rule is not None else (s_in, t_in)
    h_se, w_se = se.shape[:2]
    h_te, w_te = te.shape[:2]
    out = dict(
        h_s_eff=h_se, w_s_eff=w_se, h_t_eff=h_te, w_t_eff=w_te,
        ret_area_s=_fmt((h_se * w_se) / max(hs_orig * s_in.shape[1], 1), 4),
        ret_area_t=_fmt((h_te * w_te) / max(ht_orig * t_in.shape[1], 1), 4),
    )
    try:
        seed_everything(seed_int)
        t0 = time.perf_counter()
        corr = matcher.match(se, te)
        dt = time.perf_counter() - t0
        if len(corr) < 4:
            raise ValueError(f"only {len(corr)} correspondences")
        est = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=RANSAC_PX, max_iters=max_iters, confidence=0.999)["gric"]
        base = extract_single_pass_detectors(corr, est, h_se, w_se, h_te, w_te)
        in_mask = np.asarray(est.inliers, dtype=bool)
        inl_src = corr.a_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
        inl_tgt = corr.b_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
        ext = spatial_inlier_metrics_extended(inl_src, inl_tgt, h_se, w_se, h_te, w_te, s1=base["s1"], n_inliers=int(est.n_inliers))
        mu_ed = med_ed = pct_diag = None
        if src_gt is not None and tgt_gt is not None:
            H_orig = uncrop_homography(est.as_3x3(), rule)
            m = registration_metrics(project(H_orig, tgt_gt), src_gt)
            mu_ed, med_ed = float(m.mu_err), float(m.med_err)
            hs0, ws0 = orig_hw if orig_hw is not None else (hs_orig, w_se)
            pct_diag = 100.0 * mu_ed / math.hypot(hs0, ws0)
        gb_any, gb_both = _gt_banner_inlier_fracs(inl_src, inl_tgt, hs_orig, ht_orig, bar_h_src, bar_h_tgt, rule)
        out.update(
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
            runtime_fwd_s=_fmt(dt, 4), status="ok", error="", error_kind="",
        )
    except Exception as e:
        out.update(valid_fit=0, status="failed", error=str(e)[:220], error_kind=_classify_err(e))

    if memo is not None:
        memo[memo_k] = dict(out)
    return out


def _load_cache(p: Path) -> dict:
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _save_cache(p: Path, d: dict) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    tmp.replace(p)


def main() -> None:
    cv2.setNumThreads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--modules", default="7a_baselines_real_cgt,7b_baselines_am187,7c_synth40x5_v6")
    ap.add_argument("--arm6-data", type=Path, required=True)
    ap.add_argument("--amalgamatch-root", type=Path, required=True)
    ap.add_argument("--external-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--det-cache", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    mods = {m.strip() for m in args.modules.split(",") if m.strip()}
    lim = args.limit if args.limit > 0 else None
    commit = git_commit()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_p = args.det_cache or (args.out_dir / "arm7_det_cache.json")
    det_cache = _load_cache(cache_p)
    matcher = make_matcher(args.backbone, device=args.device)
    t_all = time.perf_counter()

    # =========================================================================
    # 7A: Real 24 non-overlapping + Contrast-GT 35 across all baseline remedies
    # =========================================================================
    if "7a_baselines_real_cgt" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm7_{args.backbone}_7a_real_cgt.csv", ("module", "pair_id", "backbone", "treatment", "seed"))
        rp_list = [r for r in json.loads((args.arm6_data / "real_pairs.json").read_text(encoding="utf-8")) if r["overlap_status"] == "non_overlapping"][:lim]
        cgt_list = json.loads((args.arm6_data / "contrast_gt.json").read_text(encoding="utf-8"))[:lim]
        trts = ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20")
        print(f"[arm7:7a] backbone={args.backbone} non_ov={len(rp_list)} cgt={len(cgt_list)}", flush=True)

        for item in rp_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            memo = {}
            for trt in trts:
                if ("7a_nonov", pid, args.backbone, trt, "0") in done:
                    continue
                rule, ds_f, dt_f, m_str, ms_d = _detect_pair_rule(u8_s, u8_t, trt, det_cache, f"7a_nonov|{pid}")
                crop_sig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met = _run_fit(
                    matcher, s_f, t_f, rule, pair_seed(0, f"7an|{pid}|{crop_sig}"),
                    u8_s.shape[0], u8_t.shape[0], item["gt_bar_h_src"], item["gt_bar_h_tgt"], memo=memo,
                )
                row = {k: "" for k in FIELDS}
                row.update(
                    module="7a_nonov", dataset="real_nonvelox", vendor=item["vendor"], pair_id=pid,
                    overlap_status="non_overlapping", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=item["gt_bar_h_src"], gt_bar_h_tgt=item["gt_bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, det_ms_total=ms_d, git_commit=commit,
                )
                row.update(met)
                w.writerow(row)
                fp.flush()

        for item in cgt_list:
            pid = item["pair_id"]
            u8_s = cv2.imread(str(args.arm6_data / item["src_rel"]), cv2.IMREAD_GRAYSCALE)
            u8_t = cv2.imread(str(args.arm6_data / item["tgt_rel"]), cv2.IMREAD_GRAYSCALE)
            gdf = pd.read_csv(args.arm6_data / item["gt_rel"])
            s_gt, t_gt = gdf[["src_x", "src_y"]].to_numpy(float), gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            s_f, t_f = _to_f32_rgb(u8_s), _to_f32_rgb(u8_t)
            orig_hw = (u8_s.shape[0] - item["bar_h_src"], u8_s.shape[1])
            memo = {}
            for trt in trts:
                if ("7a_cgt", pid, args.backbone, trt, "0") in done:
                    continue
                rule, ds_f, dt_f, m_str, ms_d = _detect_pair_rule(u8_s, u8_t, trt, det_cache, f"7a_cgt|{pid}")
                crop_sig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met = _run_fit(
                    matcher, s_f, t_f, rule, pair_seed(0, f"7ac|{pid}|{crop_sig}"),
                    u8_s.shape[0], u8_t.shape[0], item["bar_h_src"], item["bar_h_tgt"],
                    src_gt=s_gt, tgt_gt=t_gt, orig_hw=orig_hw, memo=memo,
                )
                row = {k: "" for k in FIELDS}
                row.update(
                    module="7a_cgt", dataset="contrast_gt", vendor=item["vendor"], pair_id=pid,
                    overlap_status="overlapping_gt", backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=item["bar_h_src"], gt_bar_h_tgt=item["bar_h_tgt"],
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, det_ms_total=ms_d, git_commit=commit,
                )
                row.update(met)
                w.writerow(row)
                fp.flush()

        fp.close()
        _save_cache(cache_p, det_cache)

    # Load AmalgaMatch & External only if needed
    if "7b_baselines_am187" in mods or "7c_synth40x5_v6" in mods:
        am_loader = AmalgaMatchLoader(args.amalgamatch_root)
        ext_loader = MaterialsPoolLoader(args.external_root)
        am_by_id = {r.pair_id: r for r in am_loader.records}
        ext_by_id = {r.pair_id: r for r in ext_loader.records}
        am_cache: OrderedDict[str, object] = OrderedDict()
        ext_cache: OrderedDict[str, object] = OrderedDict()

        def get_pair(ds: str, pid: str):
            cache = am_cache if ds == "amalgamatch" else ext_cache
            if pid in cache:
                cache.move_to_end(pid)
                return cache[pid]
            loader = am_loader if ds == "amalgamatch" else ext_loader
            rec_map = am_by_id if ds == "amalgamatch" else ext_by_id
            while len(cache) >= 2:
                cache.popitem(last=False)
                gc.collect()
            val = loader.load_pair(rec_map[pid])
            cache[pid] = val
            return val

    # =========================================================================
    # 7B: Blind-routed AmalgaMatch-187 across all baseline remedies (+ 5-seed dense check)
    # =========================================================================
    if "7b_baselines_am187" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm7_{args.backbone}_7b_am187.csv", ("module", "pair_id", "backbone", "treatment", "seed"))
        recs = am_loader.records[:lim]
        trts_s0 = ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20")
        print(f"[arm7:7b_am187] backbone={args.backbone} pairs={len(recs)}", flush=True)
        for idx, rec in enumerate(recs, 1):
            pid = rec.pair_id
            pair = get_pair("amalgamatch", pid)
            u8_s, u8_t = _to_u8(pair.source), _to_u8(pair.target)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            gt_bh = 188 if "MoTaTiZrHf" in rec.subclass and u8_s.shape[0] >= 2150 else (144 if "MoTaTiZrHf" in rec.subclass else 0)
            memo = {}

            # Seed 0 across all 5 remedies (with exact crop deduplication!)
            for trt in trts_s0:
                if ("7b_am", pid, args.backbone, trt, "0") in done:
                    continue
                rule, ds_f, dt_f, m_str, ms_d = _detect_pair_rule(u8_s, u8_t, trt, det_cache, f"7b_am|{pid}")
                crop_sig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                met = _run_fit(
                    matcher, pair.source, pair.target, rule, pair_seed(0, f"7bam|{pid}|{crop_sig}"),
                    u8_s.shape[0], u8_t.shape[0], gt_bh, gt_bh,
                    src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw, memo=memo,
                )
                row = {k: "" for k in FIELDS}
                row.update(
                    module="7b_am", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                    overlap_status=rec.group, backbone=args.backbone, treatment=trt, seed=0,
                    h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                    gt_bar_h_src=gt_bh, gt_bar_h_tgt=gt_bh,
                    det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                    crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                    rows_tgt=rule.rows_tgt if rule else 0, det_ms_total=ms_d, git_commit=commit,
                )
                row.update(met)
                w.writerow(row)
                fp.flush()

            # Propagate 5-seed variance for dense matchers on blind_bot18 & ocr_hybrid_tiled (A31, consistent 10k iters!)
            if args.backbone in DENSE_BACKBONES:
                for sd in (1, 2, 3, 4):
                    for trt in ("ocr_hybrid_tiled", "blind_bot18"):
                        if ("7b_am", pid, args.backbone, trt, str(sd)) in done:
                            continue
                        rule, ds_f, dt_f, m_str, ms_d = _detect_pair_rule(u8_s, u8_t, trt, det_cache, f"7b_am|{pid}")
                        crop_sig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                        met = _run_fit(
                            matcher, pair.source, pair.target, rule, pair_seed(sd, f"7bam|{pid}|{crop_sig}"),
                            u8_s.shape[0], u8_t.shape[0], gt_bh, gt_bh,
                            src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw, memo=memo,
                        )
                        row = {k: "" for k in FIELDS}
                        row.update(
                            module="7b_am", dataset="amalgamatch", vendor=rec.subclass, pair_id=pid,
                            overlap_status=rec.group, backbone=args.backbone, treatment=trt, seed=sd,
                            h_s=u8_s.shape[0], w_s=u8_s.shape[1], h_t=u8_t.shape[0], w_t=u8_t.shape[1],
                            gt_bar_h_src=gt_bh, gt_bar_h_tgt=gt_bh,
                            det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                            crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                            rows_tgt=rule.rows_tgt if rule else 0, det_ms_total=ms_d, git_commit=commit,
                        )
                        row.update(met)
                        w.writerow(row)
                        fp.flush()

            if idx % 40 == 0 or idx == len(recs):
                print(f"  [7b_am187 {args.backbone}] {idx}/{len(recs)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp.close()
        _save_cache(cache_p, det_cache)

    # =========================================================================
    # 7C: 40-pair x 5-vendor synthetic suite — Exact GT BML Raw + Tiled OCR-Hybrid + Baselines
    # =========================================================================
    if "7c_synth40x5_v6" in mods:
        fp, w, done = _open_csv(args.out_dir / f"arm7_{args.backbone}_7c_synth40x5.csv", ("module", "pair_id", "backbone", "treatment", "seed"))
        mv40 = [tuple(ln.strip().split("|", 1)) for ln in (ROOT / "results/arm4/pairs_multivendor.txt").read_text(encoding="utf-8").splitlines() if ln.strip()][:lim]
        trts = ("raw", "ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20")
        print(f"[arm7:7c_synth40x5] backbone={args.backbone} pairs={len(mv40)} x 5 styles x {len(trts)} trts", flush=True)

        for idx, (ds, pid) in enumerate(mv40, 1):
            pair = get_pair(ds, pid)
            orig_hw = (pair.source.shape[0], pair.source.shape[1])
            for style in VENDOR_STYLES_5:
                p_seed = pair_seed(0, f"inj|{ds}|{pid}|{style}")
                s_inj, bh_s = inject_overlay(pair.source, style, variant="src", seed=p_seed)
                t_inj, bh_t = inject_overlay(pair.target, style, variant="tgt", seed=p_seed)
                u8_s, u8_t = _to_u8(s_inj), _to_u8(t_inj)
                memo = {}
                for mode in trts:
                    trt = f"{style}__{mode}"
                    if ("7c_synth", pid, args.backbone, trt, "0") in done:
                        continue
                    rule, ds_f, dt_f, m_str, ms_d = _detect_pair_rule(u8_s, u8_t, mode, det_cache, f"7c|{ds}|{pid}|{style}")
                    crop_sig = f"{rule.side}_{rule.rows_src}_{rule.rows_tgt}" if rule else "none_0_0"
                    met = _run_fit(
                        matcher, s_inj, t_inj, rule, pair_seed(0, f"7cs|{pid}|{style}|{crop_sig}"),
                        s_inj.shape[0], t_inj.shape[0], int(bh_s), int(bh_t),
                        src_gt=pair.gt.src_xy, tgt_gt=pair.gt.tgt_xy, orig_hw=orig_hw, memo=memo,
                    )
                    row = {k: "" for k in FIELDS}
                    row.update(
                        module="7c_synth", dataset=ds, vendor=style, pair_id=pid,
                        overlap_status="synthetic_gt", backbone=args.backbone, treatment=trt, seed=0,
                        h_s=s_inj.shape[0], w_s=s_inj.shape[1], h_t=t_inj.shape[0], w_t=t_inj.shape[1],
                        gt_bar_h_src=int(bh_s), gt_bar_h_tgt=int(bh_t),
                        det_flag_s=ds_f, det_flag_t=dt_f, det_mode=m_str,
                        crop_side=rule.side if rule else "", rows_src=rule.rows_src if rule else 0,
                        rows_tgt=rule.rows_tgt if rule else 0, det_ms_total=ms_d, git_commit=commit,
                    )
                    row.update(met)
                    w.writerow(row)
                    fp.flush()
            if idx % 10 == 0 or idx == len(mv40):
                print(f"  [7c_synth40x5 {args.backbone}] {idx}/{len(mv40)} ({time.perf_counter()-t_all:.1f}s)", flush=True)
        fp.close()
        _save_cache(cache_p, det_cache)

    print(f"[arm7 DONE] backbone={args.backbone} elapsed={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
