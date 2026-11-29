"""Study 4 (Arm 4) GPU runner: addresses all Round-2 methodological, multi-vendor, and seed-variance audits.

Modules (`--modules`, comma-separated, default `4a,4b,4c,4d`):
  4a : Full AmalgaMatch (187 raw + 67 exact_crop + 67 exact_inpaint) + External (58) with:
       - Torr (1998) scale-invariant GRIC vs legacy_bic vs affine-only vs homography-only (zero extra GPU)
       - MAGSAC++ threshold sweep: 2.5, 5.5, 10.0 native px, 2.0 matcher px, 0.3% diagonal (zero extra GPU)
       - Correspondence-level border masking before MAGSAC++ on raw passes (zero extra GPU)
       - Full spatial ablation metrics (8/10/12/15% borders, hull p=0.25/0.5/1.0, symmetric G8x8, n_inl_g)
       - Fair two-pass equivariance on 187 raw + 67 exact_crop: +7 deg rotation & 90% interior crop
       - MA-ELoFTR configuration check (thresh=0.05 long_side & stretch) when backbone == matchanything
  4b : Unbiased 40-pair multi-vendor & equal-height control suite (20 AM across 20 scenes + 20 Ext across 18 clusters):
       - 9 treatments: ctrl_blank, ctrl_texture, ctrl_shared_tex, velox_same, zeiss_same, zeiss_diff,
         jeol_same, tescan_3line, interior_overlay (plus FREE corr_mask on every detected vendor bar)
       - Remediation showdown (exact_crop + exact_inpaint) on 24 pairs x 4 vendor styles
  4c : 5-seed stochasticity & identical-input seed-only control on fixed hardware:
       - Dense matchers (ma_roma, romav2, minima_roma): seeds 1..4 on 20 sham x {identical, sham_crop, sham_inpaint}
         (+ seed 0 sham_crop/inpaint), 67 overlay x {raw+corr_mask, exact_crop, exact_inpaint}, 58 external
       - Sparse/semi-dense matchers: seed 1 identical-input GPU determinism check + seed 0 sham_crop/inpaint
         + 5 CPU MAGSAC++ seeds on 4a correspondences (recorded inline in 4c)
  4d : High-resolution (max_long_side=1280) sensitivity on 30 pairs (ma_roma, minima_roma) +
       multi-scale coarse-to-fine zoom (register_v2) on 67 exact_crop overlay + 20 Multiscale/SlipPartitioning (ma_roma).

One process per backbone (`--backbone`) for isolated GPU memory. Every CSV is resumable.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_baselines_A import RANSAC_PX, make_matcher  # noqa: E402

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.detectors import (  # noqa: E402
    equivariance_interior_crop,
    equivariance_small_angle,
    extract_single_pass_detectors,
    interior_crop,
    mask_border_correspondences,
    rotate_small_angle,
    spatial_inlier_metrics_extended,
)
from cma.estimators.consensus import fit_all_models, fit_transform  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import (  # noqa: E402
    MULTI_VENDOR_STYLES,
    V2_EXACT_MARGIN_PX,
    analyze,
    analyze_v2,
    crop_overlay,
    exact_crop_rule,
    inject_overlay,
    inpaint_overlay,
    overlay_rule,
    read_gray_u8,
    sham_rule,
    uncrop_homography,
)
from cma.pipeline.register_v2 import register_v2  # noqa: E402
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DENSE_BACKBONES = {"ma_roma", "romav2", "minima_roma"}
REMEDY_VENDORS = ("velox_same", "zeiss_same", "zeiss_diff", "tescan_3line")

BASE_FIELDS = [
    "module", "dataset", "pair_id", "scene", "group", "subclass", "cluster",
    "backbone", "treatment", "seed",
    "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    "n_gt", "bar_h_src", "bar_h_tgt", "v1_det", "v2_det", "crop_side", "rows_src", "rows_tgt",
    "n_matches", "n_inliers", "valid_fit", "family", "mu_ed", "med_ed", "mu_ed_pct_diag",
    "s1", "mean_conf_inliers", "mean_inlier_residual",
    "hull_area_src_frac", "hull_area_tgt_frac", "hull_area_max", "hull_area_min",
    "grid8_src", "grid8_tgt", "grid8_max",
    "f_border_08", "f_border_10", "f_border_12", "f_border_15",
    "s_g_p025", "s_g_p050", "s_g_p100", "s_g_sym_hull", "s_grid_sym", "n_inl_g",
    "frame_lock_err_px", "frame_lock_err_diag", "identity_lock_err_px",
    # Model-selector ablation (A14)
    "family_legacy", "mu_ed_legacy", "mu_ed_aff", "n_inl_aff", "mu_ed_hom", "n_inl_hom",
    "gric_aff", "gric_hom",
    # Threshold sensitivity (A15)
    "mu_ed_t2p5", "mu_ed_t10", "tau_2mpx", "mu_ed_t2mpx", "s_g_t2mpx", "tau_03pct", "mu_ed_t03pct", "s_g_t03pct",
    # Correspondence masking on raw pass (A16)
    "mask_applied", "mask_n_matches", "mask_n_inliers", "mask_mu_ed", "mask_frame_lock_px", "mask_s_g",
    # Fair equivariance (A17)
    "rot7_status", "rot7_err_px", "rot7_err_diag", "crop90_status", "crop90_err_px", "crop90_err_diag",
    "runtime_fwd_s", "status", "error", "error_kind", "git_commit",
]


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def _fmt(v: float | int | str | None, nd: int = 6) -> str:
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


def _classify_error(exc: Exception) -> str:
    msg = str(exc).lower()
    if "correspondences" in msg or "transform estimation failed" in msg or "need >= 4" in msg:
        return "matcher_insufficient"
    return "infrastructure"


def _to_gray_u8(im: np.ndarray) -> np.ndarray:
    a = np.asarray(im, dtype=np.float32)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    if a.max() <= 1.5:
        a = a * 255.0
    return np.clip(np.round(a), 0, 255).astype(np.uint8)


def _eval_err(H_eff: np.ndarray | None, pair, uncrop_rule) -> tuple[float, float]:
    if H_eff is None or not np.all(np.isfinite(H_eff)):
        return float("inf"), float("inf")
    H_orig = uncrop_homography(H_eff, uncrop_rule)
    m = registration_metrics(project(H_orig, pair.gt.tgt_xy), pair.gt.src_xy)
    return float(m.mu_err), float(m.med_err)


def _extract_metrics_for_fit(corr, est, h_se: int, w_se: int, h_te: int, w_te: int) -> dict[str, float]:
    base = extract_single_pass_detectors(corr, est, h_se, w_se, h_te, w_te)
    in_mask = np.asarray(est.inliers, dtype=bool)
    inl_src = corr.a_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    inl_tgt = corr.b_xy[in_mask] if est.n_inliers > 0 else np.zeros((0, 2), dtype=np.float64)
    ext = spatial_inlier_metrics_extended(
        inl_src, inl_tgt, h_se, w_se, h_te, w_te, s1=base["s1"], n_inliers=int(est.n_inliers)
    )
    out = dict(base)
    out.update(ext)
    return out


def _fit_tau_summary(corr, pair, uncrop_rule, h_se: int, w_se: int, h_te: int, w_te: int, tau: float) -> tuple[float, float]:
    try:
        est = fit_transform(corr.b_xy, corr.a_xy, family="auto", ransac_threshold_px=tau, selector="gric")
        mu, _ = _eval_err(est.as_3x3(), pair, uncrop_rule)
        met = _extract_metrics_for_fit(corr, est, h_se, w_se, h_te, w_te)
        return mu, met["s_g_p050"]
    except Exception:  # noqa: BLE001
        return float("inf"), float("-inf")


def _run_forward_and_cpu_suite(
    matcher,
    src_eff: np.ndarray,
    tgt_eff: np.ndarray,
    pair,
    uncrop_rule,
    seed_int: int,
    do_thresh_sweep: bool = False,
    mask_rule=None,
    max_long_side: int = 832,
) -> tuple[object, object, dict]:
    """Run ONE GPU matcher pass and compute GRIC/legacy/aff/hom + optional threshold sweep + corr_mask on CPU."""
    h_s, w_s = pair.source.shape[:2]
    h_se, w_se = src_eff.shape[:2]
    h_te, w_te = tgt_eff.shape[:2]
    diag_s = math.hypot(h_s, w_s)

    seed_everything(seed_int)
    t0 = time.perf_counter()
    corr = matcher.match(src_eff, tgt_eff)
    dt_fwd = time.perf_counter() - t0
    if len(corr) < 4:
        raise RuntimeError(f"only {len(corr)} correspondences")

    # Primary GRIC + legacy_bic + affine + homography at RANSAC_PX (5.5 px)
    seed_everything(seed_int)
    fits = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=RANSAC_PX)
    est = fits["gric"]
    mu_ed, med_ed = _eval_err(est.as_3x3(), pair, uncrop_rule)
    met = _extract_metrics_for_fit(corr, est, h_se, w_se, h_te, w_te)

    leg_est = fits["legacy_bic"]
    mu_leg, _ = _eval_err(leg_est.as_3x3(), pair, uncrop_rule)
    aff_est = fits["affine"]
    hom_est = fits["homography"]
    mu_aff, _ = _eval_err(aff_est.as_3x3() if aff_est is not None else None, pair, uncrop_rule)
    mu_hom, _ = _eval_err(hom_est.as_3x3() if hom_est is not None else None, pair, uncrop_rule)

    res = dict(
        n_matches=len(corr),
        n_inliers=est.n_inliers,
        valid_fit=1,
        family=est.family,
        mu_ed=_fmt(mu_ed, 3),
        med_ed=_fmt(med_ed, 3),
        mu_ed_pct_diag=_fmt(100.0 * mu_ed / diag_s, 4),
        s1=_fmt(met["s1"], 6),
        mean_conf_inliers=_fmt(met["mean_conf_inliers"], 6),
        mean_inlier_residual=_fmt(met["mean_inlier_residual"], 6),
        hull_area_src_frac=_fmt(met["hull_area_src_frac"], 6),
        hull_area_tgt_frac=_fmt(met["hull_area_tgt_frac"], 6),
        hull_area_max=_fmt(met["hull_area_max"], 6),
        hull_area_min=_fmt(met["hull_area_min"], 6),
        grid8_src=_fmt(met["grid8_src"], 6),
        grid8_tgt=_fmt(met["grid8_tgt"], 6),
        grid8_max=_fmt(met["grid8_max"], 6),
        f_border_08=_fmt(met["f_border_08"], 6),
        f_border_10=_fmt(met["f_border_10"], 6),
        f_border_12=_fmt(met["f_border_12"], 6),
        f_border_15=_fmt(met["f_border_15"], 6),
        s_g_p025=_fmt(met["s_g_p025"], 6),
        s_g_p050=_fmt(met["s_g_p050"], 6),
        s_g_p100=_fmt(met["s_g_p100"], 6),
        s_g_sym_hull=_fmt(met["s_g_sym_hull"], 6),
        s_grid_sym=_fmt(met["s_grid_sym"], 6),
        n_inl_g=_fmt(met["n_inl_g"], 3),
        frame_lock_err_px=_fmt(met["frame_lock_err_px"], 4),
        frame_lock_err_diag=_fmt(met["frame_lock_err_diag"], 6),
        identity_lock_err_px=_fmt(met["identity_lock_err_px"], 4),
        family_legacy=leg_est.family,
        mu_ed_legacy=_fmt(mu_leg, 3),
        mu_ed_aff=_fmt(mu_aff, 3),
        n_inl_aff=aff_est.n_inliers if aff_est is not None else 0,
        mu_ed_hom=_fmt(mu_hom, 3),
        n_inl_hom=hom_est.n_inliers if hom_est is not None else 0,
        gric_aff=_fmt(fits["gric_aff"], 2),
        gric_hom=_fmt(fits["gric_hom"], 2),
        runtime_fwd_s=_fmt(dt_fwd, 3),
    )

    if do_thresh_sweep:
        scale_s = min(1.0, float(max_long_side) / float(max(h_se, w_se)))
        tau_2mpx = max(2.0, 2.0 / scale_s)
        tau_03pct = max(2.0, 0.003 * diag_s)
        mu_2p5, _ = _fit_tau_summary(corr, pair, uncrop_rule, h_se, w_se, h_te, w_te, 2.5)
        mu_10, _ = _fit_tau_summary(corr, pair, uncrop_rule, h_se, w_se, h_te, w_te, 10.0)
        mu_2mpx, sg_2mpx = _fit_tau_summary(corr, pair, uncrop_rule, h_se, w_se, h_te, w_te, tau_2mpx)
        mu_03, sg_03 = _fit_tau_summary(corr, pair, uncrop_rule, h_se, w_se, h_te, w_te, tau_03pct)
        res.update(
            mu_ed_t2p5=_fmt(mu_2p5, 3),
            mu_ed_t10=_fmt(mu_10, 3),
            tau_2mpx=_fmt(tau_2mpx, 3),
            mu_ed_t2mpx=_fmt(mu_2mpx, 3),
            s_g_t2mpx=_fmt(sg_2mpx, 6),
            tau_03pct=_fmt(tau_03pct, 3),
            mu_ed_t03pct=_fmt(mu_03, 3),
            s_g_t03pct=_fmt(sg_03, 6),
        )

    if mask_rule is not None:
        m_corr = mask_border_correspondences(
            corr, mask_rule.side, mask_rule.rows_src, mask_rule.side, mask_rule.rows_tgt, h_se, h_te
        )
        res["mask_applied"] = 1
        res["mask_n_matches"] = len(m_corr)
        if len(m_corr) >= 4:
            try:
                seed_everything(seed_int + 17)
                m_est = fit_transform(m_corr.b_xy, m_corr.a_xy, family="auto", ransac_threshold_px=RANSAC_PX, selector="gric")
                m_mu, _ = _eval_err(m_est.as_3x3(), pair, uncrop_rule)
                m_met = _extract_metrics_for_fit(m_corr, m_est, h_se, w_se, h_te, w_te)
                res.update(
                    mask_n_inliers=m_est.n_inliers,
                    mask_mu_ed=_fmt(m_mu, 3),
                    mask_frame_lock_px=_fmt(m_met["frame_lock_err_px"], 4),
                    mask_s_g=_fmt(m_met["s_g_p050"], 6),
                )
            except Exception:  # noqa: BLE001
                res.update(mask_n_inliers=0, mask_mu_ed="inf", mask_frame_lock_px="inf", mask_s_g="-inf")
        else:
            res.update(mask_n_inliers=0, mask_mu_ed="inf", mask_frame_lock_px="inf", mask_s_g="-inf")
    else:
        res["mask_applied"] = 0

    return corr, est, res


def _run_fair_equivariance(matcher, src_eff: np.ndarray, tgt_eff: np.ndarray, H_eff: np.ndarray, base_seed: int) -> dict:
    """Two physically fair equivariance checks: +7 deg small-angle rotation and 90% symmetric interior crop."""
    h_se, w_se = src_eff.shape[:2]
    h_te, w_te = tgt_eff.shape[:2]
    out = {}

    # 1. +7 deg small-angle rotation
    try:
        tgt_r = rotate_small_angle(tgt_eff, angle_deg=7.0)
        seed_everything(base_seed + 101)
        c_r = matcher.match(src_eff, tgt_r)
        if len(c_r) < 4:
            raise RuntimeError(f"only {len(c_r)} correspondences")
        e_r = fit_transform(c_r.b_xy, c_r.a_xy, family="auto", ransac_threshold_px=RANSAC_PX, selector="gric")
        epx, ediag = equivariance_small_angle(H_eff, e_r.as_3x3(), h_se, w_se, h_te, w_te, angle_deg=7.0)
        out.update(rot7_status="ok", rot7_err_px=_fmt(epx, 4), rot7_err_diag=_fmt(ediag, 6))
    except Exception as e:  # noqa: BLE001
        out.update(rot7_status=f"failed:{_classify_error(e)}", rot7_err_px="inf", rot7_err_diag="inf")

    # 2. 90% symmetric interior crop (5% trimmed on all 4 sides, upright preserved, zero interpolation)
    try:
        tgt_c, ky, kx = interior_crop(tgt_eff, frac=0.05)
        seed_everything(base_seed + 202)
        c_c = matcher.match(src_eff, tgt_c)
        if len(c_c) < 4:
            raise RuntimeError(f"only {len(c_c)} correspondences")
        e_c = fit_transform(c_c.b_xy, c_c.a_xy, family="auto", ransac_threshold_px=RANSAC_PX, selector="gric")
        cpx, cdiag = equivariance_interior_crop(H_eff, e_c.as_3x3(), h_se, w_se, h_te, w_te, ky, kx)
        out.update(crop90_status="ok", crop90_err_px=_fmt(cpx, 4), crop90_err_diag=_fmt(cdiag, 6))
    except Exception as e:  # noqa: BLE001
        out.update(crop90_status=f"failed:{_classify_error(e)}", crop90_err_px="inf", crop90_err_diag="inf")

    return out


def _empty_row(module: str, dataset: str, rec, pair, backbone: str, treatment: str, seed: int, commit: str) -> dict:
    row = {k: "" for k in BASE_FIELDS}
    scene = rec.pair_id.split("#")[0]
    row.update(
        module=module,
        dataset=dataset,
        pair_id=rec.pair_id,
        scene=scene,
        group=rec.group,
        subclass=rec.subclass,
        cluster=getattr(rec, "cluster", scene),
        backbone=backbone,
        treatment=treatment,
        seed=seed,
        h_s=pair.source.shape[0],
        w_s=pair.source.shape[1],
        h_t=pair.target.shape[0],
        w_t=pair.target.shape[1],
        n_gt=len(pair.gt),
        valid_fit=0,
        status="ok",
        error="",
        error_kind="",
        git_commit=commit,
    )
    return row


def _read_lines(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def _open_csv(out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[str, str, str, str, str, str]] = set()
    if out_path.exists():
        with out_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done.add((r["module"], r["dataset"], r["pair_id"], r["backbone"], r["treatment"], str(r["seed"])))
    write_header = not out_path.exists()
    fp = out_path.open("a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fp, fieldnames=BASE_FIELDS)
    if write_header:
        writer.writeheader()
        fp.flush()
    return fp, writer, done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amalgamatch-root", default="data/AmalgaMatch")
    ap.add_argument("--external-root", default=r"D:\correlative-microscopy\arm3_external")
    ap.add_argument("--modules", default="4a,4b,4c,4d")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0, help="cap items per sub-queue for fast smoke testing")
    args = ap.parse_args()

    mods = [m.strip().lower() for m in args.modules.split(",") if m.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = git_commit()
    lim = args.limit if args.limit > 0 else None

    am_loader = AmalgaMatchLoader(args.amalgamatch_root)
    am_recs = {r.pair_id: r for r in am_loader.records}
    ext_loader = MaterialsPoolLoader(args.external_root)
    ext_recs = {r.pair_id: r for r in ext_loader.records}

    overlay_pids = _read_lines(ROOT / "results/arm1/pairs_overlay.txt")
    sham_pids = _read_lines(ROOT / "results/arm1/pairs_sham.txt")
    mv_items = [tuple(ln.split("|", 1)) for ln in _read_lines(ROOT / "results/arm4/pairs_multivendor.txt")]
    mv_rem_items = [tuple(ln.split("|", 1)) for ln in _read_lines(ROOT / "results/arm4/pairs_multivendor_remedy.txt")]
    res1280_items = [tuple(ln.split("|", 1)) for ln in _read_lines(ROOT / "results/arm4/pairs_res1280.txt")]

    pair_cache: dict[tuple[str, str], object] = {}
    ana_v2_cache: dict[str, dict] = {}
    ana_v1_cache: dict[str, dict] = {}

    def get_pair(ds: str, pid: str):
        k = (ds, pid)
        if k not in pair_cache:
            if len(pair_cache) > 8:
                pair_cache.clear()
            loader = am_loader if ds == "amalgamatch" else ext_loader
            rec = am_recs[pid] if ds == "amalgamatch" else ext_recs[pid]
            pair_cache[k] = loader.load_pair(rec)
        return pair_cache[k]

    def get_rec(ds: str, pid: str):
        return am_recs[pid] if ds == "amalgamatch" else ext_recs[pid]

    def get_v2(path: Path) -> dict:
        s = str(path)
        if s not in ana_v2_cache:
            ana_v2_cache[s] = analyze_v2(read_gray_u8(path))
        return ana_v2_cache[s]

    def get_v1(path: Path) -> dict:
        s = str(path)
        if s not in ana_v1_cache:
            ana_v1_cache[s] = analyze(read_gray_u8(path))
        return ana_v1_cache[s]

    matcher = make_matcher(args.backbone, args.device)
    t_all = time.perf_counter()

    # ===================================================================== MODULE 4A
    if "4a" in mods:
        fp, writer, done = _open_csv(out_dir / f"arm4_{args.backbone}_4a.csv")
        queue_4a: list[tuple[str, str, str, bool]] = []  # (ds, pid, treat, do_equiv)
        for r in am_loader.records[:lim]:
            queue_4a.append(("amalgamatch", r.pair_id, "raw", True))
        for pid in overlay_pids[:lim]:
            queue_4a.append(("amalgamatch", pid, "exact_crop", True))
            queue_4a.append(("amalgamatch", pid, "exact_inpaint", False))
        for r in ext_loader.records[:lim]:
            queue_4a.append(("external", r.pair_id, "kept", False))

        print(f"[arm4:4a] backbone={args.backbone} queue={len(queue_4a)}", flush=True)
        for i, (ds, pid, treat, do_eq) in enumerate(queue_4a, 1):
            key = ("4a", ds, pid, args.backbone, treat, "0")
            if key in done:
                continue
            rec = get_rec(ds, pid)
            pair = get_pair(ds, pid)
            row = _empty_row("4a", ds, rec, pair, args.backbone, treat, 0, commit)
            try:
                src, tgt = pair.source, pair.target
                a1s, a1t = get_v1(rec.source_path), get_v1(rec.target_path)
                a2s, a2t = get_v2(rec.source_path), get_v2(rec.target_path)
                v1_r = overlay_rule(a1s, a1t)
                v2_r = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX)
                row["v1_det"] = int(v1_r is not None)
                row["v2_det"] = int(v2_r is not None)

                uncrop_r = None
                mask_r = None
                if treat in ("raw", "kept"):
                    src_eff, tgt_eff = src, tgt
                    mask_r = v2_r if (ds == "amalgamatch" and pid in overlay_pids and v2_r is not None) else None
                elif treat == "exact_crop":
                    assert v2_r is not None, f"v2 missed overlay on {pid}"
                    src_eff, tgt_eff = crop_overlay(src, tgt, v2_r)
                    uncrop_r = v2_r
                    row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                elif treat == "exact_inpaint":
                    assert v2_r is not None, f"v2 missed overlay on {pid}"
                    src_eff, tgt_eff = inpaint_overlay(src, tgt, v2_r, seed=pair_seed(0, pid))
                    row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                else:
                    raise ValueError(treat)

                row.update(
                    h_s_eff=src_eff.shape[0], w_s_eff=src_eff.shape[1],
                    h_t_eff=tgt_eff.shape[0], w_t_eff=tgt_eff.shape[1],
                )
                s_int = pair_seed(0, f"4a|{ds}|{pid}|{treat}|s0")
                corr, est, met = _run_forward_and_cpu_suite(
                    matcher, src_eff, tgt_eff, pair, uncrop_r, s_int,
                    do_thresh_sweep=True, mask_rule=mask_r,
                )
                row.update(met)
                if do_eq:
                    eq = _run_fair_equivariance(matcher, src_eff, tgt_eff, est.as_3x3(), s_int)
                    row.update(eq)
            except Exception as e:  # noqa: BLE001
                row["status"] = "failed"
                row["error"] = str(e)[:240]
                row["error_kind"] = _classify_error(e)
                if row["error_kind"] == "infrastructure":
                    traceback.print_exc()
            writer.writerow(row)
            fp.flush()
            if i % 25 == 0 or i == len(queue_4a):
                print(f"[4a|{i}/{len(queue_4a)}|{time.perf_counter()-t_all:6.1f}s] {args.backbone} {treat} {pid}: {row['status']} ed={row['mu_ed']} sg={row['s_g_p050'][:5]}", flush=True)

        # MA-ELoFTR configuration diagnostic (A25): thresh=0.05 long_side & stretch
        if args.backbone == "matchanything":
            from cma.matchers.matchanything import MatchAnythingMatcher

            for cfg_name, rmode in (("ma_t005_long", "long_side"), ("ma_t005_stretch", "stretch")):
                m_alt = MatchAnythingMatcher(device=args.device, confidence_threshold=0.05, max_long_side=832, resize_mode=rmode)
                diag_q = [("amalgamatch", r.pair_id) for r in am_loader.records[:lim]] + [("external", r.pair_id) for r in ext_loader.records[:lim]]
                print(f"[arm4:4a:{cfg_name}] queue={len(diag_q)}", flush=True)
                for ds, pid in diag_q:
                    key = ("4a", ds, pid, args.backbone, cfg_name, "0")
                    if key in done:
                        continue
                    rec = get_rec(ds, pid)
                    pair = get_pair(ds, pid)
                    row = _empty_row("4a", ds, rec, pair, args.backbone, cfg_name, 0, commit)
                    row.update(h_s_eff=pair.source.shape[0], w_s_eff=pair.source.shape[1], h_t_eff=pair.target.shape[0], w_t_eff=pair.target.shape[1])
                    try:
                        s_int = pair_seed(0, f"4a|{ds}|{pid}|{cfg_name}|s0")
                        _, _, met = _run_forward_and_cpu_suite(m_alt, pair.source, pair.target, pair, None, s_int)
                        row.update(met)
                    except Exception as e:  # noqa: BLE001
                        row["status"] = "failed"
                        row["error"] = str(e)[:240]
                        row["error_kind"] = _classify_error(e)
                    writer.writerow(row)
                    fp.flush()
                del m_alt
        fp.close()

    # ===================================================================== MODULE 4B
    if "4b" in mods:
        fp, writer, done = _open_csv(out_dir / f"arm4_{args.backbone}_4b.csv")
        q_4b: list[tuple[str, str, str, str]] = []  # (ds, pid, style, mode)
        for ds, pid in mv_items[:lim]:
            for style in MULTI_VENDOR_STYLES:
                q_4b.append((ds, pid, style, "inject"))
        for ds, pid in mv_rem_items[:lim]:
            for style in REMEDY_VENDORS:
                q_4b.append((ds, pid, style, "exact_crop"))
                q_4b.append((ds, pid, style, "exact_inpaint"))

        print(f"[arm4:4b] backbone={args.backbone} queue={len(q_4b)}", flush=True)
        for i, (ds, pid, style, mode) in enumerate(q_4b, 1):
            treat = style if mode == "inject" else f"{style}__{mode}"
            key = ("4b", ds, pid, args.backbone, treat, "0")
            if key in done:
                continue
            rec = get_rec(ds, pid)
            pair = get_pair(ds, pid)
            row = _empty_row("4b", ds, rec, pair, args.backbone, treat, 0, commit)
            try:
                p_seed = pair_seed(0, f"inj|{ds}|{pid}|{style}")
                s_inj, bh_s = inject_overlay(pair.source, style, variant="src", seed=p_seed)
                t_inj, bh_t = inject_overlay(pair.target, style, variant="tgt", seed=p_seed)
                row.update(bar_h_src=bh_s, bar_h_tgt=bh_t)

                u8_s, u8_t = _to_gray_u8(s_inj), _to_gray_u8(t_inj)
                a1s, a1t = analyze(u8_s), analyze(u8_t)
                a2s, a2t = analyze_v2(u8_s), analyze_v2(u8_t)
                v1_r = overlay_rule(a1s, a1t)
                v2_r = exact_crop_rule(a2s, a2t, margin_px=V2_EXACT_MARGIN_PX)
                row["v1_det"] = int(v1_r is not None)
                row["v2_det"] = int(v2_r is not None)

                uncrop_r = None
                mask_r = None
                if mode == "inject":
                    src_eff, tgt_eff = s_inj, t_inj
                    mask_r = v2_r
                elif mode == "exact_crop":
                    if v2_r is None:
                        src_eff, tgt_eff = s_inj, t_inj
                    else:
                        src_eff, tgt_eff = crop_overlay(s_inj, t_inj, v2_r)
                        uncrop_r = v2_r
                        row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                elif mode == "exact_inpaint":
                    if v2_r is None:
                        src_eff, tgt_eff = s_inj, t_inj
                    else:
                        src_eff, tgt_eff = inpaint_overlay(s_inj, t_inj, v2_r, seed=p_seed)
                        row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                else:
                    raise ValueError(mode)

                row.update(
                    h_s_eff=src_eff.shape[0], w_s_eff=src_eff.shape[1],
                    h_t_eff=tgt_eff.shape[0], w_t_eff=tgt_eff.shape[1],
                )
                s_int = pair_seed(0, f"4b|{ds}|{pid}|{treat}|s0")
                _, _, met = _run_forward_and_cpu_suite(
                    matcher, src_eff, tgt_eff, pair, uncrop_r, s_int,
                    do_thresh_sweep=False, mask_rule=mask_r,
                )
                row.update(met)
            except Exception as e:  # noqa: BLE001
                row["status"] = "failed"
                row["error"] = str(e)[:240]
                row["error_kind"] = _classify_error(e)
                if row["error_kind"] == "infrastructure":
                    traceback.print_exc()
            writer.writerow(row)
            fp.flush()
            if i % 40 == 0 or i == len(q_4b):
                print(f"[4b|{i}/{len(q_4b)}|{time.perf_counter()-t_all:6.1f}s] {args.backbone} {treat} {pid}: {row['status']} ed={row['mu_ed']} mask_ed={row['mask_mu_ed']}", flush=True)
        fp.close()

    # ===================================================================== MODULE 4C
    if "4c" in mods:
        fp, writer, done = _open_csv(out_dir / f"arm4_{args.backbone}_4c.csv")
        is_dense = args.backbone in DENSE_BACKBONES
        q_4c: list[tuple[str, str, str, int]] = []  # (ds, pid, treat, seed)
        if is_dense:
            for pid in sham_pids[:lim]:
                for s in (1, 2, 3, 4):
                    q_4c.append(("amalgamatch", pid, "sham_identical", s))
                for s in (0, 1, 2, 3, 4):
                    q_4c.append(("amalgamatch", pid, "sham_crop", s))
                    q_4c.append(("amalgamatch", pid, "sham_inpaint", s))
            for pid in overlay_pids[:lim]:
                for s in (1, 2, 3, 4):
                    q_4c.append(("amalgamatch", pid, "raw", s))
                    q_4c.append(("amalgamatch", pid, "exact_crop", s))
                    q_4c.append(("amalgamatch", pid, "exact_inpaint", s))
            for r in ext_loader.records[:lim]:
                for s in (1, 2, 3, 4):
                    q_4c.append(("external", r.pair_id, "kept", s))
        else:
            # Sparse/semi-dense: GPU determinism check on 20 sham identical (seed 1) + seed 0 sham_crop/inpaint
            for pid in sham_pids[:lim]:
                q_4c.append(("amalgamatch", pid, "sham_identical", 1))
                q_4c.append(("amalgamatch", pid, "sham_crop", 0))
                q_4c.append(("amalgamatch", pid, "sham_inpaint", 0))

        print(f"[arm4:4c] backbone={args.backbone} dense={is_dense} queue={len(q_4c)}", flush=True)
        for i, (ds, pid, treat, s_idx) in enumerate(q_4c, 1):
            key = ("4c", ds, pid, args.backbone, treat, str(s_idx))
            if key in done:
                continue
            rec = get_rec(ds, pid)
            pair = get_pair(ds, pid)
            row = _empty_row("4c", ds, rec, pair, args.backbone, treat, s_idx, commit)
            try:
                src, tgt = pair.source, pair.target
                uncrop_r = None
                mask_r = None
                if treat in ("raw", "kept", "sham_identical"):
                    src_eff, tgt_eff = src, tgt
                    if treat == "raw":
                        v2_r = exact_crop_rule(get_v2(rec.source_path), get_v2(rec.target_path), margin_px=V2_EXACT_MARGIN_PX)
                        mask_r = v2_r
                elif treat == "exact_crop":
                    v2_r = exact_crop_rule(get_v2(rec.source_path), get_v2(rec.target_path), margin_px=V2_EXACT_MARGIN_PX)
                    assert v2_r is not None
                    src_eff, tgt_eff = crop_overlay(src, tgt, v2_r)
                    uncrop_r = v2_r
                    row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                elif treat == "exact_inpaint":
                    v2_r = exact_crop_rule(get_v2(rec.source_path), get_v2(rec.target_path), margin_px=V2_EXACT_MARGIN_PX)
                    assert v2_r is not None
                    src_eff, tgt_eff = inpaint_overlay(src, tgt, v2_r, seed=pair_seed(s_idx, pid))
                    row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                elif treat == "sham_crop":
                    sr = sham_rule(src.shape[:2], tgt.shape[:2])
                    src_eff, tgt_eff = crop_overlay(src, tgt, sr)
                    uncrop_r = sr
                    row.update(crop_side=sr.side, rows_src=sr.rows_src, rows_tgt=sr.rows_tgt)
                elif treat == "sham_inpaint":
                    sr = sham_rule(src.shape[:2], tgt.shape[:2])
                    src_eff, tgt_eff = inpaint_overlay(src, tgt, sr, seed=pair_seed(s_idx, pid))
                    row.update(crop_side=sr.side, rows_src=sr.rows_src, rows_tgt=sr.rows_tgt)
                else:
                    raise ValueError(treat)

                row.update(h_s_eff=src_eff.shape[0], w_s_eff=src_eff.shape[1], h_t_eff=tgt_eff.shape[0], w_t_eff=tgt_eff.shape[1])
                s_int = pair_seed(s_idx, f"4c|{ds}|{pid}|{treat}|s{s_idx}")
                _, _, met = _run_forward_and_cpu_suite(
                    matcher, src_eff, tgt_eff, pair, uncrop_r, s_int,
                    do_thresh_sweep=False, mask_rule=mask_r,
                )
                row.update(met)
            except Exception as e:  # noqa: BLE001
                row["status"] = "failed"
                row["error"] = str(e)[:240]
                row["error_kind"] = _classify_error(e)
            writer.writerow(row)
            fp.flush()
            if i % 50 == 0 or i == len(q_4c):
                print(f"[4c|{i}/{len(q_4c)}|{time.perf_counter()-t_all:6.1f}s] {args.backbone} {treat} s{s_idx} {pid}: {row['status']} ed={row['mu_ed']}", flush=True)
        fp.close()

    # ===================================================================== MODULE 4D
    if "4d" in mods and args.backbone in ("ma_roma", "minima_roma"):
        fp, writer, done = _open_csv(out_dir / f"arm4_{args.backbone}_4d.csv")

        # 1. Higher resolution sensitivity (max_long_side=1280) on 30 pairs (+ cropped overlay 10 = 40 runs)
        if args.backbone == "ma_roma":
            from cma.matchers.roma import RoMaMatcher
            m_hi = RoMaMatcher(variant="ma_outdoor", device=args.device, max_long_side=1280)
        else:
            from cma.matchers.vismatch_wrappers import MinimaMatcher
            m_hi = MinimaMatcher(variant="roma", device=args.device, max_long_side=1280)

        q_hi: list[tuple[str, str, str]] = []
        for ds, pid in res1280_items[:lim]:
            q_hi.append((ds, pid, "res1280_raw"))
            if ds == "amalgamatch" and pid in overlay_pids:
                q_hi.append((ds, pid, "res1280_exact_crop"))

        print(f"[arm4:4d:res1280] backbone={args.backbone} queue={len(q_hi)}", flush=True)
        for ds, pid, treat in q_hi:
            key = ("4d", ds, pid, args.backbone, treat, "0")
            if key in done:
                continue
            rec = get_rec(ds, pid)
            pair = get_pair(ds, pid)
            row = _empty_row("4d", ds, rec, pair, args.backbone, treat, 0, commit)
            try:
                uncrop_r = None
                if treat == "res1280_exact_crop":
                    v2_r = exact_crop_rule(get_v2(rec.source_path), get_v2(rec.target_path), margin_px=V2_EXACT_MARGIN_PX)
                    assert v2_r is not None
                    src_eff, tgt_eff = crop_overlay(pair.source, pair.target, v2_r)
                    uncrop_r = v2_r
                    row.update(crop_side=v2_r.side, rows_src=v2_r.rows_src, rows_tgt=v2_r.rows_tgt)
                else:
                    src_eff, tgt_eff = pair.source, pair.target
                row.update(h_s_eff=src_eff.shape[0], w_s_eff=src_eff.shape[1], h_t_eff=tgt_eff.shape[0], w_t_eff=tgt_eff.shape[1])
                s_int = pair_seed(0, f"4d|{ds}|{pid}|{treat}|s0")
                _, _, met = _run_forward_and_cpu_suite(
                    m_hi, src_eff, tgt_eff, pair, uncrop_r, s_int,
                    do_thresh_sweep=True, max_long_side=1280,
                )
                row.update(met)
            except Exception as e:  # noqa: BLE001
                row["status"] = "failed"
                row["error"] = str(e)[:240]
                row["error_kind"] = _classify_error(e)
            writer.writerow(row)
            fp.flush()
        del m_hi

        # 2. Multi-scale coarse-to-fine zoom (register_v2) check on MA-RoMa (67 exact_crop overlay + 20 Multiscale/SlipPartitioning)
        if args.backbone == "ma_roma":
            ms_sp = [r.pair_id for r in am_loader.records if r.group in ("Multiscale", "SlipPartitioning")][:20]
            q_v2 = [(pid, "v2zoom_exact_crop") for pid in overlay_pids[:lim]] + [(pid, "v2zoom_raw") for pid in ms_sp[:lim]]
            print(f"[arm4:4d:register_v2] queue={len(q_v2)}", flush=True)
            for pid, treat in q_v2:
                key = ("4d", "amalgamatch", pid, args.backbone, treat, "0")
                if key in done:
                    continue
                rec = get_rec("amalgamatch", pid)
                pair = get_pair("amalgamatch", pid)
                row = _empty_row("4d", "amalgamatch", rec, pair, args.backbone, treat, 0, commit)
                try:
                    uncrop_r = None
                    if treat == "v2zoom_exact_crop":
                        v2_r = exact_crop_rule(get_v2(rec.source_path), get_v2(rec.target_path), margin_px=V2_EXACT_MARGIN_PX)
                        assert v2_r is not None
                        src_eff, tgt_eff = crop_overlay(pair.source, pair.target, v2_r)
                        uncrop_r = v2_r
                    else:
                        src_eff, tgt_eff = pair.source, pair.target
                    row.update(h_s_eff=src_eff.shape[0], w_s_eff=src_eff.shape[1], h_t_eff=tgt_eff.shape[0], w_t_eff=tgt_eff.shape[1])
                    seed_everything(pair_seed(0, f"4d|{pid}|{treat}"))
                    t0 = time.perf_counter()
                    reg = register_v2(
                        src_eff, tgt_eff, matcher, pair.scale_ratio, ransac_threshold_px=RANSAC_PX
                    )
                    dt = time.perf_counter() - t0
                    est = reg.transform
                    from cma.matchers.base import Correspondences

                    corr = Correspondences(
                        a_xy=reg.src_xy,
                        b_xy=reg.tgt_xy,
                        confidence=np.full(len(reg.src_xy), np.nan, dtype=np.float64),
                    )
                    mu_ed, med_ed = _eval_err(est.as_3x3(), pair, uncrop_r)
                    met = _extract_metrics_for_fit(corr, est, src_eff.shape[0], src_eff.shape[1], tgt_eff.shape[0], tgt_eff.shape[1])
                    diag_s = math.hypot(pair.source.shape[0], pair.source.shape[1])
                    row.update(
                        n_matches=len(corr), n_inliers=est.n_inliers, valid_fit=1, family=est.family,
                        mu_ed=_fmt(mu_ed, 3), med_ed=_fmt(med_ed, 3), mu_ed_pct_diag=_fmt(100.0 * mu_ed / diag_s, 4),
                        s1=_fmt(met["s1"], 6), mean_conf_inliers=_fmt(met["mean_conf_inliers"], 6),
                        mean_inlier_residual=_fmt(met["mean_inlier_residual"], 6),
                        hull_area_src_frac=_fmt(met["hull_area_src_frac"], 6),
                        hull_area_tgt_frac=_fmt(met["hull_area_tgt_frac"], 6),
                        hull_area_max=_fmt(met["hull_area_max"], 6),
                        grid8_max=_fmt(met["grid8_max"], 6),
                        f_border_12=_fmt(met["f_border_12"], 6),
                        s_g_p050=_fmt(met["s_g_p050"], 6),
                        s_grid_sym=_fmt(met["s_grid_sym"], 6),
                        n_inl_g=_fmt(met["n_inl_g"], 3),
                        runtime_fwd_s=_fmt(dt, 3),
                    )
                except Exception as e:  # noqa: BLE001
                    row["status"] = "failed"
                    row["error"] = str(e)[:240]
                    row["error_kind"] = _classify_error(e)
                writer.writerow(row)
                fp.flush()
        fp.close()

    print(f"[run_arm4] DONE backbone={args.backbone} total_time={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
