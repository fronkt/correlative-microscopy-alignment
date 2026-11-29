"""Arm-3 runner: multi-matcher 6-detector benchmark, 3-way bar ablation, synthetic-bar control, and external transfer.

Each invocation runs ONE backbone (`--backbone`) so every matcher gets an isolated Python process
and clean GPU memory (zero sys.path collision between romatch, transformers, and vismatch).

Plans (`--jobs`, comma-separated; default = all 5):
  amalgamatch_kept   : all 187 AmalgaMatch pairs, raw (3C benchmark + 3A kept + 3B clean)
  amalgamatch_crop   : 67 overlay (overlay_crop) + 20 sham (sham_crop)
  amalgamatch_inpaint: 67 overlay (overlay_inpaint) + 20 sham (sham_inpaint), exact (H, W) preserved
  amalgamatch_synth  : 28 bar-free non-TEM pairs x {synth_bar, synth_bar_crop} (3B causal control)
  external_kept      : all 58 external pairs (55 Arm-2 primary + 3 Aanes NTNU EBSD-BSE) (3D)

Resumable key: (dataset, pair_id, backbone, treatment).
Saves compressed inlier coordinates per forward run into `--npz-dir` for figure overlays.

Local CPU smoke test:
  PYTHONPATH=src python scripts/run_arm3.py --backbone sift --device cpu --limit 2 \\
      --amalgamatch-root C:/Users/frank/Documents/correlative-microscopy-alignment/data/AmalgaMatch \\
      --external-root D:/correlative-microscopy/arm3_external \\
      --out D:/correlative-microscopy/arm3_smoke/sift.csv \\
      --npz-dir D:/correlative-microscopy/arm3_smoke/npz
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
    cycle_consistency,
    equivariance_rot90,
    extract_single_pass_detectors,
    rotate_90_cw,
)
from cma.estimators import fit_transform  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import (  # noqa: E402
    analyze,
    crop_overlay,
    inject_synthetic_bar,
    inpaint_overlay,
    overlay_rule,
    read_gray_u8,
    sham_rule,
    uncrop_homography,
)
from cma.triage import pair_seed, project, seed_everything  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

FIELDS = [
    "dataset", "pair_id", "scene", "group", "subclass", "cluster", "backbone", "treatment",
    "h_s", "w_s", "h_t", "w_t", "h_s_eff", "w_s_eff", "h_t_eff", "w_t_eff",
    "n_gt", "crop_side", "rows_src", "rows_tgt", "n_gt_in_band",
    "n_matches", "n_inliers", "family", "H", "mu_ed", "med_ed", "mu_ed_pct_diag",
    "s1", "mean_conf_all", "mean_conf_inliers", "median_conf_inliers",
    "mean_inlier_residual", "mean_inlier_residual_norm", "bic", "neg_bic_per_inlier",
    "hull_area_src_frac", "hull_area_tgt_frac", "hull_area_min",
    "inlier_y_iqr_src", "inlier_y_iqr_tgt", "inlier_x_iqr_tgt",
    "bottom_inlier_frac", "border_inlier_frac", "max_single_edge_frac",
    "s1_spatial", "s1_border_guard",
    "frame_lock_err_px", "frame_lock_err_diag", "identity_lock_err_px",
    "rev_status", "rev_n_matches", "rev_n_inliers", "cycle_err_px", "cycle_err_diag",
    "rot_status", "rot_n_matches", "rot_n_inliers", "equiv_err_px", "equiv_err_diag",
    "runtime_fwd_s", "runtime_rev_s", "runtime_rot_s",
    "status", "error", "error_kind", "git_commit",
]

ALL_JOBS = (
    "amalgamatch_kept",
    "amalgamatch_crop",
    "amalgamatch_inpaint",
    "amalgamatch_synth",
    "external_kept",
)


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def read_pairs(path: Path) -> list[str]:
    return [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]


def row_key(r: dict) -> tuple[str, str, str, str]:
    return (r["dataset"], r["pair_id"], r["backbone"], r["treatment"])


def _fmt(v: float | int | str | None, nd: int = 6) -> str:
    if v is None:
        return ""
    if isinstance(v, (int, np.integer)):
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
    return np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)


_ANALYSIS_CACHE: dict[str, dict] = {}


def cached_analyze(path: Path) -> dict:
    k = str(path)
    if k not in _ANALYSIS_CACHE:
        _ANALYSIS_CACHE[k] = analyze(read_gray_u8(path))
    return _ANALYSIS_CACHE[k]


def _fit_one_pass(matcher, img_a: np.ndarray, img_b: np.ndarray, seed: int):
    """Run matcher.match(img_a, img_b) + MAGSAC++ fit (b -> a). Returns (corr, est, runtime_s)."""
    seed_everything(seed)
    t0 = time.perf_counter()
    corr = matcher.match(img_a, img_b)
    if len(corr) < 4:
        raise RuntimeError(f"only {len(corr)} correspondences")
    est = fit_transform(
        src_xy=corr.b_xy, dst_xy=corr.a_xy, family="auto", ransac_threshold_px=RANSAC_PX
    )
    dt = time.perf_counter() - t0
    return corr, est, dt


def _save_inliers_npz(
    npz_dir: Path | None,
    backbone: str,
    dataset: str,
    pair_id: str,
    treatment: str,
    corr,
    est,
    max_save: int = 2000,
) -> None:
    if npz_dir is None or est.n_inliers <= 0:
        return
    slug = pair_id.replace("#", "_").replace("/", "_")
    out_p = npz_dir / backbone / f"{dataset}__{slug}__{treatment}.npz"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mask = np.asarray(est.inliers, dtype=bool)
    src_xy = corr.a_xy[mask]
    tgt_xy = corr.b_xy[mask]
    conf = corr.confidence[mask]
    if len(src_xy) > max_save:
        idx = np.random.default_rng(0).choice(len(src_xy), max_save, replace=False)
        src_xy, tgt_xy, conf = src_xy[idx], tgt_xy[idx], conf[idx]
    np.savez_compressed(
        out_p,
        src_xy=src_xy.astype(np.float32),
        tgt_xy=tgt_xy.astype(np.float32),
        conf=conf.astype(np.float32),
    )


def prepare_images(pair, rec, treatment: str):
    """Return (src_eff, tgt_eff, rule_for_uncrop, crop_side, rows_src, rows_tgt, n_gt_in_band)."""
    src, tgt = pair.source, pair.target
    hs, ht = src.shape[0], tgt.shape[0]

    if treatment == "kept":
        return src, tgt, None, "", 0, 0, 0

    if treatment in ("overlay_crop", "overlay_inpaint"):
        a_s, a_t = cached_analyze(rec.source_path), cached_analyze(rec.target_path)
        rule = overlay_rule(a_s, a_t)
        if rule is None:
            raise RuntimeError(f"{treatment} requested but overlay_rule returned None")
        in_s = (
            (pair.gt.src_xy[:, 1] >= hs - rule.rows_src)
            if rule.side == "bottom"
            else (pair.gt.src_xy[:, 1] < rule.rows_src)
        )
        in_t = (
            (pair.gt.tgt_xy[:, 1] >= ht - rule.rows_tgt)
            if rule.side == "bottom"
            else (pair.gt.tgt_xy[:, 1] < rule.rows_tgt)
        )
        n_band = int((in_s | in_t).sum())
        if treatment == "overlay_crop":
            sc, tc = crop_overlay(src, tgt, rule)
            return sc, tc, rule, rule.side, rule.rows_src, rule.rows_tgt, n_band
        si, ti = inpaint_overlay(src, tgt, rule, seed=pair_seed(0, rec.pair_id))
        return si, ti, None, rule.side, rule.rows_src, rule.rows_tgt, n_band

    if treatment in ("sham_crop", "sham_inpaint"):
        rule = sham_rule(src.shape[:2], tgt.shape[:2])
        in_s = pair.gt.src_xy[:, 1] >= hs - rule.rows_src
        in_t = pair.gt.tgt_xy[:, 1] >= ht - rule.rows_tgt
        n_band = int((in_s | in_t).sum())
        if treatment == "sham_crop":
            sc, tc = crop_overlay(src, tgt, rule)
            return sc, tc, rule, rule.side, rule.rows_src, rule.rows_tgt, n_band
        si, ti = inpaint_overlay(src, tgt, rule, seed=pair_seed(0, rec.pair_id))
        return si, ti, None, rule.side, rule.rows_src, rule.rows_tgt, n_band

    if treatment in ("synth_bar", "synth_bar_crop"):
        sb, bh_s = inject_synthetic_bar(src)
        tb, bh_t = inject_synthetic_bar(tgt)
        if treatment == "synth_bar":
            return sb, tb, None, "bottom", bh_s, bh_t, 0
        # Automated end-to-end detection + cropping on the synthetic-bar pair
        rsyn = overlay_rule(analyze(_to_gray_u8(sb)), analyze(_to_gray_u8(tb)))
        if rsyn is None:
            raise RuntimeError("synth_bar_crop: frozen overlay_rule failed to detect synthetic bar")
        sc, tc = crop_overlay(sb, tb, rsyn)
        # Bottom crop leaves original coordinates untouched (top crop would shift via uncrop_homography)
        return sc, tc, rsyn, rsyn.side, rsyn.rows_src, rsyn.rows_tgt, 0

    raise ValueError(f"unknown treatment: {treatment}")


def run_entry(
    dataset: str,
    pair,
    rec,
    matcher,
    backbone: str,
    treatment: str,
    commit: str,
    npz_dir: Path | None,
) -> dict:
    h_s, w_s = pair.source.shape[:2]
    h_t, w_t = pair.target.shape[:2]
    scene = rec.pair_id.split("#")[0]
    cluster = getattr(rec, "cluster", scene)
    row = {k: "" for k in FIELDS}
    row.update(
        dataset=dataset,
        pair_id=rec.pair_id,
        scene=scene,
        group=rec.group,
        subclass=rec.subclass,
        cluster=cluster,
        backbone=backbone,
        treatment=treatment,
        h_s=h_s,
        w_s=w_s,
        h_t=h_t,
        w_t=w_t,
        n_gt=len(pair.gt),
        status="ok",
        error="",
        error_kind="",
        git_commit=commit,
    )

    src_eff, tgt_eff, uncrop_rule, crop_side, rows_src, rows_tgt, n_band = prepare_images(
        pair, rec, treatment
    )
    h_se, w_se = src_eff.shape[:2]
    h_te, w_te = tgt_eff.shape[:2]
    row.update(
        h_s_eff=h_se,
        w_s_eff=w_se,
        h_t_eff=h_te,
        w_t_eff=w_te,
        crop_side=crop_side,
        rows_src=rows_src,
        rows_tgt=rows_tgt,
        n_gt_in_band=n_band,
    )

    # 1. Forward pass (source, target) -> H_eff (target_eff -> source_eff)
    fwd_seed = pair_seed(0, f"{dataset}|{rec.pair_id}|{treatment}|fwd")
    corr_f, est_f, dt_fwd = _fit_one_pass(matcher, src_eff, tgt_eff, fwd_seed)
    H_eff = est_f.as_3x3()
    H_orig = uncrop_homography(H_eff, uncrop_rule)
    _save_inliers_npz(npz_dir, backbone, dataset, rec.pair_id, treatment, corr_f, est_f)

    # Evaluate against ALL ground-truth points in original coordinates
    m = registration_metrics(project(H_orig, pair.gt.tgt_xy), pair.gt.src_xy)
    diag_s = math.hypot(h_s, w_s)
    row.update(
        n_matches=len(corr_f),
        n_inliers=est_f.n_inliers,
        family=est_f.family,
        H=json.dumps([float(v) for v in H_orig.ravel()]),
        mu_ed=_fmt(m.mu_err, 3),
        med_ed=_fmt(m.med_err, 3),
        mu_ed_pct_diag=_fmt(100.0 * m.mu_err / diag_s, 4),
        runtime_fwd_s=_fmt(dt_fwd, 2),
    )

    # Single-pass detectors (D1, D2, D3, D6) + frame-lock in the effective image frame
    sp_feats = extract_single_pass_detectors(corr_f, est_f, h_se, w_se, h_te, w_te)
    for k, v in sp_feats.items():
        row[k] = _fmt(v, 6)

    # 2. Reverse pass (target_eff, source_eff) -> H_st (source_eff -> target_eff) for D4 cycle consistency
    rev_seed = pair_seed(1, f"{dataset}|{rec.pair_id}|{treatment}|rev")
    try:
        corr_r, est_r, dt_rev = _fit_one_pass(matcher, tgt_eff, src_eff, rev_seed)
        H_st = est_r.as_3x3()
        c_px, c_diag = cycle_consistency(H_eff, H_st, h_te, w_te)
        row.update(
            rev_status="ok",
            rev_n_matches=len(corr_r),
            rev_n_inliers=est_r.n_inliers,
            cycle_err_px=_fmt(c_px, 4),
            cycle_err_diag=_fmt(c_diag, 6),
            runtime_rev_s=_fmt(dt_rev, 2),
        )
    except Exception as e:  # noqa: BLE001
        row.update(
            rev_status=f"failed:{_classify_error(e)}",
            rev_n_matches=0,
            rev_n_inliers=0,
            cycle_err_px="inf",
            cycle_err_diag="inf",
            runtime_rev_s="0.00",
        )

    # 3. Exact 90-deg CW rotation pass (source_eff, rot90(target_eff)) for D5 Tian-2025 equivariance
    rot_seed = pair_seed(2, f"{dataset}|{rec.pair_id}|{treatment}|rot90")
    try:
        tgt_rot = rotate_90_cw(tgt_eff)
        corr_q, est_q, dt_rot = _fit_one_pass(matcher, src_eff, tgt_rot, rot_seed)
        H_rot = est_q.as_3x3()
        e_px, e_diag = equivariance_rot90(H_eff, H_rot, h_se, w_se, h_te, w_te)
        row.update(
            rot_status="ok",
            rot_n_matches=len(corr_q),
            rot_n_inliers=est_q.n_inliers,
            equiv_err_px=_fmt(e_px, 4),
            equiv_err_diag=_fmt(e_diag, 6),
            runtime_rot_s=_fmt(dt_rot, 2),
        )
    except Exception as e:  # noqa: BLE001
        row.update(
            rot_status=f"failed:{_classify_error(e)}",
            rot_n_matches=0,
            rot_n_inliers=0,
            equiv_err_px="inf",
            equiv_err_diag="inf",
            runtime_rot_s="0.00",
        )

    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, help="single matcher name (one process per matcher)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amalgamatch-root", default="data/AmalgaMatch")
    ap.add_argument("--external-root", default=r"D:\correlative-microscopy\arm3_external")
    ap.add_argument("--jobs", default=",".join(ALL_JOBS))
    ap.add_argument("--out", required=True, help="output CSV path (resumable)")
    ap.add_argument("--npz-dir", default="", help="optional dir to store compressed inlier coords")
    ap.add_argument("--limit", type=int, default=0, help="cap pairs per job (CPU/GPU smoke)")
    args = ap.parse_args()

    jobs = [j.strip() for j in args.jobs.split(",") if j.strip()]
    for j in jobs:
        if j not in ALL_JOBS:
            ap.error(f"unknown job {j!r}; valid: {ALL_JOBS}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    npz_dir = Path(args.npz_dir) if args.npz_dir else None

    done: set[tuple[str, str, str, str]] = set()
    if out_path.exists():
        with out_path.open(newline="", encoding="utf-8") as f:
            done = {row_key(r) for r in csv.DictReader(f)}
    write_header = not out_path.exists()
    commit = git_commit()

    # Load pair lists
    overlay_pids = read_pairs(ROOT / "results/arm1/pairs_overlay.txt")
    sham_pids = read_pairs(ROOT / "results/arm1/pairs_sham.txt")
    synth_pids = read_pairs(ROOT / "results/arm3/pairs_synth_bar.txt")

    need_am = any(j.startswith("amalgamatch_") for j in jobs)
    need_ext = "external_kept" in jobs

    am_loader = AmalgaMatchLoader(args.amalgamatch_root) if need_am else None
    am_recs = {r.pair_id: r for r in am_loader.records} if am_loader else {}
    ext_loader = MaterialsPoolLoader(args.external_root) if need_ext else None
    ext_recs = {r.pair_id: r for r in ext_loader.records} if ext_loader else {}

    # Build ordered work queue: (dataset, pid, treatment)
    queue: list[tuple[str, str, str]] = []
    lim = args.limit if args.limit > 0 else None
    if "amalgamatch_kept" in jobs:
        pids = [r.pair_id for r in am_loader.records][:lim]
        queue += [("amalgamatch", pid, "kept") for pid in pids]
    if "amalgamatch_crop" in jobs:
        queue += [("amalgamatch", pid, "overlay_crop") for pid in overlay_pids[:lim]]
        queue += [("amalgamatch", pid, "sham_crop") for pid in sham_pids[:lim]]
    if "amalgamatch_inpaint" in jobs:
        queue += [("amalgamatch", pid, "overlay_inpaint") for pid in overlay_pids[:lim]]
        queue += [("amalgamatch", pid, "sham_inpaint") for pid in sham_pids[:lim]]
    if "amalgamatch_synth" in jobs:
        for pid in synth_pids[:lim]:
            queue.append(("amalgamatch", pid, "synth_bar"))
            queue.append(("amalgamatch", pid, "synth_bar_crop"))
    if "external_kept" in jobs:
        pids = [r.pair_id for r in ext_loader.records][:lim]
        queue += [("external", pid, "kept") for pid in pids]

    todo = [item for item in queue if (item[0], item[1], args.backbone, item[2]) not in done]
    print(
        f"[run_arm3] backbone={args.backbone} device={args.device} "
        f"queue={len(queue)} already_done={len(queue) - len(todo)} todo={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[run_arm3] nothing left to run.", flush=True)
        return

    matcher = make_matcher(args.backbone, args.device)
    t_start = time.perf_counter()

    # Cache last loaded pair to avoid re-reading huge TIFFs across treatments of the same pair
    last_loaded: tuple[str, str, object] | None = None

    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
            f.flush()

        for idx, (dataset, pid, treatment) in enumerate(todo, 1):
            loader = am_loader if dataset == "amalgamatch" else ext_loader
            rec = am_recs[pid] if dataset == "amalgamatch" else ext_recs[pid]
            if last_loaded is not None and last_loaded[0] == dataset and last_loaded[1] == pid:
                pair = last_loaded[2]
            else:
                pair = loader.load_pair(rec)
                last_loaded = (dataset, pid, pair)

            try:
                row = run_entry(dataset, pair, rec, matcher, args.backbone, treatment, commit, npz_dir)
            except Exception as e:  # noqa: BLE001
                kind = _classify_error(e)
                if kind == "infrastructure":
                    traceback.print_exc()
                scene = pid.split("#")[0]
                row = {k: "" for k in FIELDS}
                row.update(
                    dataset=dataset,
                    pair_id=pid,
                    scene=scene,
                    group=rec.group,
                    subclass=rec.subclass,
                    cluster=getattr(rec, "cluster", scene),
                    backbone=args.backbone,
                    treatment=treatment,
                    h_s=pair.source.shape[0],
                    w_s=pair.source.shape[1],
                    h_t=pair.target.shape[0],
                    w_t=pair.target.shape[1],
                    n_gt=len(pair.gt),
                    status="failed",
                    error=str(e)[:240],
                    error_kind=kind,
                    git_commit=commit,
                )
            writer.writerow(row)
            f.flush()
            elapsed = time.perf_counter() - t_start
            print(
                f"[{idx}/{len(todo)}|{elapsed:6.1f}s] {args.backbone} | {dataset}:{treatment} | {pid}: "
                f"{row['status']} ed={row.get('mu_ed','')} s1={row.get('s1','')[:5]} "
                f"bord={row.get('border_inlier_frac','')[:4]} cyc={row.get('cycle_err_px','')[:6]} "
                f"eq={row.get('equiv_err_px','')[:6]}",
                flush=True,
            )

    print(f"[run_arm3] DONE backbone={args.backbone} in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
