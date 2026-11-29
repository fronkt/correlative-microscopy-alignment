"""Confirmatory Arm-3 analysis strictly following prereg/arm3_immi_qc.md.

Reads results/arm3/arm3_<backbone>.csv (6 backbones, 475 rows each = 2,850 rows) and writes:
  - results/arm3/arm3_summary.json
  - results/arm3/arm3_report.md

Written and committed BEFORE any Arm-3 GPU execution so every statistical test, bootstrap seed,
Holm adjustment, and subset definition is frozen in advance.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from cma.detectors import logo_selective_eval, select_rc_threshold
from cma.triage import auroc, aurc, ci95, cluster_bootstrap, mcnemar_exact, youden_cutoff

ROOT = Path(__file__).resolve().parents[1]
BACKBONES = ["ma_roma", "matchanything", "romav2", "minima_roma", "minima_loftr", "minima_sp_lg"]
NEW_BACKBONES = ["matchanything", "romav2", "minima_roma", "minima_loftr", "minima_sp_lg"]
ARM2_S1_CUT = 0.1711
BOOT_B = 10_000
BOOT_SEED = 20261129


def _f(v: str | None, default: float = float("nan")) -> float:
    if v is None or v == "":
        return default
    try:
        return float(v)
    except ValueError:
        return default


def read_pairs(path: Path) -> list[str]:
    return [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]


def load_arm3_rows(res_dir: Path, backbones: list[str]) -> tuple[dict[tuple, dict], dict]:
    """Load per-backbone CSVs, keeping the last row per (dataset, pair_id, backbone, treatment)."""
    by_key: dict[tuple, dict] = {}
    audit: dict[str, dict] = {}
    for bb in backbones:
        p = res_dir / f"arm3_{bb}.csv"
        if not p.is_file():
            continue
        raw_rows = list(csv.DictReader(p.open(newline="", encoding="utf-8")))
        dedup = {}
        for r in raw_rows:
            k = (r["dataset"], r["pair_id"], r["backbone"], r["treatment"])
            dedup[k] = r
        by_key.update(dedup)
        n_ok = sum(1 for r in dedup.values() if r["status"] == "ok")
        n_infra = sum(1 for r in dedup.values() if r.get("error_kind") == "infrastructure")
        n_insuff = sum(1 for r in dedup.values() if r.get("error_kind") == "matcher_insufficient")
        audit[bb] = dict(
            file=str(p),
            raw_rows=len(raw_rows),
            unique_rows=len(dedup),
            duplicates=len(raw_rows) - len(dedup),
            n_ok=n_ok,
            n_failed=len(dedup) - n_ok,
            n_infra=n_infra,
            n_matcher_insufficient=n_insuff,
        )
    return by_key, audit


def is_success(r: dict, thresh: str = "20px") -> bool:
    if r is None or r.get("status") != "ok":
        return False
    if thresh == "20px":
        return _f(r.get("mu_ed"), float("inf")) <= 20.0
    if thresh == "1pct":
        return _f(r.get("mu_ed_pct_diag"), float("inf")) <= 1.0
    raise ValueError(thresh)


def is_frame_lock(r: dict, gt_frame_err_px: float | None = None) -> bool:
    """Frame-boundary shortcut lock: frame_lock_err_px < 20 AND mu_ed > 20 AND (GT frame err > 40)."""
    if r is None or r.get("status") != "ok":
        return False
    fl = _f(r.get("frame_lock_err_px"), float("inf"))
    ed = _f(r.get("mu_ed"), float("inf"))
    if gt_frame_err_px is not None and gt_frame_err_px <= 40.0:
        return False
    return fl < 20.0 and ed > 20.0


def mcnemar_one_sided(a: list[bool], b: list[bool], expect: str = "b_higher") -> dict:
    """Exact paired McNemar test between binary outcomes a (baseline) and b (treatment)."""
    assert len(a) == len(b)
    n_a1_b0 = sum(1 for x, y in zip(a, b) if x and not y)  # dropped
    n_a0_b1 = sum(1 for x, y in zip(a, b) if (not x) and y)  # gained
    n_disc = n_a1_b0 + n_a0_b1
    k_pred = n_a0_b1 if expect == "b_higher" else n_a1_b0
    if n_disc == 0:
        p_one = 1.0
    else:
        p_one = float(binomtest(k_pred, n_disc, 0.5, alternative="greater").pvalue)
    p_two = float(mcnemar_exact(n_a1_b0, n_a0_b1))
    return dict(
        n=len(a),
        n_a=int(sum(a)),
        n_b=int(sum(b)),
        delta=int(sum(b) - sum(a)),
        a1_b0=n_a1_b0,
        a0_b1=n_a0_b1,
        p_one_sided=p_one,
        p_two_sided=p_two,
    )


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a dict of hypothesis keys -> p."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        val = min(1.0, p * (m - idx))
        running_max = max(running_max, val)
        adj[k] = float(running_max)
    return adj


def detector_score(r: dict, det: str) -> float:
    """Higher-is-better detector score; failed runs map to -inf."""
    if r is None or r.get("status") != "ok":
        return float("-inf")
    if det == "s1":
        v = _f(r.get("s1"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    if det == "mean_conf_inliers":
        v = _f(r.get("mean_conf_inliers"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    if det == "mean_conf_all":
        v = _f(r.get("mean_conf_all"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    if det == "neg_residual":
        v = _f(r.get("mean_inlier_residual"), float("inf"))
        return -v if math.isfinite(v) else float("-inf")
    if det == "neg_bic_per_inlier":
        v = _f(r.get("neg_bic_per_inlier"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    if det == "neg_cycle_diag":
        v = _f(r.get("cycle_err_diag"), float("inf"))
        return -v if math.isfinite(v) else float("-inf")
    if det == "neg_equiv_diag":
        v = _f(r.get("equiv_err_diag"), float("inf"))
        return -v if math.isfinite(v) else float("-inf")
    if det == "hull_area_tgt_frac":
        v = _f(r.get("hull_area_tgt_frac"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    if det == "one_minus_border":
        v = _f(r.get("border_inlier_frac"), float("inf"))
        return (1.0 - v) if math.isfinite(v) else float("-inf")
    if det == "s1_spatial":
        v = _f(r.get("s1_spatial"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    if det == "s1_border_guard":
        v = _f(r.get("s1_border_guard"), float("-inf"))
        return v if math.isfinite(v) else float("-inf")
    raise ValueError(f"unknown detector: {det}")


DETECTORS = [
    "s1",
    "mean_conf_inliers",
    "mean_conf_all",
    "neg_residual",
    "neg_bic_per_inlier",
    "neg_cycle_diag",
    "neg_equiv_diag",
    "hull_area_tgt_frac",
    "one_minus_border",
    "s1_spatial",
    "s1_border_guard",
]


def eval_detector_set(
    rows: list[dict],
    clusters: list[str],
    thresh: str = "20px",
    min_class_for_ci: int = 5,
    B: int = BOOT_B,
) -> dict:
    y = np.array([is_success(r, thresh) for r in rows], dtype=bool)
    cl = np.asarray(clusters)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    can_ci = (n_pos >= min_class_for_ci) and (n_neg >= min_class_for_ci) and (len(set(clusters)) >= 3)

    det_out: dict[str, dict] = {}
    scores_map: dict[str, np.ndarray] = {}
    for d in DETECTORS:
        s = np.array([detector_score(r, d) for r in rows], dtype=np.float64)
        scores_map[d] = s
        auc = float(auroc(s, y))
        rc = float(aurc(s, y))
        entry = dict(auroc=auc, aurc=rc, testable_ci=can_ci)
        if can_ci and math.isfinite(auc):
            b_auc = cluster_bootstrap(lambda idx, sc=s: auroc(sc[idx], y[idx]), cl, B=B, seed=BOOT_SEED)
            b_rc = cluster_bootstrap(lambda idx, sc=s: aurc(sc[idx], y[idx]), cl, B=B, seed=BOOT_SEED + 1)
            entry["auroc_ci95"] = list(ci95(b_auc)) if len(b_auc) >= 100 else [float("nan"), float("nan")]
            entry["aurc_ci95"] = list(ci95(b_rc)) if len(b_rc) >= 100 else [float("nan"), float("nan")]
        det_out[d] = entry

    # Paired bootstrap differences vs S1
    paired_vs_s1: dict[str, dict] = {}
    s_base = scores_map["s1"]
    for comp in ("s1_border_guard", "s1_spatial", "mean_conf_inliers", "neg_residual", "neg_cycle_diag", "neg_equiv_diag"):
        s_c = scores_map[comp]
        d_auc = float(det_out[comp]["auroc"] - det_out["s1"]["auroc"])
        d_rc = float(det_out[comp]["aurc"] - det_out["s1"]["aurc"])
        pe = dict(delta_auroc=d_auc, delta_aurc=d_rc)
        if can_ci and math.isfinite(d_auc):
            b_da = cluster_bootstrap(
                lambda idx, a=s_c, b=s_base: auroc(a[idx], y[idx]) - auroc(b[idx], y[idx]),
                cl, B=B, seed=BOOT_SEED + 7,
            )
            b_dr = cluster_bootstrap(
                lambda idx, a=s_c, b=s_base: aurc(a[idx], y[idx]) - aurc(b[idx], y[idx]),
                cl, B=B, seed=BOOT_SEED + 8,
            )
            pe["delta_auroc_ci95"] = list(ci95(b_da)) if len(b_da) >= 100 else [float("nan"), float("nan")]
            pe["delta_aurc_ci95"] = list(ci95(b_dr)) if len(b_dr) >= 100 else [float("nan"), float("nan")]
        paired_vs_s1[comp] = pe

    return dict(n=len(rows), n_pos=n_pos, n_neg=n_neg, sr=float(y.mean()) if len(y) else 0.0, detectors=det_out, paired_vs_s1=paired_vs_s1)


def compute_gt_frame_err_amalgamatch(by_key: dict) -> dict[str, float]:
    """Infer GT frame error > 40 px directly from stored CJSJ/Arm-1 GT homographies if available,
    or return {} (on overlay STEM pairs & 3B synth pairs, GT frame err > 40 px is pre-verified
    except for the few pairs explicitly noted in prereg)."""
    out: dict[str, float] = {}
    gt_csv = ROOT / "results/triage/candidates.csv"
    if not gt_csv.is_file():
        return out
    for r in csv.DictReader(gt_csv.open(newline="", encoding="utf-8")):
        if r["pool"] == "gt" and r["mode"] == "homography" and r["status"] == "ok" and r["H"]:
            H = np.array(json.loads(r["H"]), dtype=np.float64).reshape(3, 3)
            hs, ws = int(float(r["h_s"])), int(float(r["w_s"]))
            ht, wt = int(float(r["h_t"])), int(float(r["w_t"]))
            xs, ys = np.meshgrid(np.linspace(0, wt - 1, 5), np.linspace(0, ht - 1, 5))
            pts = np.column_stack([xs.ravel(), ys.ravel()])
            p_gt = (np.hstack([pts, np.ones((len(pts), 1))]) @ H.T)
            p_gt = p_gt[:, :2] / p_gt[:, 2:3]
            p_fr = np.column_stack([pts[:, 0] * (ws / wt), pts[:, 1] * (hs / ht)])
            out[r["pair_id"]] = float(np.linalg.norm(p_gt - p_fr, axis=1).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res-dir", default=str(ROOT / "results/arm3"))
    ap.add_argument("--backbones", default=",".join(BACKBONES))
    ap.add_argument("--boot-b", type=int, default=BOOT_B)
    args = ap.parse_args()

    res_dir = Path(args.res_dir)
    backbones = [b.strip() for b in args.backbones.split(",") if b.strip()]
    by_key, audit = load_arm3_rows(res_dir, backbones)
    active_bbs = [b for b in backbones if b in audit]
    if not active_bbs:
        raise SystemExit(f"No arm3_<backbone>.csv files found in {res_dir}")

    overlay_pids = read_pairs(ROOT / "results/arm1/pairs_overlay.txt")
    sham_pids = read_pairs(ROOT / "results/arm1/pairs_sham.txt")
    synth_pids = read_pairs(ROOT / "results/arm3/pairs_synth_bar.txt")
    gt_ferr = compute_gt_frame_err_amalgamatch(by_key)

    # Collect all 187 AmalgaMatch pair_ids and 58 External pair_ids from the first active backbone
    bb0 = active_bbs[0]
    am_pids = sorted({k[1] for k in by_key if k[0] == "amalgamatch" and k[2] == bb0 and k[3] == "kept"})
    ext_pids = sorted({k[1] for k in by_key if k[0] == "external" and k[2] == bb0 and k[3] == "kept"})
    ext55_pids = [p for p in ext_pids if not p.startswith("anes_")]
    ext17_cm_pids = [p for p in ext_pids if not p.startswith("NIST_")]
    ext41_nist_pids = [p for p in ext_pids if p.startswith("NIST_")]

    summary: dict = dict(
        audit=audit,
        counts=dict(
            amalgamatch=len(am_pids),
            overlay=len(overlay_pids),
            sham=len(sham_pids),
            synth_bar=len(synth_pids),
            external_58=len(ext_pids),
            external_55=len(ext55_pids),
            external_crossmodal_17=len(ext17_cm_pids),
            external_nist_41=len(ext41_nist_pids),
        ),
    )

    # ------------------------------------------------------------------ 3A: Overlay 3-way ablation + sham
    sec3a: dict = dict(per_backbone={}, pooled_all6={}, pooled_new5={}, sham={})
    pool_locks_k, pool_locks_c, pool_locks_i = [], [], []
    pool_sr_k, pool_sr_c, pool_sr_i = [], [], []
    pool_fa_k, pool_fa_c, pool_fa_i = [], [], []
    new5_locks_k, new5_locks_c, new5_locks_i = [], [], []
    p_lock_c, p_lock_i, p_sr_c, p_sr_i, p_fa_c, p_fa_i = {}, {}, {}, {}, {}, {}

    for bb in active_bbs:
        rk = [by_key.get(("amalgamatch", p, bb, "kept")) for p in overlay_pids]
        rc = [by_key.get(("amalgamatch", p, bb, "overlay_crop")) for p in overlay_pids]
        ri = [by_key.get(("amalgamatch", p, bb, "overlay_inpaint")) for p in overlay_pids]

        lk = [is_frame_lock(r, gt_ferr.get(p)) for r, p in zip(rk, overlay_pids)]
        lc = [is_frame_lock(r, gt_ferr.get(p)) for r, p in zip(rc, overlay_pids)]
        li = [is_frame_lock(r, gt_ferr.get(p)) for r, p in zip(ri, overlay_pids)]

        sk = [is_success(r, "20px") for r in rk]
        sc = [is_success(r, "20px") for r in rc]
        si = [is_success(r, "20px") for r in ri]

        fak = [(not s) and (detector_score(r, "s1") >= ARM2_S1_CUT) for r, s in zip(rk, sk)]
        fac = [(not s) and (detector_score(r, "s1") >= ARM2_S1_CUT) for r, s in zip(rc, sc)]
        fai = [(not s) and (detector_score(r, "s1") >= ARM2_S1_CUT) for r, s in zip(ri, si)]
        fabg = [(not s) and (detector_score(r, "s1_border_guard") >= ARM2_S1_CUT) for r, s in zip(rk, sk)]

        m_lc = mcnemar_one_sided(lk, lc, expect="b_lower")
        m_li = mcnemar_one_sided(lk, li, expect="b_lower")
        m_sc = mcnemar_one_sided(sk, sc, expect="b_higher")
        m_si = mcnemar_one_sided(sk, si, expect="b_higher")
        m_fc = mcnemar_one_sided(fak, fac, expect="b_lower")
        m_fi = mcnemar_one_sided(fak, fai, expect="b_lower")

        p_lock_c[bb], p_lock_i[bb] = m_lc["p_one_sided"], m_li["p_one_sided"]
        p_sr_c[bb], p_sr_i[bb] = m_sc["p_one_sided"], m_si["p_one_sided"]
        p_fa_c[bb], p_fa_i[bb] = m_fc["p_one_sided"], m_fi["p_one_sided"]

        sec3a["per_backbone"][bb] = dict(
            locks=dict(kept=sum(lk), crop=sum(lc), inpaint=sum(li), crop_vs_kept=m_lc, inpaint_vs_kept=m_li),
            sr20=dict(kept=sum(sk), crop=sum(sc), inpaint=sum(si), crop_vs_kept=m_sc, inpaint_vs_kept=m_si),
            fa_s1_01711=dict(kept=sum(fak), kept_border_guard=sum(fabg), crop=sum(fac), inpaint=sum(fai),
                             crop_vs_kept=m_fc, inpaint_vs_kept=m_fi),
        )
        pool_locks_k += lk; pool_locks_c += lc; pool_locks_i += li
        pool_sr_k += sk; pool_sr_c += sc; pool_sr_i += si
        pool_fa_k += fak; pool_fa_c += fac; pool_fa_i += fai
        if bb in NEW_BACKBONES:
            new5_locks_k += lk; new5_locks_c += lc; new5_locks_i += li

    sec3a["holm_p"] = dict(
        lock_crop=holm_adjust(p_lock_c),
        lock_inpaint=holm_adjust(p_lock_i),
        sr20_crop=holm_adjust(p_sr_c),
        sr20_inpaint=holm_adjust(p_sr_i),
        fa_crop=holm_adjust(p_fa_c),
        fa_inpaint=holm_adjust(p_fa_i),
    )
    sec3a["pooled_all6"] = dict(
        lock_crop=mcnemar_one_sided(pool_locks_k, pool_locks_c, "b_lower"),
        lock_inpaint=mcnemar_one_sided(pool_locks_k, pool_locks_i, "b_lower"),
        sr20_crop=mcnemar_one_sided(pool_sr_k, pool_sr_c, "b_higher"),
        sr20_inpaint=mcnemar_one_sided(pool_sr_k, pool_sr_i, "b_higher"),
        fa_crop=mcnemar_one_sided(pool_fa_k, pool_fa_c, "b_lower"),
        fa_inpaint=mcnemar_one_sided(pool_fa_k, pool_fa_i, "b_lower"),
    )
    if new5_locks_k:
        sec3a["pooled_new5"] = dict(
            lock_crop=mcnemar_one_sided(new5_locks_k, new5_locks_c, "b_lower"),
            lock_inpaint=mcnemar_one_sided(new5_locks_k, new5_locks_i, "b_lower"),
        )

    # Sham control (20 sham pairs x backbones)
    sh_k, sh_c, sh_i = [], [], []
    for bb in active_bbs:
        for p in sham_pids:
            sh_k.append(is_success(by_key.get(("amalgamatch", p, bb, "kept")), "20px"))
            sh_c.append(is_success(by_key.get(("amalgamatch", p, bb, "sham_crop")), "20px"))
            sh_i.append(is_success(by_key.get(("amalgamatch", p, bb, "sham_inpaint")), "20px"))
    mc_sc = mcnemar_one_sided(sh_k, sh_c, "b_higher")
    mc_si = mcnemar_one_sided(sh_k, sh_i, "b_higher")
    sec3a["sham"] = dict(
        n_runs=len(sh_k),
        sham_crop=dict(changed=mc_sc["a1_b0"] + mc_sc["a0_b1"], changed_frac=(mc_sc["a1_b0"] + mc_sc["a0_b1"]) / max(1, len(sh_k)), **mc_sc),
        sham_inpaint=dict(changed=mc_si["a1_b0"] + mc_si["a0_b1"], changed_frac=(mc_si["a1_b0"] + mc_si["a0_b1"]) / max(1, len(sh_k)), **mc_si),
    )
    summary["arm3A_overlay_ablation"] = sec3a

    # ------------------------------------------------------------------ 3B: Synthetic bar injection (28 non-TEM pairs)
    sec3b: dict = dict(per_backbone={}, pooled_all6={}, verifier_fooling={})
    sb_lk_cl, sb_lk_in, sb_lk_cr = [], [], []
    sb_sr_cl, sb_sr_in, sb_sr_cr = [], [], []
    p_sb_lock_inj, p_sb_sr_inj, p_sb_lock_rec, p_sb_sr_rec = {}, {}, {}, {}
    locked_rows_all, clean_succ_rows_all = [], []

    for bb in active_bbs:
        r_cl = [by_key.get(("amalgamatch", p, bb, "kept")) for p in synth_pids]
        r_in = [by_key.get(("amalgamatch", p, bb, "synth_bar")) for p in synth_pids]
        r_cr = [by_key.get(("amalgamatch", p, bb, "synth_bar_crop")) for p in synth_pids]

        lk_cl = [is_frame_lock(r, gt_ferr.get(p)) for r, p in zip(r_cl, synth_pids)]
        lk_in = [is_frame_lock(r, gt_ferr.get(p)) for r, p in zip(r_in, synth_pids)]
        lk_cr = [is_frame_lock(r, gt_ferr.get(p)) for r, p in zip(r_cr, synth_pids)]

        sr_cl = [is_success(r, "20px") for r in r_cl]
        sr_in = [is_success(r, "20px") for r in r_in]
        sr_cr = [is_success(r, "20px") for r in r_cr]

        m_li = mcnemar_one_sided(lk_cl, lk_in, "b_higher")
        m_si = mcnemar_one_sided(sr_cl, sr_in, "b_lower")
        m_lr = mcnemar_one_sided(lk_in, lk_cr, "b_lower")
        m_sr = mcnemar_one_sided(sr_in, sr_cr, "b_higher")

        p_sb_lock_inj[bb] = m_li["p_one_sided"]
        p_sb_sr_inj[bb] = m_si["p_one_sided"]
        p_sb_lock_rec[bb] = m_lr["p_one_sided"]
        p_sb_sr_rec[bb] = m_sr["p_one_sided"]

        sec3b["per_backbone"][bb] = dict(
            locks=dict(clean=sum(lk_cl), synth_bar=sum(lk_in), synth_bar_crop=sum(lk_cr),
                       inject_vs_clean=m_li, crop_vs_inject=m_lr),
            sr20=dict(clean=sum(sr_cl), synth_bar=sum(sr_in), synth_bar_crop=sum(sr_cr),
                      inject_vs_clean=m_si, crop_vs_inject=m_sr),
        )
        sb_lk_cl += lk_cl; sb_lk_in += lk_in; sb_lk_cr += lk_cr
        sb_sr_cl += sr_cl; sb_sr_in += sr_in; sb_sr_cr += sr_cr
        for r, is_lk in zip(r_in, lk_in):
            if is_lk and r is not None:
                locked_rows_all.append(r)
        for r, is_ok in zip(r_cl, sr_cl):
            if is_ok and r is not None:
                clean_succ_rows_all.append(r)

    sec3b["holm_p"] = dict(
        lock_inject=holm_adjust(p_sb_lock_inj),
        sr20_inject=holm_adjust(p_sb_sr_inj),
        lock_recover=holm_adjust(p_sb_lock_rec),
        sr20_recover=holm_adjust(p_sb_sr_rec),
    )
    sec3b["pooled_all6"] = dict(
        lock_inject=mcnemar_one_sided(sb_lk_cl, sb_lk_in, "b_higher"),
        sr20_inject=mcnemar_one_sided(sb_sr_cl, sb_sr_in, "b_lower"),
        lock_recover=mcnemar_one_sided(sb_lk_in, sb_lk_cr, "b_lower"),
        sr20_recover=mcnemar_one_sided(sb_sr_in, sb_sr_cr, "b_higher"),
    )

    def _med_iqr(rows_list: list[dict], field: str) -> dict:
        vals = np.array([_f(r.get(field)) for r in rows_list], dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            return dict(n=0, median=float("nan"), q25=float("nan"), q75=float("nan"))
        q25, med, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
        return dict(n=len(vals), median=float(med), q25=float(q25), q75=float(q75))

    fields_audit = [
        "s1", "mean_conf_inliers", "mean_inlier_residual", "cycle_err_px", "cycle_err_diag",
        "equiv_err_px", "equiv_err_diag", "hull_area_tgt_frac", "border_inlier_frac",
        "s1_spatial", "s1_border_guard",
    ]
    sec3b["verifier_fooling"] = dict(
        n_synth_locked_failures=len(locked_rows_all),
        n_clean_successes=len(clean_succ_rows_all),
        locked_s1_ge_01711=sum(1 for r in locked_rows_all if detector_score(r, "s1") >= ARM2_S1_CUT),
        locked_s1bg_ge_01711=sum(1 for r in locked_rows_all if detector_score(r, "s1_border_guard") >= ARM2_S1_CUT),
        locked_medians={f: _med_iqr(locked_rows_all, f) for f in fields_audit},
        clean_success_medians={f: _med_iqr(clean_succ_rows_all, f) for f in fields_audit},
    )
    summary["arm3B_synthetic_bar"] = sec3b

    # ------------------------------------------------------------------ 3C: 6-detector benchmark on 187 AmalgaMatch
    overlay_set = set(overlay_pids)
    sec3c: dict = {}
    am_cal_thresholds: dict[str, dict] = {}
    for bb in active_bbs:
        raw_rows = [by_key.get(("amalgamatch", p, bb, "kept")) for p in am_pids]
        crop_rows = [
            by_key.get(("amalgamatch", p, bb, "overlay_crop" if p in overlay_set else "kept"))
            for p in am_pids
        ]
        inp_rows = [
            by_key.get(("amalgamatch", p, bb, "overlay_inpaint" if p in overlay_set else "kept"))
            for p in am_pids
        ]
        scenes = [p.split("#")[0] for p in am_pids]
        groups = [r["group"] for r in raw_rows]

        ev_raw = eval_detector_set(raw_rows, scenes, thresh="20px", B=args.boot_b)
        ev_crop = eval_detector_set(crop_rows, scenes, thresh="20px", B=args.boot_b)
        ev_inp = eval_detector_set(inp_rows, scenes, thresh="20px", B=args.boot_b)

        # Runtime comparison (median fwd vs rev vs rot)
        rt_fwd = float(np.nanmedian([_f(r.get("runtime_fwd_s")) for r in crop_rows if r and r["status"] == "ok"]))
        rt_rev = float(np.nanmedian([_f(r.get("runtime_rev_s")) for r in crop_rows if r and r["status"] == "ok"]))
        rt_rot = float(np.nanmedian([_f(r.get("runtime_rot_s")) for r in crop_rows if r and r["status"] == "ok"]))

        # LOGO selective risk control on raw vs crop-mitigated AmalgaMatch
        y_raw = np.array([is_success(r, "20px") for r in raw_rows], dtype=bool)
        y_crop = np.array([is_success(r, "20px") for r in crop_rows], dtype=bool)
        s1_raw = np.array([detector_score(r, "s1") for r in raw_rows], dtype=np.float64)
        s1bg_raw = np.array([detector_score(r, "s1_border_guard") for r in raw_rows], dtype=np.float64)
        s1_crop = np.array([detector_score(r, "s1") for r in crop_rows], dtype=np.float64)
        s1bg_crop = np.array([detector_score(r, "s1_border_guard") for r in crop_rows], dtype=np.float64)

        logo = dict(
            raw_s1_ucb=logo_selective_eval(s1_raw, y_raw, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="ucb"),
            raw_s1bg_ucb=logo_selective_eval(s1bg_raw, y_raw, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="ucb"),
            crop_s1_ucb=logo_selective_eval(s1_crop, y_crop, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="ucb"),
            crop_s1bg_ucb=logo_selective_eval(s1bg_crop, y_crop, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="ucb"),
            crop_s1_emp=logo_selective_eval(s1_crop, y_crop, groups, alphas=(0.05, 0.10, 0.20), delta=0.05, mode="empirical"),
        )

        # Freeze AmalgaMatch crop-mitigated thresholds for unretuned transfer to External (3D)
        am_cal_thresholds[bb] = dict(
            youden_s1=float(youden_cutoff(s1_crop, y_crop)),
            youden_s1bg=float(youden_cutoff(s1bg_crop, y_crop)),
            ucb10_s1=select_rc_threshold(s1_crop, y_crop, alpha=0.10, delta=0.05, mode="ucb")["threshold"],
            ucb10_s1bg=select_rc_threshold(s1bg_crop, y_crop, alpha=0.10, delta=0.05, mode="ucb")["threshold"],
            emp10_s1=select_rc_threshold(s1_crop, y_crop, alpha=0.10, delta=0.05, mode="empirical")["threshold"],
        )

        sec3c[bb] = dict(
            raw_20px=ev_raw,
            crop_mitigated_20px=ev_crop,
            inpaint_mitigated_20px=ev_inp,
            runtime_median_s=dict(fwd=rt_fwd, rev=rt_rev, rot90=rt_rot),
            logo_selective=logo,
            calibrated_thresholds=am_cal_thresholds[bb],
        )
    summary["arm3C_detectors_and_logo"] = sec3c

    # ------------------------------------------------------------------ 3D: External transfer (4 views)
    views = [
        ("ext55_20px", ext55_pids, "20px"),
        ("ext55_1pct", ext55_pids, "1pct"),
        ("ext58_1pct", ext_pids, "1pct"),
        ("ext58_20px", ext_pids, "20px"),
        ("crossmodal17_1pct", ext17_cm_pids, "1pct"),
        ("crossmodal17_20px", ext17_cm_pids, "20px"),
        ("nist41_20px", ext41_nist_pids, "20px"),
    ]
    sec3d: dict = {}
    for bb in active_bbs:
        bb_out: dict = {}
        cal = am_cal_thresholds[bb]
        for vname, vpids, thresh in views:
            vrows = [by_key.get(("external", p, bb, "kept")) for p in vpids]
            vclusters = [r["cluster"] if r else p for r, p in zip(vrows, vpids)]
            ev = eval_detector_set(vrows, vclusters, thresh=thresh, B=args.boot_b)
            y = np.array([is_success(r, thresh) for r in vrows], dtype=bool)
            s1 = np.array([detector_score(r, "s1") for r in vrows], dtype=np.float64)
            s1bg = np.array([detector_score(r, "s1_border_guard") for r in vrows], dtype=np.float64)

            def _apply_cut(scores_arr: np.ndarray, cut: float) -> dict:
                acc = np.isfinite(scores_arr) & (scores_arr >= cut)
                n_acc = int(acc.sum())
                sr_acc = float(y[acc].mean()) if n_acc > 0 else float("nan")
                base = float(y.mean()) if len(y) else float("nan")
                return dict(
                    cut=float(cut),
                    n_accepted=n_acc,
                    coverage=float(n_acc / len(y)) if len(y) else 0.0,
                    accepted_sr=sr_acc,
                    base_sr=base,
                    lift_pp=float((sr_acc - base) * 100.0) if math.isfinite(sr_acc) else float("nan"),
                    n_fail_accepted=int((~y[acc]).sum()) if n_acc > 0 else 0,
                )

            ev["threshold_transfer"] = dict(
                arm2_fixed_01711=_apply_cut(s1, ARM2_S1_CUT),
                am_youden_s1=_apply_cut(s1, cal["youden_s1"]),
                am_youden_s1bg=_apply_cut(s1bg, cal["youden_s1bg"]),
                am_ucb10_s1=_apply_cut(s1, cal["ucb10_s1"]),
                am_ucb10_s1bg=_apply_cut(s1bg, cal["ucb10_s1bg"]),
            )
            bb_out[vname] = ev
        sec3d[bb] = bb_out
    summary["arm3D_external_transfer"] = sec3d

    # Save JSON
    out_json = res_dir / "arm3_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write concise human-readable markdown report
    lines = ["# Arm 3 Confirmatory Report (IMMI Quality Control Study)", ""]
    lines += ["## Row & Failure Audit", "| Backbone | Unique | OK | Failed | Matcher <4 | Infra |", "|---|---:|---:|---:|---:|---:|"]
    for bb in active_bbs:
        a = audit[bb]
        lines.append(f"| {bb} | {a['unique_rows']} | {a['n_ok']} | {a['n_failed']} | {a['n_matcher_insufficient']} | {a['n_infra']} |")

    lines += ["", "## 3A. Overlay 3-Way Ablation (67 overlay pairs)",
              "| Backbone | Locks (kept / crop / inpaint) | SR@20 (kept / crop / inpaint) | FA@0.1711 (kept / BG / crop / inpaint) | Holm p (lock crop / inpaint) |",
              "|---|---|---|---|---|"]
    for bb in active_bbs:
        d = sec3a["per_backbone"][bb]
        hp = sec3a["holm_p"]
        lines.append(
            f"| {bb} | {d['locks']['kept']} / {d['locks']['crop']} / {d['locks']['inpaint']} "
            f"| {d['sr20']['kept']} / {d['sr20']['crop']} / {d['sr20']['inpaint']} "
            f"| {d['fa_s1_01711']['kept']} / {d['fa_s1_01711']['kept_border_guard']} / {d['fa_s1_01711']['crop']} / {d['fa_s1_01711']['inpaint']} "
            f"| {hp['lock_crop'][bb]:.2e} / {hp['lock_inpaint'][bb]:.2e} |"
        )
    sh = sec3a["sham"]
    lines += [
        f"- **Sham crop ({sh['n_runs']} runs):** {sh['sham_crop']['changed']} changed ({sh['sham_crop']['changed_frac']*100:.1f}%, two-sided p={sh['sham_crop']['p_two_sided']:.3f})",
        f"- **Sham inpaint ({sh['n_runs']} runs):** {sh['sham_inpaint']['changed']} changed ({sh['sham_inpaint']['changed_frac']*100:.1f}%, two-sided p={sh['sham_inpaint']['p_two_sided']:.3f})",
    ]

    lines += ["", "## 3B. Synthetic Data-Bar Injection Control (28 non-TEM bar-free pairs)",
              "| Backbone | Locks (clean / synth / crop) | SR@20 (clean / synth / crop) | Holm p (SR drop / SR recover) |",
              "|---|---|---|---|"]
    for bb in active_bbs:
        d = sec3b["per_backbone"][bb]
        hp = sec3b["holm_p"]
        lines.append(
            f"| {bb} | {d['locks']['clean']} / {d['locks']['synth_bar']} / {d['locks']['synth_bar_crop']} "
            f"| {d['sr20']['clean']} / {d['sr20']['synth_bar']} / {d['sr20']['synth_bar_crop']} "
            f"| {hp['sr20_inject'][bb]:.2e} / {hp['sr20_recover'][bb]:.2e} |"
        )
    vf = sec3b["verifier_fooling"]
    lines += [
        f"- **Verifier fooling on synthetic-bar locked failures (n={vf['n_synth_locked_failures']}):** "
        f"FA at S1>=0.1711 = {vf['locked_s1_ge_01711']}/{vf['n_synth_locked_failures']}, "
        f"vs s1_border_guard>=0.1711 = {vf['locked_s1bg_ge_01711']}/{vf['n_synth_locked_failures']}; "
        f"median border_inlier_frac = {vf['locked_medians']['border_inlier_frac']['median']:.3f} "
        f"(vs {vf['clean_success_medians']['border_inlier_frac']['median']:.3f} on clean successes)."
    ]

    lines += ["", "## 3C. Six-Detector Benchmark on 187 AmalgaMatch Pairs (AUROC, 20 px)",
              "| Backbone | Regime | S1 | Conf | -Res | -Cycle | -Equiv90 | S1_spatial | S1_border_guard |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for bb in active_bbs:
        for reg_key, reg_lbl in (("raw_20px", "raw"), ("crop_mitigated_20px", "crop")):
            dd = sec3c[bb][reg_key]["detectors"]
            lines.append(
                f"| {bb} | {reg_lbl} | {dd['s1']['auroc']:.3f} | {dd['mean_conf_inliers']['auroc']:.3f} "
                f"| {dd['neg_residual']['auroc']:.3f} | {dd['neg_cycle_diag']['auroc']:.3f} "
                f"| {dd['neg_equiv_diag']['auroc']:.3f} | {dd['s1_spatial']['auroc']:.3f} | {dd['s1_border_guard']['auroc']:.3f} |"
            )

    lines += ["", "## 3D. External Cross-Lab Transfer (AUROC for S1 / S1_border_guard)",
              "| Backbone | Ext-55 (20px) SR / S1 AUC | Ext-58 (1%-diag) SR / S1 AUC | CrossModal-17 (1%-diag) SR / S1 AUC | NIST-41 (20px) SR / S1 AUC |",
              "|---|---|---|---|---|"]
    for bb in active_bbs:
        e55 = sec3d[bb]["ext55_20px"]
        e58 = sec3d[bb]["ext58_1pct"]
        cm17 = sec3d[bb]["crossmodal17_1pct"]
        n41 = sec3d[bb]["nist41_20px"]
        lines.append(
            f"| {bb} | {e55['n_pos']}/{e55['n']} / {e55['detectors']['s1']['auroc']:.3f} "
            f"| {e58['n_pos']}/{e58['n']} / {e58['detectors']['s1']['auroc']:.3f} "
            f"| {cm17['n_pos']}/{cm17['n']} / {cm17['detectors']['s1']['auroc']:.3f} "
            f"| {n41['n_pos']}/{n41['n']} / {n41['detectors']['s1']['auroc']:.3f} |"
        )

    out_md = res_dir / "arm3_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
