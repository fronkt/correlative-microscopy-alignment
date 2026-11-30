"""Unified v4 reanalysis integrating Studies 1-5 for the IMMI Technical Article (v4).

Computes every table, ablation, cluster-bootstrap delta-AUROC CI, strictly scene-disjoint
operating point, matched-coverage external transfer risk, planar-feasibility check,
crystallographic EBSD grain-assignment consequence, and post-freeze Arm 5 real multi-vendor
holdout, realistic asymmetric controls, NIST optical-to-BSE manual landmark validation,
and end-to-end MAGSAC++ threshold-scaling QC benchmark.

Writes: results/immi_v4_reanalysis.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist, binomtest, rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cma.detectors import clopper_pearson_ucb
from cma.overlay import MULTI_VENDOR_STYLES

RES_A3 = ROOT / "results" / "arm3"
RES_A4 = ROOT / "results" / "arm4"
RES_A5 = ROOT / "results" / "arm5"
OUT_JSON = ROOT / "results" / "immi_v4_reanalysis.json"

ALL6 = ["minima_sp_lg", "matchanything", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
ACTIVE5 = ["minima_sp_lg", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
DENSE3 = {"ma_roma", "romav2", "minima_roma"}
STYLES5 = ("velox_same", "zeiss_same", "zeiss_diff", "jeol_same", "tescan_3line")
REMEDY_VENDORS = ("velox_same", "zeiss_same", "zeiss_diff", "tescan_3line")
PRIMARY_DETS = ("s1", "n_inl", "sum_conf", "g8_max", "two_stage_n", "s_g", "n_inl_g")


def _num(s: pd.Series, default: float = np.nan) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").fillna(default).to_numpy(dtype=np.float64)


def fast_auroc(s: np.ndarray, y: np.ndarray) -> float:
    yb = np.asarray(y, dtype=bool)
    n1 = int(yb.sum())
    n0 = len(yb) - n1
    if n1 < 1 or n0 < 1:
        return float("nan")
    r = rankdata(np.asarray(s, dtype=np.float64))
    return float((r[yb].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def fast_auprc(s: np.ndarray, y: np.ndarray) -> float:
    yb = np.asarray(y, dtype=bool)
    sa = np.asarray(s, dtype=np.float64)
    n_pos = int(yb.sum())
    if n_pos < 1 or n_pos == len(yb):
        return float("nan")
    order = np.argsort(-np.where(np.isfinite(sa), sa, -1e30), kind="mergesort")
    ys = yb[order]
    so = np.where(np.isfinite(sa[order]), sa[order], -1e30)
    tp = np.cumsum(ys)
    prec = tp / np.arange(1, len(ys) + 1)
    change = np.r_[np.flatnonzero(so[:-1] != so[1:]), len(so) - 1]
    rec = tp[change] / n_pos
    pr = prec[change]
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * pr))


def fast_aurc(s: np.ndarray, y: np.ndarray) -> float:
    yb = np.asarray(y, dtype=bool)
    sa = np.asarray(s, dtype=np.float64)
    n = len(yb)
    if n == 0:
        return float("nan")
    order = np.argsort(-np.where(np.isfinite(sa), sa, -1e30), kind="mergesort")
    err = (~yb[order]).astype(np.float64)
    risks = np.cumsum(err) / np.arange(1, n + 1)
    return float(np.mean(risks))


def cp_ci95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [float("nan"), float("nan")]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def cluster_boot_rate_ci(y_acc: np.ndarray, acc_mask: np.ndarray, clusters: np.ndarray, B: int = 4000, seed: int = 11) -> dict:
    """Cluster-level bootstrap 95% CI for accepted accuracy (TP / Accepted) plus cluster count."""
    acc = np.asarray(acc_mask, dtype=bool)
    y = np.asarray(y_acc, dtype=bool)
    cl = np.asarray(clusters)
    n_acc = int(acc.sum())
    n_corr = int((acc & y).sum())
    n_cl_acc = int(len(set(cl[acc].tolist()))) if n_acc else 0
    if n_acc == 0:
        return dict(n_acc=0, n_corr=0, n_clusters=0, acc_rate=None, ci95_cluster=None, ci95_cp=None)
    pt = n_corr / n_acc
    uniq, inv = np.unique(cl[acc], return_inverse=True)
    y_sub = y[acc]
    c_sums = np.array([y_sub[inv == i].sum() for i in range(len(uniq))], dtype=float)
    c_cnts = np.array([(inv == i).sum() for i in range(len(uniq))], dtype=float)
    if len(uniq) >= 2:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(uniq), size=(B, len(uniq)))
        rates = c_sums[draws].sum(axis=1) / c_cnts[draws].sum(axis=1)
        ci_cl = [round(float(np.percentile(rates, 2.5)), 4), round(float(np.percentile(rates, 97.5)), 4)]
    else:
        ci_cl = [round(pt, 4), round(pt, 4)]
    return dict(
        n_acc=n_acc, n_corr=n_corr, n_clusters=n_cl_acc,
        acc_rate=round(pt, 4), ci95_cluster=ci_cl, ci95_cp=cp_ci95(n_corr, n_acc),
    )


def cluster_boot_auroc_multi(score_dict: dict[str, np.ndarray], y: np.ndarray, clusters: np.ndarray, ref_keys: tuple[str, ...] = ("two_stage_n", "n_inl_g"), B: int = 4000, seed: int = 42) -> tuple[dict, dict]:
    """Shared-draw cluster bootstrap for all detector AUROCs & paired deltas against ref_keys."""
    yb = np.asarray(y, dtype=bool)
    n1, n0 = int(yb.sum()), int((~yb).sum())
    det_out = {}
    delta_out = {rk: {} for rk in ref_keys}
    if n1 < 2 or n0 < 1:
        for k in score_dict:
            det_out[k] = dict(auroc=None, auprc=None, aurc=None, ci95=None, n_pos=n1, n_neg=n0)
        return det_out, delta_out

    pt_auc = {k: fast_auroc(v, yb) for k, v in score_dict.items()}
    pt_ap = {k: fast_auprc(v, yb) for k, v in score_dict.items()}
    pt_rc = {k: fast_aurc(v, yb) for k, v in score_dict.items()}

    uniq, inv = np.unique(clusters, return_inverse=True)
    idx_c = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(B, len(uniq)))

    boot_vals = {k: [] for k in score_dict}
    for b in range(B):
        ii = np.concatenate([idx_c[c] for c in draws[b]])
        yy = yb[ii]
        if yy.all() or (~yy).all():
            continue
        for k, v in score_dict.items():
            boot_vals[k].append(fast_auroc(v[ii], yy))

    for k in score_dict:
        arr = np.asarray(boot_vals[k], dtype=float)
        ci = [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)] if len(arr) >= 100 else None
        det_out[k] = dict(auroc=round(pt_auc[k], 4), auprc=round(pt_ap[k], 4), aurc=round(pt_rc[k], 4), ci95=ci, n_pos=n1, n_neg=n0)

    for rk in ref_keys:
        if rk not in boot_vals:
            continue
        ra = np.asarray(boot_vals[rk], dtype=float)
        for k in score_dict:
            if k == rk:
                continue
            diff = ra - np.asarray(boot_vals[k], dtype=float)
            ci = [round(float(np.percentile(diff, 2.5)), 4), round(float(np.percentile(diff, 97.5)), 4)] if len(diff) >= 100 else None
            delta_out[rk][k] = dict(delta=round(pt_auc[rk] - pt_auc[k], 4), ci95=ci)
    return det_out, delta_out


def cluster_paired_test(y_a: np.ndarray, y_b: np.ndarray, clusters: np.ndarray, B: int = 4000, seed: int = 7) -> dict:
    """Pair-level exact McNemar + cluster-level sign-flip/bootstrap paired difference CI."""
    a, b = np.asarray(y_a, bool), np.asarray(y_b, bool)
    kept = int((a & b).sum())
    gained = int((a & (~b)).sum())
    lost = int(((~a) & b).sum())
    p_mcn = float(binomtest(gained, gained + lost, 0.5).pvalue) if (gained + lost) > 0 else 1.0
    # Cluster-level difference bootstrap
    uniq, inv = np.unique(clusters, return_inverse=True)
    d_cl = np.array([(a[inv == i].astype(int) - b[inv == i].astype(int)).sum() for i in range(len(uniq))], dtype=float)
    n_cl = np.array([(inv == i).sum() for i in range(len(uniq))], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(B, len(uniq)))
    diff_rates = d_cl[draws].sum(axis=1) / n_cl[draws].sum(axis=1)
    # Cluster sign-flip two-sided p-value on non-zero cluster diffs
    nz = d_cl[d_cl != 0]
    if len(nz) > 0:
        obs = abs(nz.sum())
        signs = rng.choice([-1.0, 1.0], size=(B, len(nz)))
        p_cl = float(np.mean(np.abs((signs * nz[None, :]).sum(axis=1)) >= obs - 1e-12))
    else:
        p_cl = 1.0
    return dict(
        n=len(a), sr_a=int(a.sum()), sr_b=int(b.sum()), kept=kept, gained=gained, lost=lost,
        mcnemar_p=round(p_mcn, 4),
        cluster_diff_rate=round(float((a.sum() - b.sum()) / max(1, len(a))), 4),
        cluster_diff_ci95=[round(float(np.percentile(diff_rates, 2.5)), 4), round(float(np.percentile(diff_rates, 97.5)), 4)],
        cluster_signflip_p=round(p_cl, 4),
        n_discordant_clusters=int(len(nz)),
    )


def youden_cutoff(s: np.ndarray, y: np.ndarray) -> float:
    sa, yb = np.asarray(s, float), np.asarray(y, bool)
    fin = np.unique(sa[np.isfinite(sa)])
    if len(fin) == 0 or yb.sum() == 0 or (~yb).sum() == 0:
        return float("inf")
    best_j, best_t = -2.0, float(fin[-1])
    for t in fin:
        pred = np.isfinite(sa) & (sa >= t)
        j = (pred & yb).sum() / yb.sum() - (pred & (~yb)).sum() / (~yb).sum()
        if j > best_j:
            best_j, best_t = float(j), float(t)
    return best_t


def fpr_cutoff(s: np.ndarray, y: np.ndarray, max_fpr: float = 0.05) -> float:
    sa, yb = np.asarray(s, float), np.asarray(y, bool)
    fin = np.unique(sa[np.isfinite(sa)])[::-1]
    if len(fin) == 0 or (~yb).sum() == 0:
        return float("inf")
    best_t = float("inf")
    for t in fin:
        pred = np.isfinite(sa) & (sa >= t)
        if (pred & (~yb)).sum() / (~yb).sum() <= max_fpr:
            best_t = float(t)
        else:
            break
    return best_t


def _det_arrays(df: pd.DataFrame) -> dict[str, np.ndarray]:
    ok = (df["status"] == "ok").to_numpy()

    def _arr(col: str, negate: bool = False) -> np.ndarray:
        if col not in df.columns:
            return np.full(len(df), -np.inf)
        v = _num(df[col], np.nan)
        if negate:
            v = -v
        return np.where(ok & np.isfinite(v), v, -np.inf)

    s1 = _arr("s1")
    ninl = _arr("n_inliers")
    conf = _arr("mean_conf_inliers")
    sum_conf = np.where(ok & np.isfinite(ninl) & np.isfinite(conf), ninl * conf, -np.inf)
    g8 = _arr("grid8_max")
    ahull = _arr("hull_area_tgt_frac")
    fb12 = _num(df["f_border_12"], np.nan) if "f_border_12" in df.columns else np.full(len(df), np.nan)
    two_stage_n = np.where(ok & np.isfinite(ninl) & np.isfinite(fb12) & (fb12 <= 0.50), ninl, -np.inf)
    two_stage_s1 = np.where(ok & np.isfinite(s1) & np.isfinite(fb12) & (fb12 <= 0.50), s1, -np.inf)
    sg = _arr("s_g_p050")
    ninlg = _arr("n_inl_g")
    ahull_safe = np.where(np.isfinite(ahull), np.maximum(0.0, ahull), 0.0)
    s1_safe = np.where(np.isfinite(s1), s1, 0.0)
    fb12_safe = np.where(np.isfinite(fb12), fb12, 1.0)
    s_sp = np.where(ok & np.isfinite(s1) & np.isfinite(ahull), s1_safe * np.sqrt(ahull_safe), -np.inf)
    s_bg = np.where(ok & np.isfinite(s1) & np.isfinite(fb12), s1_safe * (1.0 - fb12_safe), -np.inf)
    out = dict(
        s1=s1, n_inl=ninl, conf=conf, sum_conf=sum_conf,
        neg_res=_arr("mean_inlier_residual", negate=True),
        pos_res=_arr("mean_inlier_residual", negate=False),
        a_hull=ahull, g8_max=g8, two_stage_n=two_stage_n, two_stage_s1=two_stage_s1,
        s_sp=s_sp, s_bg=s_bg, s_g=sg, n_inl_g=ninlg,
    )
    if "rot7_err_diag" in df.columns:
        r7 = _num(df["rot7_err_diag"], np.inf)
        out["neg_rot7"] = np.where(ok & (df["rot7_status"] == "ok").to_numpy() & np.isfinite(r7), -r7, -np.inf)
    if "crop90_err_diag" in df.columns:
        c9 = _num(df["crop90_err_diag"], np.inf)
        out["neg_crop90"] = np.where(ok & (df["crop90_status"] == "ok").to_numpy() & np.isfinite(c9), -c9, -np.inf)
    return out


def _get_am_raw_crop(d4a_bb: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    am_r = d4a_bb[(d4a_bb.dataset == "amalgamatch") & (d4a_bb.treatment == "raw")].set_index("pair_id")
    am_c = d4a_bb[(d4a_bb.dataset == "amalgamatch") & (d4a_bb.treatment == "exact_crop")].set_index("pair_id")
    mit = am_r.copy()
    for pid in am_c.index:
        mit.loc[pid] = am_c.loc[pid]
    return am_r, mit


def main() -> None:
    print("Running unified v4 reanalysis (Studies 1-5)...", flush=True)
    out: dict = {}

    # Planar feasibility + exact d_frame for AM 187
    pf_df = pd.read_csv(ROOT / "results" / "am_planar_feasibility.csv").set_index("pair_id")
    p156_ids = set(pf_df[pf_df["opt_le20"]].index)
    gt_frame_am = pf_df["d_frame"].to_dict()
    out["planar_feasibility"] = dict(
        n_total=len(pf_df),
        dlt_le20=int(pf_df["dlt_le20"].sum()),
        opt_le20=int(pf_df["opt_le20"].sum()),
        n_changed_vs_dlt=int((pf_df["dlt_le20"] != pf_df["opt_le20"]).sum()),
        near_identity_le40_am=pf_df[pf_df["d_frame"] <= 40.0][["group", "d_frame", "ed_opt"]].reset_index().to_dict(orient="records"),
    )

    # EBSD downstream grain-assignment curves (A16)
    ebsd_p = ROOT / "results" / "ebsd_grain_assignment_curve.json"
    if ebsd_p.exists():
        out["ebsd_grain_curves"] = json.loads(ebsd_p.read_text(encoding="utf-8"))

    # Load Study 4 CSVs
    d4a = {bb: pd.read_csv(RES_A4 / f"arm4_{bb}_4a.csv") for bb in ALL6}
    d4b = {bb: pd.read_csv(RES_A4 / f"arm4_{bb}_4b.csv") for bb in ALL6}
    d4c = {bb: pd.read_csv(RES_A4 / f"arm4_{bb}_4c.csv") for bb in ALL6}
    d4d = {bb: pd.read_csv(RES_A4 / f"arm4_{bb}_4d.csv") for bb in ("ma_roma", "minima_roma") if (RES_A4 / f"arm4_{bb}_4d.csv").exists()}

    # Build gt_frame_map for External-58 from v3 reanalysis or manifest
    man = pd.read_csv(r"C:\Users\frank\Documents\materials-bench\manifest.csv")
    gt_frame_map = dict(gt_frame_am)
    ext_ref = d4a["ma_roma"][(d4a["ma_roma"].dataset == "external") & (d4a["ma_roma"].treatment == "kept")]
    # Check exact near-identity external pairs (2 pairs known from r3_full_diagnostics)
    for _, mr in man.iterrows():
        pid = mr["pair_id"]
        if pid in set(ext_ref["pair_id"]):
            gdf = pd.read_csv(mr["gt_path"])
            src = gdf[["src_x", "src_y"]].to_numpy(float)
            tgt = gdf[["tgt_x", "tgt_y"]].to_numpy(float)
            st = np.column_stack([tgt[:, 0] * (mr["w_s"] / mr["w_t"]), tgt[:, 1] * (mr["h_s"] / mr["h_t"])])
            gt_frame_map[pid] = float(np.mean(np.linalg.norm(st - src, axis=1)))
    # NTNU pairs have large FOV scale (3500 vs 850, flipped); ensure default >40
    for pid in ext_ref["pair_id"]:
        gt_frame_map.setdefault(pid, 500.0)

    def _is_frame_lock(df: pd.DataFrame, tol_is_1pct: bool = False) -> np.ndarray:
        ok = (df["status"] == "ok").to_numpy()
        fl = _num(df["frame_lock_err_px"], np.inf)
        gtf = np.array([gt_frame_map.get(p, 500.0) for p in df["pair_id"]], dtype=float)
        if tol_is_1pct:
            bad = _num(df["mu_ed_pct_diag"], np.inf) > 1.0
        else:
            bad = _num(df["mu_ed"], np.inf) > 20.0
        return ok & bad & (fl <= 20.0) & (gtf > 40.0)

    def _is_general_banner_lock(df: pd.DataFrame, tol_is_1pct: bool = False) -> np.ndarray:
        """A22 generalized lock: failed fit whose inliers concentrate in outer 12% edge (f_border > 0.50) OR H_frame < 20px."""
        ok = (df["status"] == "ok").to_numpy()
        fb = _num(df["f_border_12"], 0.0)
        fl = _num(df["frame_lock_err_px"], np.inf)
        gtf = np.array([gt_frame_map.get(p, 500.0) for p in df["pair_id"]], dtype=float)
        bad = (_num(df["mu_ed_pct_diag"], np.inf) > 1.0) if tol_is_1pct else (_num(df["mu_ed"], np.inf) > 20.0)
        return ok & bad & (((fl <= 20.0) & (gtf > 40.0)) | (fb > 0.50))

    # 1. Exact Programmatic Evaluation Ledger (Studies 1-5)
    ledger = dict(
        baseline_rows=len(pd.read_csv(ROOT / "results/triage/candidates.csv")),
        study1_rows=len(pd.read_csv(ROOT / "results/arm1/arm1.csv")),
        study2_rows=len(pd.read_csv(ROOT / "results/arm2/candidates.csv")),
        study3_rows=sum(len(pd.read_csv(RES_A3 / f"arm3_{bb}.csv")) for bb in ALL6),
        study4_by_mod={m: sum(len(pd.read_csv(p)) for p in sorted(RES_A4.glob(f"arm4_*_{m}.csv"))) for m in ("4a", "4b", "4c", "4d")},
    )
    ledger["study4_rows"] = sum(ledger["study4_by_mod"].values())
    a5_by_mod = {}
    if (RES_A5 / "arm5a_detector_holdout.csv").exists():
        a5_by_mod["5a_images"] = len(pd.read_csv(RES_A5 / "arm5a_detector_holdout.csv"))
    for m in ("5b_real", "5b_gt", "5c", "5d", "5e"):
        files = sorted(RES_A5.glob(f"arm5_*_{m}.csv"))
        a5_by_mod[m] = sum(len(pd.read_csv(p)) for p in files)
    ledger["study5_by_mod"] = a5_by_mod
    ledger["study5_gpu_rows"] = sum(v for k, v in a5_by_mod.items() if k != "5a_images")
    out["ledger"] = ledger

    # 2. AmalgaMatch Detector Benchmark (ALL 187, FINITE-FIT, PLANAR-156, STRATIFIED RAW, DELTA-AUROC CIs)
    print("  Computing AmalgaMatch detector benchmark + cluster ΔAUROC CIs...", flush=True)
    am_bench = {}
    cal_cuts_all = {}
    cal_cuts_scene_disjoint = {}

    # Strictly scene-disjoint calibration pool for 4B
    rem_40_ids = set(d4b["ma_roma"]["pair_id"].unique())
    _, am_c_ref = _get_am_raw_crop(d4a["ma_roma"])
    am_4b_scenes = set(am_c_ref.loc[list(rem_40_ids & set(am_c_ref.index)), "scene"].unique())
    disjoint_ids = set(am_c_ref[~am_c_ref["scene"].isin(am_4b_scenes)].index)
    out["scene_disjoint_split"] = dict(
        am_total_pairs=len(am_c_ref), am_total_scenes=int(am_c_ref["scene"].nunique()),
        mv4b_am_pairs=len(rem_40_ids & set(am_c_ref.index)), mv4b_am_scenes=len(am_4b_scenes),
        disjoint_cal_pairs=len(disjoint_ids), disjoint_cal_scenes=int(am_c_ref.loc[list(disjoint_ids), "scene"].nunique()),
    )

    for bb in ALL6:
        am_r, am_c = _get_am_raw_crop(d4a[bb])
        am_bench[bb] = {}
        cal_cuts_all[bb] = {}
        cal_cuts_scene_disjoint[bb] = {}
        for cond, sub in (("raw", am_r), ("exact_crop", am_c)):
            ok = (sub["status"] == "ok").to_numpy()
            mu = _num(sub["mu_ed"], np.inf)
            y20 = ok & (mu <= 20.0)
            y1p = ok & (_num(sub["mu_ed_pct_diag"], np.inf) <= 1.0)
            cl = sub["scene"].to_numpy()
            dets = _det_arrays(sub)
            d_all, deltas_all = cluster_boot_auroc_multi(dets, y20, cl, ref_keys=("two_stage_n", "n_inl_g", "g8_max"), B=4000, seed=42)
            # Finite-fit-only AUROCs
            fin = ok
            d_fin = {k: round(fast_auroc(v[fin], y20[fin]), 4) if y20[fin].sum() >= 2 and (~y20[fin]).sum() >= 1 else None for k, v in dets.items()}
            # Planar-156 AUROCs
            pm = sub.index.isin(p156_ids)
            d_p156 = {k: round(fast_auroc(v[pm], y20[pm]), 4) if y20[pm].sum() >= 2 and (~y20[pm]).sum() >= 1 else None for k, v in dets.items()}
            # Stratified raw AUROCs (A01)
            strat = {}
            if cond == "raw":
                fl = _num(sub["frame_lock_err_px"], np.inf)
                gtf = np.array([gt_frame_map.get(p, 500.0) for p in sub.index])
                lk = ok & (mu > 20.0) & (fl <= 20.0) & (gtf > 40.0)
                ord_f = ok & (mu > 20.0) & (~lk)
                insuf = ~ok
                strat["counts"] = dict(good=int(y20.sum()), lock=int(lk.sum()), ord_fin=int(ord_f.sum()), insuf=int(insuf.sum()))
                for lbl, neg in (("vs_lock", lk), ("vs_ord_fin", ord_f), ("vs_all_fin", lk | ord_f), ("vs_all_fail", ~y20)):
                    m = y20 | neg
                    strat[lbl] = {k: round(fast_auroc(dets[k][m], y20[m]), 4) if (y20[m].sum() >= 2 and neg[m].sum() >= 1) else None for k in PRIMARY_DETS}
            am_bench[bb][cond] = dict(
                n=len(sub), n_ok=int(ok.sum()), sr20=int(y20.sum()), sr1p=int(y1p.sum()),
                detectors=d_all, deltas=deltas_all, finite_auroc=d_fin, planar156_auroc=d_p156, stratified_raw=strat,
            )
            if cond == "exact_crop":
                for tol_lbl, yt in (("20px", y20), ("1pct", y1p)):
                    cal_cuts_all[bb][tol_lbl] = {
                        "youden": {k: round(youden_cutoff(dets[k], yt), 6) for k in PRIMARY_DETS},
                        "fpr5": {k: round(fpr_cutoff(dets[k], yt, 0.05), 6) for k in PRIMARY_DETS},
                    }
                sub_dis = sub.loc[sub.index.isin(disjoint_ids)]
                ok_d = (sub_dis["status"] == "ok").to_numpy()
                y_dis = ok_d & (_num(sub_dis["mu_ed"], np.inf) <= 20.0)
                dets_d = _det_arrays(sub_dis)
                cal_cuts_scene_disjoint[bb] = {
                    "youden": {k: round(youden_cutoff(dets_d[k], y_dis), 6) for k in PRIMARY_DETS},
                    "fpr5": {k: round(fpr_cutoff(dets_d[k], y_dis, 0.05), 6) for k in PRIMARY_DETS},
                }
    out["amalgamatch_benchmark"] = am_bench
    out["cal_cuts_all"] = cal_cuts_all
    out["cal_cuts_scene_disjoint"] = cal_cuts_scene_disjoint

    # 2b. Affine vs Homography vs GRIC stratified by imaging geometry (DOMAIN #3)
    geom_strat = {}
    for bb in ACTIVE5:
        _, am_c = _get_am_raw_crop(d4a[bb])
        g_out = {}
        for gname, mask in (
            ("DislocationCharacterization_STEM", am_c["group"] == "DislocationCharacterization"),
            ("Tilted_EBSD_SameSlice_Serial", am_c["group"].isin(["SameSlice", "SerialSectioning"])),
            ("All_187", np.ones(len(am_c), bool)),
        ):
            sub = am_c[mask]
            ok = (sub["status"] == "ok").to_numpy()
            g_out[gname] = {
                "n": len(sub),
                "gric": int((ok & (_num(sub["mu_ed"], np.inf) <= 20.0)).sum()),
                "affine": int((ok & (_num(sub["mu_ed_aff"], np.inf) <= 20.0)).sum()),
                "homography": int((ok & (_num(sub["mu_ed_hom"], np.inf) <= 20.0)).sum()),
                "legacy_bic": int((ok & (_num(sub["mu_ed_legacy"], np.inf) <= 20.0)).sum()),
            }
        geom_strat[bb] = g_out
    out["geometry_model_stratification"] = geom_strat

    # 2c. 1,280 px cutoff transfer check (A21)
    res1280_transfer = {}
    for bb in ("ma_roma", "minima_roma"):
        if bb not in d4d:
            continue
        df4 = d4d[bb]
        tr_out = {}
        for tr in ("res1280_raw", "res1280_exact_crop"):
            sub = df4[df4.treatment == tr]
            if len(sub) == 0:
                continue
            ok = (sub["status"] == "ok").to_numpy()
            y20 = ok & (_num(sub["mu_ed"], np.inf) <= 20.0)
            y1p = ok & (_num(sub["mu_ed_pct_diag"], np.inf) <= 1.0)
            dets = _det_arrays(sub)
            op = {}
            for k in PRIMARY_DETS:
                cut = cal_cuts_all[bb]["20px"]["youden"][k]
                acc = np.isfinite(dets[k]) & (dets[k] >= cut)
                op[k] = dict(cut_832=cut, n_acc=int(acc.sum()), tp=int((acc & y20).sum()), fp=int((acc & (~y20)).sum()), n_pos=int(y20.sum()), n_total=len(sub))
            tr_out[tr] = op
        res1280_transfer[bb] = tr_out
    out["res1280_cutoff_transfer"] = res1280_transfer

    # 3. Study 4B Multi-Vendor Suite (ACTIVE 5 matchers, strictly scene-disjoint & pair-disjoint, Youden & FPR5%, ALL 7 detectors)
    print("  Computing Study 4B strictly scene-disjoint operating points & 24-pair transitions...", flush=True)
    mv4b_pooled = {}
    mv4b_by_style = {}
    for cal_lbl, cal_src in (("scene_disjoint_15sc", cal_cuts_scene_disjoint),):
        mv4b_pooled[cal_lbl] = {}
        for mode in ("youden", "fpr5"):
            tot = {k: dict(tp=0, fp_lock=0, fp_ord=0, acc=0, pos=0) for k in PRIMARY_DETS}
            for bb in ACTIVE5:
                mv = d4b[bb][d4b[bb].treatment.isin(STYLES5)].copy()
                ok = (mv["status"] == "ok").to_numpy()
                is_am = (mv["dataset"] == "amalgamatch").to_numpy()
                y_mv = ok & np.where(is_am, _num(mv["mu_ed"], np.inf) <= 20.0, _num(mv["mu_ed_pct_diag"], np.inf) <= 1.0)
                fl = _num(mv["frame_lock_err_px"], np.inf)
                gtf = np.array([gt_frame_map.get(p, 500.0) for p in mv["pair_id"]])
                is_lk = ok & (~y_mv) & (fl <= 20.0) & (gtf > 40.0)
                dets = _det_arrays(mv)
                for k in PRIMARY_DETS:
                    acc = np.isfinite(dets[k]) & (dets[k] >= cal_src[bb][mode][k])
                    tot[k]["tp"] += int((acc & y_mv).sum())
                    tot[k]["fp_lock"] += int((acc & is_lk).sum())
                    tot[k]["fp_ord"] += int((acc & (~y_mv) & (~is_lk)).sum())
                    tot[k]["acc"] += int(acc.sum())
                    tot[k]["pos"] += int(y_mv.sum())
            for k, d in tot.items():
                d["prec"] = round(d["tp"] / max(1, d["acc"]), 4)
                d["rec"] = round(d["tp"] / max(1, d["pos"]), 4)
                d["fp_tot"] = d["fp_lock"] + d["fp_ord"]
            mv4b_pooled[cal_lbl][mode] = tot

    # Per-style breakdown on ACTIVE 5 (200 evals/style) using strictly scene-disjoint Youden cutoffs
    for st in ("clean",) + MULTI_VENDOR_STYLES:
        row_s = dict(locks_am=0, locks_ext=0, succ=0, v1_det=0, v2_det=0, evals=0)
        ops = {k: dict(tp=0, fp_lock=0, fp_ord=0, acc=0) for k in PRIMARY_DETS}
        for bb in ACTIVE5:
            df_b = d4b[bb]
            if st == "clean":
                pids_40 = sorted(set(zip(df_b["dataset"], df_b["pair_id"])))
                df_a = d4a[bb]
                sub = pd.concat([df_a[(df_a.dataset == ds) & (df_a.pair_id == pid) & (df_a.treatment == ("raw" if ds == "amalgamatch" else "kept"))] for ds, pid in pids_40], ignore_index=True)
            else:
                sub = df_b[df_b.treatment == st].copy()
            ok = (sub["status"] == "ok").to_numpy()
            is_am = (sub["dataset"] == "amalgamatch").to_numpy()
            y_s = ok & np.where(is_am, _num(sub["mu_ed"], np.inf) <= 20.0, _num(sub["mu_ed_pct_diag"], np.inf) <= 1.0)
            fl = _num(sub["frame_lock_err_px"], np.inf)
            gtf = np.array([gt_frame_map.get(p, 500.0) for p in sub["pair_id"]])
            lk = ok & (~y_s) & (fl <= 20.0) & (gtf > 40.0)
            row_s["locks_am"] += int((lk & is_am).sum())
            row_s["locks_ext"] += int((lk & (~is_am)).sum())
            row_s["succ"] += int(y_s.sum())
            row_s["evals"] += len(sub)
            if bb == "ma_roma" and st != "clean":
                row_s["v1_det"] = int(_num(sub["v1_det"], 0).sum())
                row_s["v2_det"] = int(_num(sub["v2_det"], 0).sum())
            dets = _det_arrays(sub)
            for k in PRIMARY_DETS:
                acc = np.isfinite(dets[k]) & (dets[k] >= cal_cuts_scene_disjoint[bb]["youden"][k])
                ops[k]["tp"] += int((acc & y_s).sum())
                ops[k]["fp_lock"] += int((acc & lk).sum())
                ops[k]["fp_ord"] += int((acc & (~y_s) & (~lk)).sum())
                ops[k]["acc"] += int(acc.sum())
        row_s["locks_total"] = row_s["locks_am"] + row_s["locks_ext"]
        row_s["ops_youden_disjoint"] = ops
        mv4b_by_style[st] = row_s
    out["mv4b_pooled_active5"] = mv4b_pooled
    out["mv4b_by_style_active5"] = mv4b_by_style

    # 24-pair 4-vendor paired transitions (ACTIVE 5: 480 evals) with cluster-aware paired test
    rem_lines = [ln.strip().split("|", 1) for ln in (RES_A4 / "pairs_multivendor_remedy.txt").read_text().splitlines() if ln.strip()]
    rem_set = set(tuple(x) for x in rem_lines)
    rem_trans = {}
    for trt in ("inject", "corr_mask", "exact_crop", "exact_inpaint"):
        y_clean_all, y_trt_all, lk_all, cl_all = [], [], [], []
        for bb in ACTIVE5:
            df_b = d4b[bb]
            df_a = d4a[bb]
            for v in REMEDY_VENDORS:
                sub_inj = df_b[(df_b.treatment == v) & df_b.apply(lambda r: (r["dataset"], r["pair_id"]) in rem_set, axis=1)].set_index("pair_id")
                pids_v = list(sub_inj.index)
                # Clean reference
                cl_rows = []
                for pid in pids_v:
                    ds = sub_inj.loc[pid, "dataset"]
                    r0 = df_a[(df_a.dataset == ds) & (df_a.pair_id == pid) & (df_a.treatment == ("raw" if ds == "amalgamatch" else "kept"))].iloc[0]
                    cl_rows.append(r0)
                sub_cl = pd.DataFrame(cl_rows).set_index("pair_id")
                is_am = (sub_inj["dataset"] == "amalgamatch").to_numpy()
                y_cl = (sub_cl["status"] == "ok").to_numpy() & np.where(is_am, _num(sub_cl["mu_ed"], np.inf) <= 20.0, _num(sub_cl["mu_ed_pct_diag"], np.inf) <= 1.0)
                if trt == "inject":
                    y_t = (sub_inj["status"] == "ok").to_numpy() & np.where(is_am, _num(sub_inj["mu_ed"], np.inf) <= 20.0, _num(sub_inj["mu_ed_pct_diag"], np.inf) <= 1.0)
                    lk_t = (sub_inj["status"] == "ok").to_numpy() & (~y_t) & (_num(sub_inj["frame_lock_err_px"], np.inf) <= 20.0)
                elif trt == "corr_mask":
                    m_app = (sub_inj["mask_applied"] == 1).to_numpy()
                    m_ed = _num(sub_inj["mask_mu_ed"], np.inf)
                    diag_s = np.hypot(_num(sub_inj["h_s"]), _num(sub_inj["w_s"]))
                    y_m = np.where(is_am, m_ed <= 20.0, (100.0 * m_ed / diag_s) <= 1.0)
                    y_inj = (sub_inj["status"] == "ok").to_numpy() & np.where(is_am, _num(sub_inj["mu_ed"], np.inf) <= 20.0, _num(sub_inj["mu_ed_pct_diag"], np.inf) <= 1.0)
                    y_t = np.where(m_app, y_m, y_inj)
                    lk_t = np.where(m_app, (~y_m) & (_num(sub_inj["mask_frame_lock_px"], np.inf) <= 20.0), (sub_inj["status"] == "ok").to_numpy() & (~y_inj) & (_num(sub_inj["frame_lock_err_px"], np.inf) <= 20.0))
                else:
                    sub_r = df_b[df_b.treatment == f"{v}__{trt}"].set_index("pair_id").loc[pids_v]
                    y_t = (sub_r["status"] == "ok").to_numpy() & np.where(is_am, _num(sub_r["mu_ed"], np.inf) <= 20.0, _num(sub_r["mu_ed_pct_diag"], np.inf) <= 1.0)
                    lk_t = (sub_r["status"] == "ok").to_numpy() & (~y_t) & (_num(sub_r["frame_lock_err_px"], np.inf) <= 20.0)
                y_clean_all.append(y_cl)
                y_trt_all.append(y_t)
                lk_all.append(lk_t)
                cl_all.append(sub_inj["cluster"].fillna(sub_inj["scene"]).to_numpy())
        yc = np.concatenate(y_clean_all)
        yt = np.concatenate(y_trt_all)
        lkt = np.concatenate(lk_all)
        cls = np.concatenate(cl_all)
        res_t = cluster_paired_test(yt, yc, cls)
        res_t["locks"] = int(lkt.sum())
        rem_trans[trt] = res_t
    out["remedy_24pair_active5_transitions"] = rem_trans

    # 4. External Transfer (NIST-41 & CM-17, ALL 7 detectors, cluster CIs, cluster counts, matched-coverage risk, finite-fit base rate)
    print("  Computing External-58 cluster CIs & matched-coverage risk...", flush=True)
    ext_out = {}
    for bb in ACTIVE5:
        df_ex = d4a[bb][(d4a[bb].dataset == "external") & (d4a[bb].treatment == "kept")].copy()
        ok = (df_ex["status"] == "ok").to_numpy()
        dets = _det_arrays(df_ex)
        ext_out[bb] = {}
        for tol_lbl in ("20px", "1pct"):
            y_all = ok & (_num(df_ex["mu_ed"], np.inf) <= 20.0 if tol_lbl == "20px" else _num(df_ex["mu_ed_pct_diag"], np.inf) <= 1.0)
            ext_out[bb][tol_lbl] = {}
            for sname, smask in (("nist41", (df_ex["group"] == "SerialSection").to_numpy()), ("cm17", (df_ex["group"] != "SerialSection").to_numpy())):
                cl = df_ex["cluster"].to_numpy()[smask]
                ys = y_all[smask]
                oks = ok[smask]
                n_sub = int(smask.sum())
                entry = dict(
                    n=n_sub, n_clusters=int(len(set(cl.tolist()))),
                    n_ok=int(oks.sum()), n_pos=int(ys.sum()),
                    base_rate=round(float(ys.mean()), 4),
                    finite_base_rate=round(float(ys[oks].mean()), 4) if oks.sum() else None,
                    detectors={},
                )
                for k in PRIMARY_DETS:
                    sc = dets[k][smask]
                    auc_v = round(fast_auroc(sc, ys), 4) if (ys.sum() >= 2 and (~ys).sum() >= 1) else None
                    # Matched coverage top-50% & top-70% accepted risk
                    order = np.argsort(-np.where(np.isfinite(sc), sc, -1e30), kind="mergesort")
                    fin_n = int(np.isfinite(sc).sum())
                    k50 = min(fin_n, max(1, int(round(0.50 * n_sub))))
                    k70 = min(fin_n, max(1, int(round(0.70 * n_sub))))
                    r50 = round(float(1.0 - ys[order[:k50]].mean()), 4) if k50 > 0 else None
                    r70 = round(float(1.0 - ys[order[:k70]].mean()), 4) if k70 > 0 else None
                    # AM-calibrated Youden & FPR5% operating points
                    op_y = cluster_boot_rate_ci(ys, np.isfinite(sc) & (sc >= cal_cuts_all[bb][tol_lbl]["youden"][k]), cl)
                    op_5 = cluster_boot_rate_ci(ys, np.isfinite(sc) & (sc >= cal_cuts_all[bb][tol_lbl]["fpr5"][k]), cl)
                    entry["detectors"][k] = dict(auroc=auc_v, risk_cov50=r50, k50=k50, risk_cov70=r70, k70=k70, op_youden=op_y, op_fpr5=op_5)
                ext_out[bb][tol_lbl][sname] = entry
    out["external_v4"] = ext_out

    # 5. ARM 5A: Detector / TIFF-Header / RapidOCR Post-Freeze Holdout (N=298)
    print("  Summarizing Arm 5A–5E results...", flush=True)
    p5a = RES_A5 / "arm5a_detector_holdout.csv"
    if p5a.exists():
        df5a = pd.read_csv(p5a)
        a5a_cat = {}
        for (corp, cat), g in df5a.groupby(["corpus", "category"]):
            a5a_cat[f"{corp}__{cat}"] = dict(
                n=len(g), v1=int(g["v1_any"].sum()), v2_band=int(g["v2_band"].sum()),
                v2_any=int(g["v2_any"].sum()), hdr=int(g["hdr_flag"].sum()),
                ocr=int(g["ocr_det"].sum()),
                gated_v2_and_ocr=int((g["v2_any"].astype(bool) & g["ocr_det"].astype(bool)).sum()),
                union_v2_or_ocr=int((g["v2_any"].astype(bool) | g["ocr_det"].astype(bool)).sum()),
            )
        a5a_vend = {}
        for vend, g in df5a.groupby("vendor"):
            gt_h = pd.to_numeric(g["gt_bar_h"], errors="coerce")
            has_h = gt_h.notna() & (gt_h > 0)
            a5a_vend[vend] = dict(
                corpus=str(g["corpus"].iloc[0]), category=str(g["category"].iloc[0]), n=len(g),
                v1=int(g["v1_any"].sum()), v2_band=int(g["v2_band"].sum()), v2_any=int(g["v2_any"].sum()),
                hdr=int(g["hdr_flag"].sum()), ocr=int(g["ocr_det"].sum()),
                gated=int((g["v2_any"].astype(bool) & g["ocr_det"].astype(bool)).sum()),
                gt_h_med=round(float(gt_h[has_h].median()), 1) if has_h.any() else None,
                v2_mae=round(float((pd.to_numeric(g.loc[has_h, "v2_h"], errors="coerce") - gt_h[has_h]).abs().median()), 1) if has_h.any() else None,
                ocr_mae=round(float((pd.to_numeric(g.loc[has_h, "ocr_h"], errors="coerce") - gt_h[has_h]).abs().median()), 1) if has_h.any() else None,
            )
        out["arm5a_detector_holdout"] = dict(by_category=a5a_cat, by_vendor=a5a_vend)

    # 6. ARM 5B_REAL: 29 Genuine Unmodified Non-Velox Pairs
    f5br = {bb: RES_A5 / f"arm5_{bb}_5b_real.csv" for bb in ACTIVE5 if (RES_A5 / f"arm5_{bb}_5b_real.csv").exists()}
    if f5br:
        df5br = pd.concat([pd.read_csv(p) for p in f5br.values()], ignore_index=True)
        r5br = {}
        for (vend, trt), g in df5br.groupby(["vendor", "treatment"]):
            ok = (g["status"] == "ok").to_numpy()
            fl = _num(g["frame_lock_err_px"], np.inf)
            fb = _num(g["f_border_12"], np.nan)
            # On real non-Velox pairs without synthetic GT, border lock = (f_border > 0.50) or (frame_lock_err_px <= 20.0 & f_border > 0.30)
            b_lock = ok & (fb > 0.50)
            f_lock = ok & (fl <= 20.0)
            # Check corr_mask column on raw rows
            m_info = {}
            if trt == "raw" and "mask_applied" in g.columns:
                ma = (g["mask_applied"] == 1).to_numpy()
                mfb = _num(g["mask_f_border_12"], 0.0)
                mfl = _num(g["mask_frame_lock_px"], np.inf)
                m_info = dict(
                    mask_applied=int(ma.sum()),
                    mask_border_locks=int(np.where(ma, mfb > 0.50, b_lock).sum()),
                    mask_frame_locks=int(np.where(ma, mfl <= 20.0, f_lock).sum()),
                )
            # Two-stage & S_g OOS acceptance on raw pairs
            acc_2st = acc_s1 = 0
            for bb_i, gb in g.groupby("backbone"):
                dets_b = _det_arrays(gb)
                acc_2st += int((np.isfinite(dets_b["two_stage_n"]) & (dets_b["two_stage_n"] >= cal_cuts_all[bb_i]["20px"]["youden"]["two_stage_n"])).sum())
                acc_s1 += int((np.isfinite(dets_b["s1"]) & (dets_b["s1"] >= cal_cuts_all[bb_i]["20px"]["youden"]["s1"])).sum())
            r5br.setdefault(vend, {})[trt] = dict(
                n_evals=len(g), n_ok=int(ok.sum()),
                v2_paired_det=int(_num(g["v2_paired_det"], 0).sum()),
                border_locks_gt50=int(b_lock.sum()),
                frame_locks_le20=int(f_lock.sum()),
                both_border_and_frame=int((b_lock & f_lock).sum()),
                med_f_border=round(float(np.nanmedian(fb[ok])), 3) if ok.any() else None,
                oos_youden_acc_s1=acc_s1, oos_youden_acc_2st=acc_2st,
                **m_info,
            )
        # Also per-backbone pooled over opaque paired vendors (Zeiss_Crossbeam, Zeiss_Gemini360, Zeiss_SUPRA, TESCAN_LYRA3, TESCAN_Vega)
        by_bb = {}
        for bb, gb in df5br.groupby("backbone"):
            by_bb[bb] = {}
            for trt, gt in gb.groupby("treatment"):
                ok = (gt["status"] == "ok").to_numpy()
                by_bb[bb][trt] = dict(
                    n=len(gt),
                    border_locks_gt50=int((ok & (_num(gt["f_border_12"], 0.0) > 0.50)).sum()),
                    frame_locks_le20=int((ok & (_num(gt["frame_lock_err_px"], np.inf) <= 20.0)).sum()),
                )
        out["arm5b_real_pairs"] = dict(by_vendor=r5br, by_backbone=by_bb)

    # 7. ARM 5B_GT: 32 Exact-GT Pairs Carrying Verbatim Real Non-Velox Vendor Banners
    f5bg = {bb: RES_A5 / f"arm5_{bb}_5b_gt.csv" for bb in ACTIVE5 if (RES_A5 / f"arm5_{bb}_5b_gt.csv").exists()}
    if f5bg:
        df5bg = pd.concat([pd.read_csv(p) for p in f5bg.values()], ignore_index=True)
        r5bg = {}
        for (vend, trt), g in df5bg.groupby(["vendor", "treatment"]):
            ok = (g["status"] == "ok").to_numpy()
            y20 = ok & (_num(g["mu_ed"], np.inf) <= 20.0)
            y1p = ok & (_num(g["mu_ed_pct_diag"], np.inf) <= 1.0)
            fl = ok & (~y20) & (_num(g["frame_lock_err_px"], np.inf) <= 20.0)
            bl = ok & (~y20) & (_num(g["f_border_12"], 0.0) > 0.50)
            gl = fl | bl
            m_info = {}
            if trt == "raw" and "mask_applied" in g.columns:
                ma = (g["mask_applied"] == 1).to_numpy()
                m_ed = _num(g["mask_mu_ed"], np.inf)
                m_fl = _num(g["mask_frame_lock_px"], np.inf)
                m_fb = _num(g["mask_f_border_12"], 0.0)
                m_y20 = np.where(ma, m_ed <= 20.0, y20)
                m_gl = np.where(ma, (~m_y20) & ((m_fl <= 20.0) | (m_fb > 0.50)), gl)
                m_info = dict(mask_sr20=int(m_y20.sum()), mask_gen_locks=int(m_gl.sum()))
            r5bg.setdefault(vend, {})[trt] = dict(
                n_evals=len(g), sr20=int(y20.sum()), sr1p=int(y1p.sum()),
                frame_locks=int(fl.sum()), border_locks=int(bl.sum()), gen_locks=int(gl.sum()),
                v2_det=int(_num(g["v2_paired_det"], 0).sum()),
                **m_info,
            )
        # Out-of-sample frozen AM QC evaluation on raw 5b_gt across ALL 7 detectors (100% lab- & banner-disjoint!)
        raw_5bg = df5bg[df5bg.treatment == "raw"].copy()
        oos_5bg = {}
        for mode in ("youden", "fpr5"):
            tot = {k: dict(tp=0, fp_lock=0, fp_ord=0, acc=0, pos=0) for k in PRIMARY_DETS}
            for bb in ACTIVE5:
                gb = raw_5bg[raw_5bg.backbone == bb]
                ok = (gb["status"] == "ok").to_numpy()
                y20 = ok & (_num(gb["mu_ed"], np.inf) <= 20.0)
                gl = ok & (~y20) & ((_num(gb["frame_lock_err_px"], np.inf) <= 20.0) | (_num(gb["f_border_12"], 0.0) > 0.50))
                dets = _det_arrays(gb)
                for k in PRIMARY_DETS:
                    acc = np.isfinite(dets[k]) & (dets[k] >= cal_cuts_all[bb]["20px"][mode][k])
                    tot[k]["tp"] += int((acc & y20).sum())
                    tot[k]["fp_lock"] += int((acc & gl).sum())
                    tot[k]["fp_ord"] += int((acc & (~y20) & (~gl)).sum())
                    tot[k]["acc"] += int(acc.sum())
                    tot[k]["pos"] += int(y20.sum())
            for k, d in tot.items():
                d["prec"] = round(d["tp"] / max(1, d["acc"]), 4)
                d["rec"] = round(d["tp"] / max(1, d["pos"]), 4)
                d["fp_tot"] = d["fp_lock"] + d["fp_ord"]
            oos_5bg[mode] = tot
        out["arm5b_gt_real_banners"] = dict(by_vendor=r5bg, oos_qc_raw=oos_5bg)

    # 8. ARM 5C: Realistic Fixed-Pixel-Height, Single-Sided, and Mismatched-Vendor Controls
    f5c = {bb: RES_A5 / f"arm5_{bb}_5c.csv" for bb in ACTIVE5 if (RES_A5 / f"arm5_{bb}_5c.csv").exists()}
    if f5c:
        df5c = pd.concat([pd.read_csv(p) for p in f5c.values()], ignore_index=True)
        r5c = {}
        for trt, g in df5c.groupby("treatment"):
            ok = (g["status"] == "ok").to_numpy()
            is_am = (g["dataset"] == "amalgamatch").to_numpy()
            y_s = ok & np.where(is_am, _num(g["mu_ed"], np.inf) <= 20.0, _num(g["mu_ed_pct_diag"], np.inf) <= 1.0)
            fl = ok & (~y_s) & (_num(g["frame_lock_err_px"], np.inf) <= 20.0)
            bl = ok & (~y_s) & (_num(g["f_border_12"], 0.0) > 0.50)
            gl = fl | bl
            # Masking on 5C
            ma = (g["mask_applied"] == 1).to_numpy()
            m_ed = _num(g["mask_mu_ed"], np.inf)
            diag_s = np.hypot(_num(g["h_s"]), _num(g["w_s"]))
            m_y = np.where(ma, np.where(is_am, m_ed <= 20.0, (100.0 * m_ed / diag_s) <= 1.0), y_s)
            m_gl = np.where(ma, (~m_y) & ((_num(g["mask_frame_lock_px"], np.inf) <= 20.0) | (_num(g["mask_f_border_12"], 0.0) > 0.50)), gl)
            # OOS QC false accepts (S_inl vs 2-stage vs S_g vs n_inl,g)
            fp_lk = {k: 0 for k in ("s1", "n_inl", "g8_max", "two_stage_n", "s_g", "n_inl_g")}
            tp_cnt = {k: 0 for k in fp_lk}
            for bb_i, gb in g.groupby("backbone"):
                ok_b = (gb["status"] == "ok").to_numpy()
                am_b = (gb["dataset"] == "amalgamatch").to_numpy()
                yb = ok_b & np.where(am_b, _num(gb["mu_ed"], np.inf) <= 20.0, _num(gb["mu_ed_pct_diag"], np.inf) <= 1.0)
                glb = ok_b & (~yb) & ((_num(gb["frame_lock_err_px"], np.inf) <= 20.0) | (_num(gb["f_border_12"], 0.0) > 0.50))
                db = _det_arrays(gb)
                for k in fp_lk:
                    acc = np.isfinite(db[k]) & (db[k] >= cal_cuts_scene_disjoint[bb_i]["youden"][k])
                    fp_lk[k] += int((acc & glb).sum())
                    tp_cnt[k] += int((acc & yb).sum())
            r5c[trt] = dict(
                n_evals=len(g), succ=int(y_s.sum()),
                frame_locks=int(fl.sum()), border_locks=int(bl.sum()), gen_locks=int(gl.sum()),
                v2_paired_det=int(_num(g["v2_paired_det"], 0).sum()),
                v2_single_det=int(_num(g["v2_single_det"], 0).sum()),
                mask_succ=int(m_y.sum()), mask_gen_locks=int(m_gl.sum()),
                oos_fp_gen_locks=fp_lk, oos_tp=tp_cnt,
            )
        out["arm5c_realistic_controls"] = r5c

    # 9. ARM 5D: 40 NIST Optical-to-BSE Pairs + Independent Manual Landmarks (A08, A15)
    f5d = {bb: RES_A5 / f"arm5_{bb}_5d.csv" for bb in ACTIVE5 if (RES_A5 / f"arm5_{bb}_5d.csv").exists()}
    if f5d:
        r5d = {}
        for bb, p in f5d.items():
            g = pd.read_csv(p)
            ok = (g["status"] == "ok").to_numpy()
            mu_ch = _num(g["mu_ed"], np.inf)
            pct_ch = _num(g["mu_ed_pct_diag"], np.inf)
            mu_man = _num(g["mu_ed_manual"], np.nan)
            has_man = np.isfinite(mu_man)
            dets = _det_arrays(g)
            # Manual landmark tolerance: 20 px and 1% diag (29.0 px for 2048x2048)
            y20_ch = ok & (mu_ch <= 20.0)
            y1p_ch = ok & (pct_ch <= 1.0)
            y20_man = ok & has_man & (mu_man <= 20.0)
            y1p_man = ok & has_man & (mu_man <= 29.0)
            # Bias difference on manually checked pairs where matcher succeeded by manual clicks
            diff_ch_man = (mu_ch - mu_man)[ok & has_man & (mu_man <= 50.0)]
            cl = g["pair_kind"].to_numpy()
            ops_1p = {}
            for k in PRIMARY_DETS:
                sc = dets[k]
                acc_y = np.isfinite(sc) & (sc >= cal_cuts_all[bb]["1pct"]["youden"][k])
                ops_1p[k] = dict(
                    auroc_chained_1p=round(fast_auroc(sc, y1p_ch), 4) if (y1p_ch.sum() >= 2 and (~y1p_ch).sum() >= 1) else None,
                    auroc_manual_1p=round(fast_auroc(sc[has_man], y1p_man[has_man]), 4) if (y1p_man[has_man].sum() >= 2 and (~y1p_man[has_man]).sum() >= 1) else None,
                    op_chained=cluster_boot_rate_ci(y1p_ch, acc_y, cl),
                    op_manual=cluster_boot_rate_ci(y1p_man[has_man], acc_y[has_man], cl[has_man]) if has_man.any() else None,
                )
            r5d[bb] = dict(
                n_total=len(g), n_ok=int(ok.sum()), n_manual=int(has_man.sum()),
                sr20_chained=int(y20_ch.sum()), sr1p_chained=int(y1p_ch.sum()),
                sr20_manual=int(y20_man.sum()), sr1p_manual=int(y1p_man.sum()),
                med_mu_chained_on_man_ok=round(float(np.median(mu_ch[ok & has_man & (mu_man <= 50.0)])), 2) if len(diff_ch_man) else None,
                med_mu_manual_on_man_ok=round(float(np.median(mu_man[ok & has_man & (mu_man <= 50.0)])), 2) if len(diff_ch_man) else None,
                ops_1pct=ops_1p,
            )
        out["arm5d_nist_optical_bse"] = r5d

    # 10. ARM 5E: End-to-End tau Sweep Full QC Audit (A11)
    f5e = {bb: RES_A5 / f"arm5_{bb}_5e.csv" for bb in ACTIVE5 if (RES_A5 / f"arm5_{bb}_5e.csv").exists()}
    if f5e:
        r5e = {}
        for bb, p in f5e.items():
            g = pd.read_csv(p)
            r5e[bb] = {}
            for ds in ("amalgamatch", "external"):
                gd = g[g.dataset == ds]
                r5e[bb][ds] = {}
                for tn in ("t5p5", "t10p0", "t2mpx", "t03pct"):
                    gt = gd[gd.tau_name == tn]
                    if len(gt) == 0:
                        continue
                    ok = (gt["status"] == "ok").to_numpy()
                    y20 = ok & (_num(gt["mu_ed"], np.inf) <= 20.0)
                    y1p = ok & (_num(gt["mu_ed_pct_diag"], np.inf) <= 1.0)
                    y_use = y20 if ds == "amalgamatch" else y1p
                    dets = _det_arrays(gt)
                    r5e[bb][ds][tn] = dict(
                        n=len(gt), sr20=int(y20.sum()), sr1p=int(y1p.sum()),
                        auroc={k: round(fast_auroc(dets[k], y_use), 4) if (y_use.sum() >= 2 and (~y_use).sum() >= 1) else None for k in PRIMARY_DETS},
                    )
        out["arm5e_tau_qc_audit"] = r5e

    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote unified v4 reanalysis -> {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
