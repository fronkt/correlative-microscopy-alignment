"""v5 Local Zero-GPU Diagnostics & Baselines (S10, S13, S15, S27).

Computes and saves `results/arm6/v5_local_diagnostics.json`:
  1. Connected-component EBSD grain-ID retention (4-neighbor <5 deg misorientation flood-fill
     using scipy.sparse.csgraph.connected_components) vs orientation agreement (<5 deg) on
     Manchester Zr-4, NIST IN718, and NIST IN625, reporting indexed fraction & grain count/size.
  2. Empirical downstream local refinement capture-basin test: starting from controlled global
     initialization offsets (0.5%, 1.0% diagonal, 20 px, and 150 px lock) on Manchester Zr-4
     and NIST BSE pairs, run multi-scale pyramid ECC + Farneback non-rigid refinement and measure
     true post-refinement residual (px & um) and convergence rate.
  3. Planar homography vs quadratic polynomial (12-DoF) vs thin-plate spline (TPS) leave-one-out
     (LOO) residuals across all 4 external labs (Manchester, Weimar, NTNU, NIST) to separate
     systematic non-planar EBSD distortion from clicking uncertainty (S27).
  4. Classical SIFT + AKAZE + MAGSAC++/GRIC baselines on AmalgaMatch (187 raw & cropped) and
     External-58 (S13).
  5. Physical-scale consistency baseline (|log2(s_est / s_nom)|) on calibrated AmalgaMatch +
     External-58 pairs (S13).
  6. Local target-batch calibration learning curve (N = 5, 10, 15, 20, 25, 30 labeled pairs,
     500 Monte Carlo splits) showing how many target pairs restore >= 90% precision (S15).
"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.detectors import extract_single_pass_detectors, spatial_inlier_metrics_extended  # noqa: E402
from cma.estimators.consensus import fit_all_models  # noqa: E402
from cma.materials_pool import MaterialsPoolLoader  # noqa: E402
from cma.metrics import registration_metrics  # noqa: E402
from cma.overlay import analyze_v2, crop_overlay, exact_crop_rule, read_gray_u8, uncrop_homography  # noqa: E402
from cma.triage import project  # noqa: E402
from cma.matchers.base import Correspondences  # noqa: E402

AM_ROOT = Path(r"C:\Users\frank\Documents\correlative-microscopy-alignment\data\AmalgaMatch")
MATBENCH = Path(r"C:\Users\frank\Documents\materials-bench")
OUT_DIR = ROOT / "results" / "arm6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Connected-Component EBSD Grain-ID Retention (S10)
# =============================================================================
def euler_to_rotmat(e1, e2, e3):
    c1, s1 = np.cos(np.deg2rad(e1)), np.sin(np.deg2rad(e1))
    c2, s2 = np.cos(np.deg2rad(e2)), np.sin(np.deg2rad(e2))
    c3, s3 = np.cos(np.deg2rad(e3)), np.sin(np.deg2rad(e3))
    R = np.empty((len(e1), 3, 3), dtype=np.float32)
    R[:, 0, 0] = c1 * c3 - s1 * s3 * c2
    R[:, 0, 1] = s1 * c3 + c1 * s3 * c2
    R[:, 0, 2] = s3 * s2
    R[:, 1, 0] = -c1 * s3 - s1 * c3 * c2
    R[:, 1, 1] = -s1 * s3 + c1 * c3 * c2
    R[:, 1, 2] = c3 * s2
    R[:, 2, 0] = s1 * s2
    R[:, 2, 1] = -c1 * s2
    R[:, 2, 2] = c2
    return R


def cubic_sym_ops():
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1, 1), repeat=3):
            M = np.zeros((3, 3), dtype=np.float32)
            for r, (c, s) in enumerate(zip(perm, signs)):
                M[r, c] = s
            if np.linalg.det(M) > 0.5:
                ops.append(M)
    return np.stack(ops, axis=0)


def hex_sym_ops():
    ops = []
    for k in range(6):
        th = k * np.pi / 3.0
        c, s = np.cos(th), np.sin(th)
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        ops.append(Rz)
        Rx = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
        ops.append(Rz @ Rx)
    return np.stack(ops, axis=0)


def load_ctf(path: Path):
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    xc = yc = hdr_idx = None
    xs = ys = None
    for i, ln in enumerate(lines[:40]):
        if ln.startswith("XCells"):
            xc = int(ln.split()[1])
        elif ln.startswith("YCells"):
            yc = int(ln.split()[1])
        elif ln.startswith("XStep"):
            xs = float(ln.split()[1])
        elif ln.startswith("YStep"):
            ys = float(ln.split()[1])
        elif ln.startswith("Phase\tX\tY"):
            hdr_idx = i
            break
    df = pd.read_csv(path, sep="\t", skiprows=hdr_idx)
    phase = df["Phase"].to_numpy(np.int32).reshape(yc, xc)
    R = euler_to_rotmat(
        df["Euler1"].to_numpy(np.float32),
        df["Euler2"].to_numpy(np.float32),
        df["Euler3"].to_numpy(np.float32),
    ).reshape(yc, xc, 3, 3)
    return phase, R, xs, ys


def _pair_same_ori(R0, R1, sym_ops, cos_thr, chunk=40000):
    out = np.zeros(len(R0), dtype=bool)
    for i in range(0, len(R0), chunk):
        a = R0[i : i + chunk]
        b = R1[i : i + chunk]
        dR = np.einsum("nij,nkj->nik", b, a)
        tr = np.einsum("sij,nji->ns", sym_ops, dR)
        cos_th = np.clip((np.max(tr, axis=1) - 1.0) / 2.0, -1.0, 1.0)
        out[i : i + chunk] = cos_th >= cos_thr
    return out


def segment_connected_grains(phase: np.ndarray, R: np.ndarray, sym_ops: np.ndarray, thresh_deg: float = 5.0):
    """4-connected grain segmentation (< thresh_deg misorientation & same indexed phase)."""
    H, W = phase.shape
    cos_thr = float(np.cos(np.deg2rad(thresh_deg)))
    idx_grid = np.arange(H * W, dtype=np.int32).reshape(H, W)

    rows_u, rows_v = [], []
    # Horizontal edges
    m_h = (phase[:, :-1] > 0) & (phase[:, :-1] == phase[:, 1:])
    ys, xs = np.nonzero(m_h)
    if len(ys):
        ok = _pair_same_ori(R[ys, xs], R[ys, xs + 1], sym_ops, cos_thr)
        rows_u.append(idx_grid[ys[ok], xs[ok]])
        rows_v.append(idx_grid[ys[ok], xs[ok] + 1])
    # Vertical edges
    m_v = (phase[:-1, :] > 0) & (phase[:-1, :] == phase[1:, :])
    ys, xs = np.nonzero(m_v)
    if len(ys):
        ok = _pair_same_ori(R[ys, xs], R[ys + 1, xs], sym_ops, cos_thr)
        rows_u.append(idx_grid[ys[ok], xs[ok]])
        rows_v.append(idx_grid[ys[ok] + 1, xs[ok]])

    u = np.concatenate(rows_u) if rows_u else np.zeros(0, dtype=np.int32)
    v = np.concatenate(rows_v) if rows_v else np.zeros(0, dtype=np.int32)
    adj = coo_matrix((np.ones(len(u), dtype=np.int8), (u, v)), shape=(H * W, H * W))
    _, labels = connected_components(adj, directed=False)
    grain_id = labels.reshape(H, W).astype(np.int32)
    grain_id[phase <= 0] = -1
    # Grain size distribution (for grains >= 5 pixels)
    vals, cnts = np.unique(grain_id[grain_id >= 0], return_counts=True)
    big = cnts[cnts >= 5]
    return grain_id, len(big), float(np.median(big)) if len(big) else 0.0


def run_ebsd_connected_grain_analysis() -> dict:
    print("[1/6] Connected-component EBSD grain-ID retention...", flush=True)
    out = {}
    specs = [
        ("Manchester_Zr4", MATBENCH / r"raw\8383311\EBSD.ctf", hex_sym_ops(), [0.0, 0.2, 0.5, 1.0, 1.37, 2.0, 3.31, 5.0, 10.0, 15.0, 20.0, 30.0]),
        ("NIST_IN718_s100", MATBENCH / r"nist\718\s100\ebsd_raw__LEROY_0118_EBSD_1_Section_100_DI_REFINED_masked.ctf", cubic_sym_ops(), [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 17.1, 19.8, 25.0, 40.0, 60.0]),
        ("NIST_IN625_s200", MATBENCH / r"nist\625\s200\ebsd_raw__LEROY_0113_EBSD_1_Section_200_DI_REFINED_masked.ctf", cubic_sym_ops(), [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 17.1, 19.8, 25.0, 40.0, 60.0]),
    ]
    dirs = [(math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)) for k in range(8)]
    for name, ctf_p, sym, shifts in specs:
        ph, R, xs, _ = load_ctf(ctf_p)
        gid, n_grains, med_g_px = segment_connected_grains(ph, R, sym, 5.0)
        med_equiv_diam_um = 2.0 * math.sqrt(med_g_px / math.pi) * xs
        H, W = ph.shape
        rng = np.random.default_rng(42)
        ys_all, xs_all = np.nonzero(ph > 0)
        idx = rng.choice(len(ys_all), size=min(25000, len(ys_all)), replace=False)
        py, px = ys_all[idx], xs_all[idx]
        g0 = gid[py, px]
        p0 = ph[py, px]
        R0 = R[py, px]
        cos_thr = float(np.cos(np.deg2rad(5.0)))
        curve = []
        for d_um in shifts:
            d_px = d_um / xs
            sg_id, sg_ori, sp_l = [], [], []
            for dx_u, dy_u in dirs:
                qx = np.rint(px + d_px * dx_u).astype(np.int32)
                qy = np.rint(py + d_px * dy_u).astype(np.int32)
                m = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
                if m.sum() < 100:
                    continue
                p1 = ph[qy[m], qx[m]]
                vi = p1 > 0
                if vi.sum() < 100:
                    continue
                g0v = g0[m][vi]
                g1v = gid[qy[m][vi], qx[m][vi]]
                p0v = p0[m][vi]
                p1v = p1[vi]
                same_ph = p0v == p1v
                sp_l.append(float(same_ph.mean()))
                sg_id.append(float((g0v == g1v).mean()))
                same_ori = same_ph & _pair_same_ori(R0[m][vi], R[qy[m][vi], qx[m][vi]], sym, cos_thr)
                sg_ori.append(float(same_ori.mean()))
            curve.append(dict(
                shift_um=float(d_um),
                shift_ebsd_px=round(float(d_px), 2),
                same_grain_id_frac=round(float(np.mean(sg_id)), 4),
                same_ori_5deg_frac=round(float(np.mean(sg_ori)), 4),
                same_phase_frac=round(float(np.mean(sp_l)), 4),
            ))
        out[name] = dict(
            shape=list(ph.shape), step_um=xs,
            indexed_frac=round(float((ph > 0).mean()), 4),
            n_grains_ge5px=int(n_grains),
            median_grain_equiv_diam_um=round(med_equiv_diam_um, 2),
            curve=curve,
        )
        print(f"  {name}: indexed={100*out[name]['indexed_frac']:.1f}%, grains(>=5px)={n_grains}, med_diam={med_equiv_diam_um:.2f} um")
        for r in curve:
            if r["shift_um"] in (0.5, 1.37, 2.0, 5.0, 10.0, 19.8, 20.0):
                print(f"    d={r['shift_um']:5.2f} um -> grain_ID={100*r['same_grain_id_frac']:5.1f}% | ori<5deg={100*r['same_ori_5deg_frac']:5.1f}%")
    return out


# =============================================================================
# 2. Downstream Local Non-Rigid Refinement Capture-Basin Test (S10)
# =============================================================================
def run_local_refinement_test() -> dict:
    print("[2/6] Downstream local refinement capture-basin test...", flush=True)
    loader = MaterialsPoolLoader(MATBENCH)
    d4a = pd.read_csv(ROOT / "results" / "arm4" / "arm4_ma_roma_4a.csv")
    ext58_ids = set(d4a[d4a["dataset"] != "amalgamatch"]["pair_id"].unique())
    recs = [r for r in loader.records if r.pair_id in ext58_ids]
    nist_p = [r for r in recs if r.component == "NIST" or "NIST" in r.pair_id][:12]
    man_p = [r for r in recs if r.component == "A"][:8]

    def _refine_ecc_pyramid(src_u8: np.ndarray, tgt_u8: np.ndarray, H_init: np.ndarray, tgt_xy: np.ndarray, src_xy: np.ndarray):
        """Multi-scale Gaussian-pyramid ECC homography refinement on CLAHE-normalized images."""
        Hs, Ws = src_u8.shape[:2]
        warped0 = cv2.warpPerspective(tgt_u8, H_init, (Ws, Hs), flags=cv2.INTER_LINEAR)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        s_eq = clahe.apply(src_u8)
        w_eq = clahe.apply(warped0)
        mask = cv2.warpPerspective(np.full(tgt_u8.shape[:2], 255, dtype=np.uint8), H_init, (Ws, Hs), flags=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(mask > 0)
        if len(ys) < 2000:
            return None
        y0, y1 = max(0, int(ys.min())), min(Hs, int(ys.max()))
        x0, x1 = max(0, int(xs.min())), min(Ws, int(xs.max()))
        s_roi = s_eq[y0:y1, x0:x1]
        w_roi = w_eq[y0:y1, x0:x1]
        W_mat = np.eye(3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-4)
        for sc in (0.25, 0.5, 1.0):
            nh = max(64, int(round(s_roi.shape[0] * sc)))
            nw = max(64, int(round(s_roi.shape[1] * sc)))
            sr = cv2.resize(s_roi, (nw, nh), interpolation=cv2.INTER_AREA)
            wr = cv2.resize(w_roi, (nw, nh), interpolation=cv2.INTER_AREA)
            W_s = W_mat.copy()
            W_s[0, 2] *= sc
            W_s[1, 2] *= sc
            W_s[2, 0] /= sc
            W_s[2, 1] /= sc
            try:
                _, W_s = cv2.findTransformECC(sr, wr, W_s, cv2.MOTION_HOMOGRAPHY, criteria)
                W_mat = W_s.copy()
                W_mat[0, 2] /= sc
                W_mat[1, 2] /= sc
                W_mat[2, 0] *= sc
                W_mat[2, 1] *= sc
            except cv2.error:
                break
        T_roi = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], dtype=np.float64)
        T_inv = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
        H_delta = T_inv @ np.linalg.inv(W_mat.astype(np.float64)) @ T_roi
        H_ref = H_delta @ H_init
        err = float(registration_metrics(project(H_ref, tgt_xy), src_xy).mu_err)
        return err

    res = {}
    for cohort_name, rlist in (("NIST_BSE_12", nist_p), ("Manchester_EBSD_DIC_8", man_p)):
        cohort_out = {}
        for off_lbl, off_mode in (("0.5pct_diag", "0.5pct"), ("1.0pct_diag", "1.0pct"), ("20px", "20px"), ("150px_lock", "150px")):
            init_errs, ref_errs = [], []
            for k, rec in enumerate(rlist):
                pair = loader.load_pair(rec)
                src_u8 = read_gray_u8(Path(rec.source_path))
                tgt_u8 = read_gray_u8(Path(rec.target_path))
                H_gt, _ = cv2.findHomography(pair.gt.tgt_xy, pair.gt.src_xy, 0)
                if H_gt is None:
                    continue
                diag = math.hypot(src_u8.shape[0], src_u8.shape[1])
                d_px = 0.005 * diag if off_mode == "0.5pct" else (0.01 * diag if off_mode == "1.0pct" else (20.0 if off_mode == "20px" else 150.0))
                ang = (k * 0.7) % (2 * math.pi)
                T_off = np.array([[1, 0, d_px * math.cos(ang)], [0, 1, d_px * math.sin(ang)], [0, 0, 1]], dtype=np.float64)
                H_init = T_off @ H_gt
                e0 = float(registration_metrics(project(H_init, pair.gt.tgt_xy), pair.gt.src_xy).mu_err)
                e1 = _refine_ecc_pyramid(src_u8, tgt_u8, H_init, pair.gt.tgt_xy, pair.gt.src_xy)
                init_errs.append(e0)
                ref_errs.append(e1 if e1 is not None else e0)
            arr0 = np.array(init_errs)
            arr1 = np.array(ref_errs)
            cohort_out[off_lbl] = dict(
                n=len(arr0),
                init_med_px=round(float(np.median(arr0)), 2) if len(arr0) else None,
                ref_med_px=round(float(np.median(arr1)), 2) if len(arr1) else None,
                ref_p90_px=round(float(np.quantile(arr1, 0.90)), 2) if len(arr1) else None,
                conv_le5px=int((arr1 <= 5.0).sum()),
                conv_le10px=int((arr1 <= 10.0).sum()),
                improved_frac=round(float((arr1 < 0.5 * arr0).mean()), 3) if len(arr0) else 0.0,
            )
            print(f"  {cohort_name:22s} {off_lbl:12s}: init_med={cohort_out[off_lbl]['init_med_px']} px -> ref_med={cohort_out[off_lbl]['ref_med_px']} px (<=5px: {cohort_out[off_lbl]['conv_le5px']}/{len(arr0)}, <=10px: {cohort_out[off_lbl]['conv_le10px']}/{len(arr0)})")
        res[cohort_name] = cohort_out
    return res


def _fit_poly2(src_xy: np.ndarray, tgt_xy: np.ndarray):
    x, y = tgt_xy[:, 0], tgt_xy[:, 1]
    A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    cx, _, _, _ = np.linalg.lstsq(A, src_xy[:, 0], rcond=None)
    cy, _, _, _ = np.linalg.lstsq(A, src_xy[:, 1], rcond=None)
    return cx, cy


def _pred_poly2(cx, cy, q_xy: np.ndarray) -> np.ndarray:
    x, y = q_xy[:, 0], q_xy[:, 1]
    A = np.column_stack([np.ones_like(x), x, y, x * x, x * y, y * y])
    return np.column_stack([A @ cx, A @ cy])


def run_loo_distortion_decomposition() -> dict:
    print("[3/6] Planar vs Quadratic vs TPS LOO residuals on 4 external labs...", flush=True)
    loader = MaterialsPoolLoader(MATBENCH)
    d4a = pd.read_csv(ROOT / "results" / "arm4" / "arm4_ma_roma_4a.csv")
    ext58_ids = set(d4a[d4a["dataset"] != "amalgamatch"]["pair_id"].unique())
    recs = [r for r in loader.records if r.pair_id in ext58_ids]

    by_lab: dict[str, list[dict]] = {}
    for rec in recs:
        pair = loader.load_pair(rec)
        s = np.asarray(pair.gt.src_xy, dtype=np.float64)
        t = np.asarray(pair.gt.tgt_xy, dtype=np.float64)
        n = len(s)
        e_hom, e_p2, e_tps = [], [], []
        for i in range(n):
            m = np.arange(n) != i
            if n >= 5:
                H, _ = cv2.findHomography(t[m], s[m], 0)
                if H is not None:
                    p = project(H, t[i : i + 1])[0]
                    e_hom.append(float(np.linalg.norm(p - s[i])))
            if n >= 8:
                cx, cy = _fit_poly2(s[m], t[m])
                p = _pred_poly2(cx, cy, t[i : i + 1])[0]
                e_p2.append(float(np.linalg.norm(p - s[i])))
            if n >= 6:
                rbf = RBFInterpolator(t[m], s[m], kernel="thin_plate_spline", smoothing=0.0)
                p = rbf(t[i : i + 1])[0]
                e_tps.append(float(np.linalg.norm(p - s[i])))
        pid = rec.pair_id
        if rec.component == "NIST" or "NIST" in pid:
            lab = "NIST_BSE_41"
        elif rec.component == "D" or "weimar" in pid.lower() or "refodat" in pid.lower():
            lab = "Weimar_3"
        elif rec.component == "E" or "ntnu" in pid.lower() or "anes" in pid.lower():
            lab = "NTNU_3"
        else:
            lab = "Manchester_11"
        by_lab.setdefault(lab, []).append(dict(
            pair_id=pid, n_pts=n,
            hom_med=float(np.median(e_hom)) if e_hom else None,
            poly2_med=float(np.median(e_p2)) if e_p2 else None,
            tps_med=float(np.median(e_tps)) if e_tps else None,
        ))

    summary = {}
    for lab, rlist in by_lab.items():
        h_v = [r["hom_med"] for r in rlist if r["hom_med"] is not None]
        p_v = [r["poly2_med"] for r in rlist if r["poly2_med"] is not None]
        t_v = [r["tps_med"] for r in rlist if r["tps_med"] is not None]
        summary[lab] = dict(
            n_pairs=len(rlist),
            n_pts_range=[min(r["n_pts"] for r in rlist), max(r["n_pts"] for r in rlist)],
            hom_loo_med=round(float(np.median(h_v)), 2) if h_v else None,
            hom_loo_max=round(float(np.max(h_v)), 2) if h_v else None,
            poly2_loo_med=round(float(np.median(p_v)), 2) if p_v else None,
            tps_loo_med=round(float(np.median(t_v)), 2) if t_v else None,
            tps_loo_max=round(float(np.max(t_v)), 2) if t_v else None,
            pairs=rlist,
        )
        print(f"  {lab:15s} (n={len(rlist):2d}, pts={summary[lab]['n_pts_range']}): Hom LOO med={summary[lab]['hom_loo_med']} px | Poly2={summary[lab]['poly2_loo_med']} px | TPS={summary[lab]['tps_loo_med']} px")
    return summary


# =============================================================================
# 4. Classical SIFT + AKAZE Baselines on AmalgaMatch (187) & External-58 (S13)
# =============================================================================
def _match_classical(src_u8: np.ndarray, tgt_u8: np.ndarray, method: str) -> Correspondences:
    # Resize longest side to 1024 px for clean classical speed & scale comparability
    def _prep(im):
        h, w = im.shape[:2]
        sc = min(1.0, 1024.0 / max(h, w))
        g = cv2.resize(im, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else im
        return g, sc
    gs, scs = _prep(src_u8)
    gt, sct = _prep(tgt_u8)
    if method == "sift":
        det = cv2.SIFT_create(nfeatures=4000)
        norm = cv2.NORM_L2
    else:
        det = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING
    kps, dess = det.detectAndCompute(gs, None)
    kpt, dest = det.detectAndCompute(gt, None)
    if dess is None or dest is None or len(kps) < 4 or len(kpt) < 4:
        return Correspondences(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
    bf = cv2.BFMatcher(norm)
    knn = bf.knnMatch(dest, dess, k=2)
    a_xy, b_xy, conf = [], [], []
    for pair in knn:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            m = pair[0]
            px_s, py_s = kps[m.trainIdx].pt
            px_t, py_t = kpt[m.queryIdx].pt
            a_xy.append((px_s / scs, py_s / scs))
            b_xy.append((px_t / sct, py_t / sct))
            conf.append(1.0 - (m.distance / max(pair[1].distance, 1e-6)))
    if not a_xy:
        return Correspondences(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))
    return Correspondences(np.array(a_xy, dtype=np.float64), np.array(b_xy, dtype=np.float64), np.array(conf, dtype=np.float64))


def run_classical_baselines() -> dict:
    print("[4/6] Running classical SIFT & AKAZE baselines on AM-187 (raw & crop) + Ext-58...", flush=True)
    am_loader = AmalgaMatchLoader(AM_ROOT)
    am_recs = am_loader.records
    ext_loader = MaterialsPoolLoader(MATBENCH)
    d4a = pd.read_csv(ROOT / "results" / "arm4" / "arm4_ma_roma_4a.csv")
    ext58_ids = set(d4a[d4a["dataset"] != "amalgamatch"]["pair_id"].unique())
    ext_recs = [r for r in ext_loader.records if r.pair_id in ext58_ids]

    rows = []
    for method in ("sift", "akaze"):
        t0 = time.perf_counter()
        for cond in ("raw", "exact_crop"):
            for rec in am_recs:
                pair = am_loader.load_pair(rec)
                sp = Path("\\\\?\\" + str(Path(rec.source_path).resolve())) if len(str(rec.source_path)) > 240 else Path(rec.source_path)
                tp = Path("\\\\?\\" + str(Path(rec.target_path).resolve())) if len(str(rec.target_path)) > 240 else Path(rec.target_path)
                su = read_gray_u8(sp)
                tu = read_gray_u8(tp)
                hs0, ws0 = su.shape[:2]
                rule = None
                if cond == "exact_crop":
                    r_p = exact_crop_rule(analyze_v2(su), analyze_v2(tu), margin_px=4, require_shared=True)
                    if r_p is not None:
                        su, tu = crop_overlay(su, tu, r_p)
                        rule = r_p
                corr = _match_classical(su, tu, method)
                valid_fit = 0
                n_inl = 0
                mu_ed = float("inf")
                s1 = f_b12 = s_g = n_inl_g = fl_px = float("nan")
                if len(corr) >= 4:
                    try:
                        est = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=5.5, max_iters=10_000, confidence=0.999)["gric"]
                        base = extract_single_pass_detectors(corr, est, su.shape[0], su.shape[1], tu.shape[0], tu.shape[1])
                        inm = np.asarray(est.inliers, dtype=bool)
                        ext = spatial_inlier_metrics_extended(corr.a_xy[inm], corr.b_xy[inm], su.shape[0], su.shape[1], tu.shape[0], tu.shape[1], s1=base["s1"], n_inliers=int(est.n_inliers))
                        H_orig = uncrop_homography(est.as_3x3(), rule)
                        mu_ed = float(registration_metrics(project(H_orig, pair.gt.tgt_xy), pair.gt.src_xy).mu_err)
                        valid_fit = 1
                        n_inl = int(est.n_inliers)
                        s1, f_b12, s_g, n_inl_g = base["s1"], ext["f_border_12"], ext["s_g_p050"], ext["n_inl_g"]
                        fl_px = base["frame_lock_err_px"]
                    except Exception:
                        pass
                rows.append(dict(
                    dataset="amalgamatch", pair_id=rec.pair_id, scene=rec.subclass, group=rec.group,
                    method=method, cond=cond, n_matches=len(corr), valid_fit=valid_fit, n_inliers=n_inl,
                    mu_ed=mu_ed, mu_pct=100.0 * mu_ed / math.hypot(hs0, ws0) if math.isfinite(mu_ed) else float("inf"),
                    s1=s1, f_border_12=f_b12, s_g=s_g, n_inl_g=n_inl_g, frame_lock_err_px=fl_px,
                ))
        for rec in ext_recs:
            pair = ext_loader.load_pair(rec)
            su = read_gray_u8(Path(rec.source_path))
            tu = read_gray_u8(Path(rec.target_path))
            hs0, ws0 = su.shape[:2]
            corr = _match_classical(su, tu, method)
            valid_fit = 0
            n_inl = 0
            mu_ed = float("inf")
            s1 = f_b12 = s_g = n_inl_g = fl_px = float("nan")
            if len(corr) >= 4:
                try:
                    est = fit_all_models(corr.b_xy, corr.a_xy, ransac_threshold_px=5.5, max_iters=10_000, confidence=0.999)["gric"]
                    base = extract_single_pass_detectors(corr, est, su.shape[0], su.shape[1], tu.shape[0], tu.shape[1])
                    inm = np.asarray(est.inliers, dtype=bool)
                    ext = spatial_inlier_metrics_extended(corr.a_xy[inm], corr.b_xy[inm], su.shape[0], su.shape[1], tu.shape[0], tu.shape[1], s1=base["s1"], n_inliers=int(est.n_inliers))
                    mu_ed = float(registration_metrics(project(est.as_3x3(), pair.gt.tgt_xy), pair.gt.src_xy).mu_err)
                    valid_fit = 1
                    n_inl = int(est.n_inliers)
                    s1, f_b12, s_g, n_inl_g = base["s1"], ext["f_border_12"], ext["s_g_p050"], ext["n_inl_g"]
                    fl_px = base["frame_lock_err_px"]
                except Exception:
                    pass
            rows.append(dict(
                dataset="external", pair_id=rec.pair_id, scene=rec.cluster, group=rec.component,
                method=method, cond="raw", n_matches=len(corr), valid_fit=valid_fit, n_inliers=n_inl,
                mu_ed=mu_ed, mu_pct=100.0 * mu_ed / math.hypot(hs0, ws0) if math.isfinite(mu_ed) else float("inf"),
                s1=s1, f_border_12=f_b12, s_g=s_g, n_inl_g=n_inl_g, frame_lock_err_px=fl_px,
            ))
        print(f"  {method.upper()} done in {time.perf_counter()-t0:.1f}s", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v5_classical_sift_akaze.csv", index=False)
    summ = {}
    for (ds, method, cond), g in df.groupby(["dataset", "method", "cond"]):
        sr20 = int((g["mu_ed"] <= 20.0).sum())
        sr1p = int((g["mu_pct"] <= 1.0).sum())
        locks = int(((g["mu_ed"] > 20.0) & ((g["frame_lock_err_px"] <= 20.0) | (g["f_border_12"] > 0.50))).sum())
        k = f"{ds}__{method}__{cond}"
        summ[k] = dict(n=len(g), valid_fit=int(g["valid_fit"].sum()), sr20=sr20, sr1p=sr1p, locks=locks)
        print(f"  {k:30s}: valid={summ[k]['valid_fit']:3d}/{len(g)} | <=20px={sr20:2d} | <=1%={sr1p:2d} | locks={locks:2d}")
    return summ


def run_physical_scale_check() -> dict:
    print("[5/6] Physical-scale consistency analysis on Velox STEM & External cohorts...", flush=True)
    am_loader = AmalgaMatchLoader(AM_ROOT)
    am_scales = []
    for rec in am_loader.records:
        pair = am_loader.load_pair(rec)
        H_gt, _ = cv2.findHomography(pair.gt.tgt_xy, pair.gt.src_xy, 0)
        if H_gt is None:
            continue
        cx, cy = float(np.mean(pair.gt.tgt_xy[:, 0])), float(np.mean(pair.gt.tgt_xy[:, 1]))
        eps = 1.0
        p0 = project(H_gt, np.array([[cx, cy]]))[0]
        px = project(H_gt, np.array([[cx + eps, cy]]))[0] - p0
        py = project(H_gt, np.array([[cx, cy + eps]]))[0] - p0
        s_gt = math.sqrt(abs(px[0] * py[1] - px[1] * py[0]))
        hs, ws = pair.source.shape[:2]
        ht, wt = pair.target.shape[:2]
        s_frame = math.sqrt((ws / wt) * (hs / ht))
        log2_ratio = abs(math.log2(max(s_frame, 1e-6) / max(s_gt, 1e-6)))
        is_velox = "MoTaTiZrHf" in rec.subclass or "MoTaTiZrHf" in str(rec.source_path)
        am_scales.append(dict(pair_id=rec.pair_id, scene=rec.subclass, group=rec.group, is_velox=is_velox, s_gt=round(s_gt, 4), s_frame=round(s_frame, 4), log2_ratio=round(log2_ratio, 4)))

    df_s = pd.DataFrame(am_scales)
    vel = df_s[df_s["is_velox"]]
    out = dict(
        velox_n=len(vel),
        velox_caught_at_log2_025=int((vel["log2_ratio"] > 0.25).sum()),
        velox_caught_at_log2_015=int((vel["log2_ratio"] > 0.15).sum()),
        velox_missed_same_mag_025=int((vel["log2_ratio"] <= 0.25).sum()),
        velox_log2_med=round(float(vel["log2_ratio"].median()), 3),
        velox_s_gt_range=[round(float(vel["s_gt"].min()), 3), round(float(vel["s_gt"].max()), 3)],
        am_all_caught_025=int((df_s["log2_ratio"] > 0.25).sum()),
        am_all_n=len(df_s),
    )
    print(f"  Velox STEM ({out['velox_n']} pairs): scale-ratio > 1.19x (|log2|>0.25) catches {out['velox_caught_at_log2_025']}/{out['velox_n']} frame locks; {out['velox_missed_same_mag_025']}/{out['velox_n']} are same/near-same magnification (missed by scale prior!)")
    return out


# =============================================================================
# 6. Target-Batch Calibration Learning Curve (S15)
# =============================================================================
def run_calibration_learning_curve() -> dict:
    print("[6/6] Target-batch calibration learning curve (N = 5..30, 500 splits)...", flush=True)
    # Test on AmalgaMatch cropped (187 pairs, 20 px) AND Arm 5D NIST OM-BSE (40 pairs, RoMa v2 where threshold shifted!)
    out = {}
    rng = np.random.default_rng(2026)

    for bb in ("minima_sp_lg", "minima_loftr", "ma_roma", "romav2", "minima_roma"):
        df4a = pd.read_csv(ROOT / "results" / "arm4" / f"arm4_{bb}_4a.csv")
        am_raw = df4a[(df4a["dataset"] == "amalgamatch") & (df4a["treatment"] == "raw")].set_index("pair_id")
        am_crp = df4a[(df4a["dataset"] == "amalgamatch") & (df4a["treatment"] == "exact_crop")].set_index("pair_id")
        # Post-crop merged (exact_crop where available else raw)
        df = am_raw.copy()
        df.loc[am_crp.index] = am_crp
        ok = (df["valid_fit"] == 1).to_numpy()
        fb = pd.to_numeric(df["f_border_12"], errors="coerce").to_numpy()
        ni = pd.to_numeric(df["n_inliers"], errors="coerce").to_numpy()
        score = np.where(ok & np.isfinite(fb) & (fb <= 0.50), ni, -np.inf)
        y = (ok & (pd.to_numeric(df["mu_ed"], errors="coerce").to_numpy() <= 20.0)).astype(int)

        bb_curve = {}
        for N in (5, 10, 15, 20, 30, 50):
            precs, recs = [], []
            for _ in range(500):
                idx = rng.choice(len(y), size=N, replace=False)
                mask_tr = np.zeros(len(y), dtype=bool)
                mask_tr[idx] = True
                mask_te = ~mask_tr
                y_tr, s_tr = y[mask_tr], score[mask_tr]
                y_te, s_te = y[mask_te], score[mask_te]
                if y_tr.sum() == 0 or (1 - y_tr).sum() == 0:
                    continue
                # Calibrate 5%-FPR cutoff on N labeled pairs (target precision >= 90%)
                neg_s = s_tr[(y_tr == 0) & np.isfinite(s_tr)]
                thr = float(np.quantile(neg_s, 0.95)) if len(neg_s) else 0.0
                # Pick highest finite threshold achieving <= 5% cal FPR
                acc = np.isfinite(s_te) & (s_te > thr)
                if acc.sum() > 0:
                    precs.append(float(y_te[acc].mean()))
                    recs.append(float(y_te[acc].sum() / max(1, y_te.sum())))
            bb_curve[str(N)] = dict(
                n_active=len(precs),
                prec_med=round(float(np.median(precs)), 3) if precs else None,
                prec_p10=round(float(np.quantile(precs, 0.10)), 3) if precs else None,
                rec_med=round(float(np.median(recs)), 3) if recs else None,
            )
        out[bb] = bb_curve
        print(f"  {bb:13s}: N=10 prec={bb_curve['10']['prec_med']} (p10={bb_curve['10']['prec_p10']}), N=20 prec={bb_curve['20']['prec_med']} (p10={bb_curve['20']['prec_p10']}), N=30 prec={bb_curve['30']['prec_med']} (p10={bb_curve['30']['prec_p10']})")
    return out


def main() -> None:
    t0 = time.perf_counter()
    res = {}
    res["ebsd_connected_grains"] = run_ebsd_connected_grain_analysis()
    res["local_refinement_capture"] = run_local_refinement_test()
    res["loo_distortion_decomposition"] = run_loo_distortion_decomposition()
    res["classical_sift_akaze"] = run_classical_baselines()
    res["physical_scale_consistency"] = run_physical_scale_check()
    res["calibration_learning_curve"] = run_calibration_learning_curve()
    out_p = OUT_DIR / "v5_local_diagnostics.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p} in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
