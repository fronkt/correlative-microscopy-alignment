"""Master v6 statistical reanalysis & auto-generated tables for IMMI Technical Article (Round-5 A1-A42).

Integrates:
  - Arm 7 GPU CSVs (`results/arm7/arm7_*.csv`: blind-18%/20%, standalone OCR, adaptive band,
    tiled OCR-hybrid, exact synthetic GT BML, 5-seed dense AM-187 at 10k iters)
  - v6 Local Zero-GPU Diagnostics (`results/arm7/v6_local_diagnostics.json`,
    `v6_detector_498_benchmark.csv`, `amalgamatch_187_inventory.csv`, `v6_overlapping_19_drift.csv`)
  - Arm 6 / v5 Master JSON (`results/immi_v5_reanalysis.json`) & Arm 6 CSVs

Outputs:
  - `results/immi_v6_reanalysis.json`
  - `paper/immi/generated_tables_v6.md`
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

ROOT = Path(__file__).resolve().parents[1]
RES_A6 = ROOT / "results" / "arm6"
RES_A7 = ROOT / "results" / "arm7"
OUT_JSON = ROOT / "results" / "immi_v6_reanalysis.json"
OUT_MD = ROOT / "paper" / "immi" / "generated_tables_v6.md"

ALL6 = ["minima_sp_lg", "matchanything", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
ACTIVE5 = ["minima_sp_lg", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
DENSE3 = ["ma_roma", "romav2", "minima_roma"]
BB_LABEL = {
    "minima_sp_lg": "MINIMA-SP+LG",
    "matchanything": "MA-ELoFTR",
    "minima_loftr": "MINIMA-LoFTR",
    "ma_roma": "MA-RoMa",
    "romav2": "RoMa v2",
    "minima_roma": "MINIMA-RoMa",
}


def _num(s: pd.Series, default: float = np.nan) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").fillna(default).to_numpy(dtype=np.float64)


def cp_ci95(k: int, n: int) -> list[float] | None:
    if n <= 0:
        return None
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def cluster_boot_diff(
    a_vals: np.ndarray, b_vals: np.ndarray, clusters: np.ndarray, B: int = 3000, seed: int = 2026
) -> dict:
    """Cluster-block bootstrap paired difference mean(a - b) with 95% percentile CI."""
    diff = a_vals.astype(np.float64) - b_vals.astype(np.float64)
    pt = float(np.mean(diff))
    uniq, inv = np.unique(clusters.astype(str), return_inverse=True)
    G = len(uniq)
    if G < 2:
        return dict(delta=round(pt, 4), ci95=None, n_clusters=G)
    # Cluster sums & counts
    cl_sum = np.bincount(inv, weights=diff, minlength=G)
    cl_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    b_means = cl_sum[idx].sum(axis=1) / cl_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(b_means, [0.025, 0.975])
    return dict(
        delta=round(pt, 4),
        ci95=[round(float(lo), 4), round(float(hi), 4)],
        excludes_zero=bool(lo > 0.0 or hi < 0.0),
        n_clusters=G,
    )


def cluster_boot_rate(
    y: np.ndarray, clusters: np.ndarray, B: int = 3000, seed: int = 2026
) -> dict:
    """Cluster-block bootstrap rate & exact cluster-level fallback when clusters < 8 or boundary."""
    n = len(y)
    if n == 0:
        return dict(rate=None, ci95=None, ci_unit="none", n_pairs=0, n_clusters=0)
    k = int(y.sum())
    pt = k / n
    uniq, inv = np.unique(clusters.astype(str), return_inverse=True)
    G = len(uniq)
    if G < 8 or k == 0 or k == n:
        # Cluster-level summary: count clusters with 100% accuracy vs total accepted clusters
        cl_means = np.array([y[inv == g].mean() for g in range(G)])
        k_cl_perfect = int(np.sum(cl_means == 1.0))
        # Use conservative cluster-level Clopper-Pearson ONLY if all cluster means are binary, else cluster bootstrap
        if np.all((cl_means == 0.0) | (cl_means == 1.0)):
            return dict(
                rate=round(pt, 4),
                ci95=cp_ci95(k_cl_perfect, G),
                ci_unit=f"exact_clopper_pearson_on_{G}_clusters",
                n_pairs=n, n_clusters=G,
            )
    cl_sum = np.bincount(inv, weights=y.astype(np.float64), minlength=G)
    cl_cnt = np.bincount(inv, minlength=G).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, G, size=(B, G))
    b_rates = cl_sum[idx].sum(axis=1) / cl_cnt[idx].sum(axis=1)
    lo, hi = np.quantile(b_rates, [0.025, 0.975])
    return dict(
        rate=round(pt, 4),
        ci95=[round(float(lo), 4), round(float(hi), 4)],
        ci_unit=f"cluster_bootstrap_{G}_clusters",
        n_pairs=n, n_clusters=G,
    )


def _eval_locks(df: pd.DataFrame, has_gt: bool, tol_px: float = 20.0) -> dict:
    n = len(df)
    vf = (_num(df["valid_fit"], 0) == 1) & (df["status"] == "ok")
    fl_err = _num(df["frame_lock_err_px"], np.inf)
    gtb = _num(df["f_inl_gtbar_both"], 0.0)
    if has_gt:
        mu = _num(df["mu_ed"], np.inf)
        acc = vf & (mu <= tol_px)
        inacc = vf & (mu > tol_px)
        frame_m = inacc & (fl_err <= 20.0)
        bml_m = inacc & (gtb >= 0.50)
        union_m = frame_m | bml_m
        sr = int(acc.sum())
    else:
        acc = np.zeros(n, dtype=bool)
        frame_m = vf & (fl_err <= 20.0)
        bml_m = vf & (gtb >= 0.50)
        union_m = frame_m | bml_m
        sr = None
    assert int(union_m.sum()) >= int(frame_m.sum()) and int(union_m.sum()) >= int(bml_m.sum())
    ra_s = _num(df["ret_area_s"], np.nan) if "ret_area_s" in df.columns else _num(df["h_s_eff"], np.nan) / np.maximum(_num(df["h_s"], 1.0), 1.0)
    ra_t = _num(df["ret_area_t"], np.nan) if "ret_area_t" in df.columns else _num(df["h_t_eff"], np.nan) / np.maximum(_num(df["h_t"], 1.0), 1.0)
    ret_area = float(np.nanmean(0.5 * (ra_s + ra_t))) if n else np.nan
    return dict(
        n=n, valid=int(vf.sum()), frame=int(frame_m.sum()), bml=int(bml_m.sum()),
        union=int(union_m.sum()), sr=sr,
        sr_rate=round(sr / n, 4) if (sr is not None and n > 0) else None,
        ret_area_mean=round(ret_area, 4) if math.isfinite(ret_area) else None,
    )


def verify_arm7_integrity() -> dict:
    sufs = ("7a_real_cgt", "7b_am187", "7c_synth40x5")
    out = {"files": {}, "total_rows": 0, "infra_errors": 0}
    for bb in ALL6:
        for suf in sufs:
            p = RES_A7 / f"arm7_{bb}_{suf}.csv"
            assert p.exists(), f"Missing Arm 7 CSV: {p}"
            d = pd.read_csv(p)
            infra = int((d["error_kind"] == "infrastructure").sum()) if "error_kind" in d.columns else 0
            out["files"][p.name] = dict(rows=len(d), infra_errors=infra)
            out["total_rows"] += len(d)
            out["infra_errors"] += infra
    assert out["infra_errors"] == 0, f"Arm 7 infrastructure errors found: {out['infra_errors']}"
    print(f"[Integrity] All 18 Arm 7 CSVs verified: {out['total_rows']:,} rows, 0 infrastructure errors.")
    return out


def analyze_table5_498() -> dict:
    df = pd.read_csv(RES_A7 / "v6_detector_498_benchmark.csv")
    assert len(df) == 498, f"Expected 498 rows, got {len(df)}"

    # Explicit cleanly-partitioned rows summing to 498 (A1, A7, A8)
    row_defs = [
        ("FEI/Thermo SEM TIFFs (tag 34682)", df["vendor"].isin(["FEI_Helios_Mg", "FEI_DualBeam_Cement", "FEI_DualBeam_C3S"])),
        ("FEI/Thermo Velox STEM TIFFs (tag 34683)", df["vendor"] == "AM_Velox_STEM"),
        ("JEOL JSM Cathode TIFFs + .txt sidecar", df["vendor"] == "JEOL_JSM_Cathode"),
        ("Zeiss SmartSEM TIFFs (tag 34118, overwrite)", df["vendor"].isin(["Zeiss_Gemini360", "Zeiss_SUPRA", "Zeiss_Crossbeam"])),
        ("TESCAN Vega TIFFs (IrfanView-stripped)", df["vendor"] == "TESCAN_Vega_4line"),
        ("Hitachi solid TIFF (no vendor tag)", df["vendor"] == "Hitachi_SolidBar"),
        ("Non-TIFF opaque banners (PNG/BMP)", df["vendor"].isin(["TESCAN_LYRA3", "JEOL_SolidBar_BMP"])),
        ("Transparent overlays (JEOL/Hitachi)", df["category"] == "transparent_overlay"),
        ("Overlaid corner scale-bar boxes (Holdout + C103)", df["category"] == "corner_box"),
        ("Discovered undocumented scale bar (WBDF2-1-10_Ti3AlC2.tif)", df["category"] == "discovered_scalebar"),
        ("Bar-free controls (AM + Ext-58 + Holdout + 1 clean C103)", df["category"] == "bar_free"),
    ]
    covered = np.zeros(len(df), dtype=int)
    rows = []
    for lbl, m in row_defs:
        covered += m.to_numpy(int)
        g = df[m]
        te = pd.to_numeric(g["tiled_raw_err"], errors="coerce").dropna().abs()
        ae = pd.to_numeric(g["adap_raw_err"], errors="coerce").dropna().abs()
        rows.append(dict(
            label=lbl, n=len(g), n_tiff=int(g["is_tiff"].sum()), n_other=int((g["is_tiff"] == 0).sum()),
            hdr=int(g["hdr_flag"].sum()),
            v2_band=int(g["v2_band"].sum()), v2_any=int(g["v2_any"].sum()), v2_clipped=int(g["v2_clipped"].sum()),
            adap=int(g["adap_det"].sum()),
            adap_err_med=round(float(ae.median()), 1) if len(ae) else None,
            ocr=int(g["ocr_det"].sum()),
            tiled=int(g["tiled_det"].sum()),
            tiled_ref=int(g["tiled_mode"].str.startswith("band_refined").sum()),
            tiled_fb=int(g["tiled_mode"].str.startswith("ocr_fallback").sum()),
            tiled_err_med=round(float(te.median()), 1) if len(te) else None,
            tiled_err_max=round(float(te.max()), 1) if len(te) else None,
        ))
    assert int((covered == 1).sum()) == 498, f"Table 5 partition defect: min={covered.min()} max={covered.max()} sum={covered.sum()}"
    return dict(n_total=498, rows=rows)


def analyze_arm7_remediation_and_paired_cis(v5: dict, loc: dict) -> dict:
    # Load all Arm 7 CSVs
    d7a = pd.concat([pd.read_csv(RES_A7 / f"arm7_{bb}_7a_real_cgt.csv") for bb in ALL6], ignore_index=True)
    d7b = pd.concat([pd.read_csv(RES_A7 / f"arm7_{bb}_7b_am187.csv") for bb in ALL6], ignore_index=True)
    d7c = pd.concat([pd.read_csv(RES_A7 / f"arm7_{bb}_7c_synth40x5.csv") for bb in ALL6], ignore_index=True)

    # Also load Arm 6 raw / blind_crop15 / untiled ocr_hybrid for exact paired comparisons
    d6a = pd.concat([pd.read_csv(RES_A6 / f"arm6_{bb}_6a_real.csv") for bb in ALL6], ignore_index=True)
    d6b = pd.concat([pd.read_csv(RES_A6 / f"arm6_{bb}_6b_cgt_edge.csv") for bb in ALL6], ignore_index=True)
    d6c = pd.concat([pd.read_csv(RES_A6 / f"arm6_{bb}_6c_synth_e2e.csv") for bb in ALL6], ignore_index=True)
    d6d = pd.concat([pd.read_csv(RES_A6 / f"arm6_{bb}_6d_am_blind.csv") for bb in ALL6], ignore_index=True)

    out = {"non_overlapping_24": {}, "contrast_gt_35": {}, "am187_blind": {}, "synth_40x5": {}, "runtime_linux": {}, "per_matcher_cgt_raw": {}}

    # --- 1. Real 4-vendor non-overlapping (24 pairs x 6 = 144 runs) ---
    n6_raw = d6a[(d6a["overlap_status"] == "non_overlapping") & (d6a["treatment"] == "raw")]
    n6_b15 = d6a[(d6a["overlap_status"] == "non_overlapping") & (d6a["treatment"] == "blind_crop15")]
    n7 = d7a[d7a["module"] == "7a_nonov"]
    out["non_overlapping_24"]["raw"] = _eval_locks(n6_raw, has_gt=False)
    out["non_overlapping_24"]["blind_crop15"] = _eval_locks(n6_b15, has_gt=False)
    for trt in ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20"):
        out["non_overlapping_24"][trt] = _eval_locks(n7[n7["treatment"] == trt], has_gt=False)
    # TESCAN Vega breakdown (3 pairs x 6 = 18 runs)
    tv = {}
    tv["raw"] = _eval_locks(n6_raw[n6_raw["vendor"] == "TESCAN_Vega_17pct"], has_gt=False)["union"]
    tv["blind_crop15"] = _eval_locks(n6_b15[n6_b15["vendor"] == "TESCAN_Vega_17pct"], has_gt=False)["union"]
    for trt in ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20"):
        tv[trt] = _eval_locks(n7[(n7["vendor"] == "TESCAN_Vega_17pct") & (n7["treatment"] == trt)], has_gt=False)["union"]
    out["non_overlapping_24"]["tescan_vega_18_union"] = tv

    # --- 2. Contrast-GT 35 (5 vendors, 35 pairs x 6 = 210 runs) + paired CIs vs ocr_hybrid_tiled ---
    c6_raw = d6b[(d6b["module"] == "6b_cgt") & (d6b["treatment"] == "raw")]
    c6_b15 = d6b[(d6b["module"] == "6b_cgt") & (d6b["treatment"] == "blind_crop15")]
    c7 = d7a[d7a["module"] == "7a_cgt"]
    cgt_map = {"raw": c6_raw, "blind_crop15": c6_b15}
    for trt in ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20"):
        cgt_map[trt] = c7[c7["treatment"] == trt]
    for k, df_k in cgt_map.items():
        out["contrast_gt_35"][k] = _eval_locks(df_k, has_gt=True)
    # Per-matcher Contrast-GT raw breakdown (A15)
    for bb in ALL6:
        out["per_matcher_cgt_raw"][bb] = _eval_locks(c6_raw[c6_raw["backbone"] == bb], has_gt=True)
    # Paired cluster-bootstrap differences (pair_id as cluster!)
    base_c = cgt_map["ocr_hybrid_tiled"].set_index(["backbone", "pair_id"]).sort_index()
    base_acc = ((_num(base_c["valid_fit"], 0) == 1) & (_num(base_c["mu_ed"], np.inf) <= 20.0)).astype(float)
    cl_c = base_c.index.get_level_values("pair_id").to_numpy()
    out["contrast_gt_35"]["paired_vs_tiled"] = {}
    for comp in ("raw", "ocr_standalone", "pixel_band_adaptive", "blind_crop15", "blind_bot18", "blind_bot20"):
        cc = cgt_map[comp].set_index(["backbone", "pair_id"]).reindex(base_c.index)
        comp_acc = ((_num(cc["valid_fit"], 0) == 1) & (_num(cc["mu_ed"], np.inf) <= 20.0)).astype(float)
        out["contrast_gt_35"]["paired_vs_tiled"][comp] = cluster_boot_diff(base_acc, comp_acc, cl_c)

    # --- 3. Blind AmalgaMatch-187 (187 pairs x 6 = 1,122 runs, seed 0 + 5-seed dense check!) ---
    inv_am = pd.read_csv(RES_A7 / "amalgamatch_187_inventory.csv").set_index("pair_id")
    a6_b15 = d6d[d6d["treatment"] == "blind_crop15"].copy()
    a7_s0 = d7b[d7b["seed"] == 0].copy()
    am_map = {"blind_crop15": a6_b15}
    for trt in ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive", "blind_bot18", "blind_bot20"):
        am_map[trt] = a7_s0[a7_s0["treatment"] == trt]
    for k, df_k in am_map.items():
        out["am187_blind"][k] = _eval_locks(df_k, has_gt=True)
    base_a = am_map["ocr_hybrid_tiled"].set_index(["backbone", "pair_id"]).sort_index()
    base_a_acc = ((_num(base_a["valid_fit"], 0) == 1) & (_num(base_a["mu_ed"], np.inf) <= 20.0)).astype(float)
    cl_a = np.array([inv_am.loc[pid, "subclass_19"] for pid in base_a.index.get_level_values("pair_id")])
    out["am187_blind"]["paired_vs_tiled"] = {}
    for comp in ("ocr_standalone", "pixel_band_adaptive", "blind_crop15", "blind_bot18", "blind_bot20"):
        ca = am_map[comp].set_index(["backbone", "pair_id"]).reindex(base_a.index)
        comp_acc = ((_num(ca["valid_fit"], 0) == 1) & (_num(ca["mu_ed"], np.inf) <= 20.0)).astype(float)
        out["am187_blind"]["paired_vs_tiled"][comp] = cluster_boot_diff(base_a_acc, comp_acc, cl_a)

    # 5-seed dense paired comparison (ocr_hybrid_tiled vs blind_bot18, consistent 10k MAGSAC iters, A31!)
    d7b_d = d7b[d7b["backbone"].isin(DENSE3)].copy()
    am_5s_dense = {}
    for bb in DENSE3:
        g = d7b_d[d7b_d["backbone"] == bb]
        gh = g[g["treatment"] == "ocr_hybrid_tiled"].set_index(["seed", "pair_id"]).sort_index()
        gb = g[g["treatment"] == "blind_bot18"].set_index(["seed", "pair_id"]).reindex(gh.index)
        yh = ((_num(gh["valid_fit"], 0) == 1) & (_num(gh["mu_ed"], np.inf) <= 20.0)).astype(float)
        yb = ((_num(gb["valid_fit"], 0) == 1) & (_num(gb["mu_ed"], np.inf) <= 20.0)).astype(float)
        cl_d = np.array([inv_am.loc[pid, "subclass_19"] for pid in gh.index.get_level_values("pair_id")])
        sr_h_by_s = [float(yh[gh.index.get_level_values("seed") == s].sum()) for s in range(5)]
        sr_b_by_s = [float(yb[gb.index.get_level_values("seed") == s].sum()) for s in range(5)]
        am_5s_dense[bb] = dict(
            tiled_sr_mean=round(float(np.mean(sr_h_by_s)), 2), tiled_sr_sd=round(float(np.std(sr_h_by_s, ddof=1)), 2),
            bot18_sr_mean=round(float(np.mean(sr_b_by_s)), 2), bot18_sr_sd=round(float(np.std(sr_b_by_s, ddof=1)), 2),
            paired_tiled_minus_bot18=cluster_boot_diff(yh, yb, cl_d),
        )
    out["am187_blind"]["dense_5seed_tiled_vs_bot18"] = am_5s_dense

    # --- 4. Synthetic 40 x 5 vendors (exact GT BML on Raw A9 + Tiled OCR-Hybrid A6 + Baselines A2!) ---
    # Extract mode suffix after `__`
    d7c["mode"] = d7c["treatment"].str.split("__").str[1]
    d6c_v = d6c[d6c["vendor"] != "interior_overlay"].copy()
    d6c_v["mode"] = d6c_v["treatment"].str.split("__").str[1]

    synth_map = {
        "raw": d7c[d7c["mode"] == "raw"],
        "ocr_hybrid_untiled": d6c_v[d6c_v["mode"] == "ocr_hybrid_crop"],
        "ocr_hybrid_tiled": d7c[d7c["mode"] == "ocr_hybrid_tiled"],
        "ocr_standalone": d7c[d7c["mode"] == "ocr_standalone"],
        "pixel_band_adaptive": d7c[d7c["mode"] == "pixel_band_adaptive"],
        "blind_crop15": d6c_v[d6c_v["mode"] == "blind_crop15"],
        "blind_bot18": d7c[d7c["mode"] == "blind_bot18"],
        "blind_bot20": d7c[d7c["mode"] == "blind_bot20"],
    }
    for k, df_k in synth_map.items():
        out["synth_40x5"][k] = _eval_locks(df_k, has_gt=True)
        # Also report 4 AF9628 wide panoramas vs 36 non-panorama pairs separately!
        af_m = df_k["pair_id"].str.contains("AF9628", na=False)
        out["synth_40x5"][f"{k}__af9628_4pairs"] = _eval_locks(df_k[af_m], has_gt=True)
        out["synth_40x5"][f"{k}__non_af9628_36pairs"] = _eval_locks(df_k[~af_m], has_gt=True)

    base_s = synth_map["ocr_hybrid_tiled"].set_index(["backbone", "pair_id", "vendor"]).sort_index()
    base_s_acc = ((_num(base_s["valid_fit"], 0) == 1) & (_num(base_s["mu_ed"], np.inf) <= 20.0)).astype(float)
    cl_s = base_s.index.get_level_values("pair_id").to_numpy()
    out["synth_40x5"]["paired_vs_tiled"] = {}
    out["synth_40x5"]["paired_vs_tiled_non_af9628"] = {}
    non_af_idx = ~base_s.index.get_level_values("pair_id").str.contains("AF9628", na=False)
    for comp in ("raw", "ocr_hybrid_untiled", "ocr_standalone", "pixel_band_adaptive", "blind_crop15", "blind_bot18", "blind_bot20"):
        cs = synth_map[comp].set_index(["backbone", "pair_id", "vendor"]).reindex(base_s.index)
        comp_acc = ((_num(cs["valid_fit"], 0) == 1) & (_num(cs["mu_ed"], np.inf) <= 20.0)).astype(float)
        out["synth_40x5"]["paired_vs_tiled"][comp] = cluster_boot_diff(base_s_acc, comp_acc, cl_s)
        out["synth_40x5"]["paired_vs_tiled_non_af9628"][comp] = cluster_boot_diff(base_s_acc[non_af_idx], comp_acc[non_af_idx], cl_s[non_af_idx])

    # Real 19 overlapping retained area (A2) & Active-5 summaries across all cohorts (A14, A15)
    out["real19_ret_area"] = {}
    for trt in ("raw", "ocr_hybrid_crop", "ocr_crop", "blind_crop15"):
        g19 = d6a[(d6a["overlap_status"] == "overlapping") & (d6a["treatment"] == trt)]
        ra_s = _num(g19["h_s_eff"], np.nan) / np.maximum(_num(g19["h_s"], 1.0), 1.0)
        ra_t = _num(g19["h_t_eff"], np.nan) / np.maximum(_num(g19["h_t"], 1.0), 1.0)
        out["real19_ret_area"][trt] = round(float(np.nanmean(0.5 * (ra_s + ra_t))), 4)

    out["active5_summaries"] = {
        "non_overlapping_24_raw": _eval_locks(n6_raw[n6_raw["backbone"].isin(ACTIVE5)], has_gt=False),
        "non_overlapping_24_tiled": _eval_locks(n7[(n7["treatment"] == "ocr_hybrid_tiled") & (n7["backbone"].isin(ACTIVE5))], has_gt=False),
        "contrast_gt_35_raw": _eval_locks(c6_raw[c6_raw["backbone"].isin(ACTIVE5)], has_gt=True),
        "contrast_gt_35_tiled": _eval_locks(c7[(c7["treatment"] == "ocr_hybrid_tiled") & (c7["backbone"].isin(ACTIVE5))], has_gt=True),
        "synth_40x5_raw": _eval_locks(synth_map["raw"][synth_map["raw"]["backbone"].isin(ACTIVE5)], has_gt=True),
        "synth_40x5_tiled": _eval_locks(synth_map["ocr_hybrid_tiled"][synth_map["ocr_hybrid_tiled"]["backbone"].isin(ACTIVE5)], has_gt=True),
        "am187_tiled": _eval_locks(am_map["ocr_hybrid_tiled"][am_map["ocr_hybrid_tiled"]["backbone"].isin(ACTIVE5)], has_gt=True),
    }

    # Strictly subclass-disjoint 40x5 live E2E screening (excluding BOTH 20 synthetic scenes AND the 1 shared subclass!)
    synth_am_pids = set(d7c[d7c["dataset"] == "amalgamatch"]["pair_id"].unique())
    synth_subclasses = set(inv_am.loc[list(synth_am_pids & set(inv_am.index)), "subclass_19"].unique())
    d7b_cal_base = d7b[(d7b["seed"] == 0) & (d7b["treatment"] == "ocr_hybrid_tiled")].copy()
    d7b_cal_base["subclass_19"] = d7b_cal_base["pair_id"].map(inv_am["subclass_19"])
    strict_cal = d7b_cal_base[~d7b_cal_base["subclass_19"].isin(synth_subclasses)].copy()
    strict_cal_n_pairs = int(strict_cal["pair_id"].nunique())
    strict_cal_n_sub = int(strict_cal["subclass_19"].nunique())

    # Derive strict subclass-disjoint 5%-FPR n_inl cutoffs per matcher
    strict_cuts = {}
    for bb in ALL6:
        gb = strict_cal[strict_cal["backbone"] == bb]
        vf = (_num(gb["valid_fit"], 0) == 1) & (gb["status"] == "ok")
        y = vf & (_num(gb["mu_ed"], np.inf) <= 20.0)
        sc = np.where(vf, _num(gb["n_inliers"], -np.inf), -np.inf)
        neg_sc = sc[~y]
        # 5% FPR cutoff = lowest threshold with empirical FPR <= 0.05 on negatives
        fin_neg = np.sort(neg_sc[np.isfinite(neg_sc)])
        if len(fin_neg) > 0:
            max_fp = int(math.floor(0.05 * len(neg_sc)))
            idx = len(fin_neg) - max_fp - 1
            thr = float(fin_neg[idx]) + 1e-6 if idx >= 0 else -np.inf
        else:
            thr = 0.0
        strict_cuts[bb] = round(thr, 2) if math.isfinite(thr) else None

    e2e_strict = {"cal_pairs": strict_cal_n_pairs, "cal_subclasses": strict_cal_n_sub, "cutoffs_fpr5": strict_cuts, "results": {}}
    for trt_k in ("ocr_hybrid_tiled", "blind_bot18", "blind_bot20"):
        df_t = synth_map[trt_k].copy()
        e2e_strict["results"][trt_k] = {}
        for grp_k, bb_list in (("all6", ALL6), ("active5", ACTIVE5)):
            g = df_t[df_t["backbone"].isin(bb_list)].copy()
            vf = (_num(g["valid_fit"], 0) == 1) & (g["status"] == "ok")
            y = vf & (_num(g["mu_ed"], np.inf) <= 20.0)
            sc = np.where(vf, _num(g["n_inliers"], -np.inf), -np.inf)
            thrs = np.array([strict_cuts[bb] if strict_cuts[bb] is not None else np.inf for bb in g["backbone"]])
            acc = vf & (sc >= thrs)
            gtb = _num(g["f_inl_gtbar_both"], 0.0)
            fl = _num(g["frame_lock_err_px"], np.inf)
            is_lock = (~y) & vf & ((gtb >= 0.50) | (fl <= 20.0))
            fp_lock = int((acc & is_lock).sum())
            tp = int((acc & y).sum())
            n_acc = int(acc.sum())
            n_pos = int(y.sum())
            n_neg = int((~y).sum())
            fp = n_acc - tp
            # Pair-cluster bootstrap on precision over accepted pairs
            pr_ci = cluster_boot_rate(y[acc].astype(int), g["pair_id"].to_numpy()[acc]) if n_acc > 0 else dict(rate=None, ci95=None)
            e2e_strict["results"][trt_k][grp_k] = dict(
                n_total=len(g), n_acc=n_acc, cov=round(n_acc / len(g), 4),
                tp=tp, n_pos=n_pos, recall=round(tp / max(n_pos, 1), 4),
                prec=pr_ci["rate"], prec_ci95=pr_ci["ci95"],
                fp_lock=fp_lock, ach_fpr=round(fp / max(n_neg, 1), 4),
            )
    out["synth_40x5"]["e2e_strict_subclass_disjoint"] = e2e_strict

    # --- 5. End-to-End Linux CPU Detector + GPU Matcher Runtime (A41) ---
    for trt in ("ocr_hybrid_tiled", "ocr_standalone", "pixel_band_adaptive"):
        sub_r = d7b[(d7b["seed"] == 0) & (d7b["treatment"] == trt) & (d7b["backbone"] == "minima_sp_lg")]
        ms_v = pd.to_numeric(sub_r["det_ms_total"], errors="coerce").dropna()
        out["runtime_linux"][f"det_pair_ms_{trt}"] = dict(
            med=round(float(ms_v.median()), 1) if len(ms_v) else None,
            p90=round(float(ms_v.quantile(0.90)), 1) if len(ms_v) else None,
        )
    for bb in ALL6:
        sub_g = d7b[(d7b["seed"] == 0) & (d7b["treatment"] == "ocr_hybrid_tiled") & (d7b["backbone"] == bb)]
        rt = pd.to_numeric(sub_g["runtime_fwd_s"], errors="coerce").dropna()
        out["runtime_linux"][f"gpu_fwd_s_{bb}"] = dict(
            med=round(float(rt.median()), 3) if len(rt) else None,
            p90=round(float(rt.quantile(0.90)), 3) if len(rt) else None,
        )

    return out


def analyze_table8_5seed_and_dense_inflation(v5: dict) -> dict:
    """Propagate 5-seed variance into Table 8 held-out AM operating points (A3, A31) + dense failure inlier inflation (A27)."""
    inv_am = pd.read_csv(RES_A7 / "amalgamatch_187_inventory.csv").set_index("pair_id")
    d7b = pd.concat([pd.read_csv(RES_A7 / f"arm7_{bb}_7b_am187.csv") for bb in ALL6], ignore_index=True)

    ops_v6 = {}
    dense_inflation = {}
    for bb in ALL6:
        g = d7b[(d7b["backbone"] == bb) & (d7b["treatment"] == "ocr_hybrid_tiled")].copy()
        g["subclass_19"] = g["pair_id"].map(inv_am["subclass_19"])
        g["split_19sub"] = g["pair_id"].map(inv_am["split_19sub"])
        seeds = sorted(g["seed"].unique().tolist())

        # Dense failure inlier inflation stats (all bar-free & remediated AM-187 seed-0 failures, A27!)
        g0 = g[g["seed"] == 0]
        vf0 = (_num(g0["valid_fit"], 0) == 1) & (g0["status"] == "ok")
        y0 = vf0 & (_num(g0["mu_ed"], np.inf) <= 20.0)
        fail0 = vf0 & (~y0)
        pos0 = y0
        inl_f = _num(g0["n_inliers"], 0.0)[fail0]
        inl_p = _num(g0["n_inliers"], 0.0)[pos0]
        dense_inflation[bb] = dict(
            n_valid_fail=int(fail0.sum()),
            fail_ninl_med=round(float(np.median(inl_f)), 1) if len(inl_f) else 0.0,
            fail_ninl_p90=round(float(np.quantile(inl_f, 0.90)), 1) if len(inl_f) else 0.0,
            fail_ninl_max=round(float(np.max(inl_f)), 1) if len(inl_f) else 0.0,
            pos_ninl_med=round(float(np.median(inl_p)), 1) if len(inl_p) else 0.0,
        )

        # Evaluate 5%-FPR calibration on 10 train subclasses -> 9 test subclasses across ALL available seeds!
        per_seed = []
        all_test_y, all_test_cl = [], []
        for sd in seeds:
            gs = g[g["seed"] == sd]
            cal = gs[gs["split_19sub"] == "train_10sub"]
            tst = gs[gs["split_19sub"] == "test_9sub"]
            vf_c = (_num(cal["valid_fit"], 0) == 1) & (cal["status"] == "ok")
            y_c = vf_c & (_num(cal["mu_ed"], np.inf) <= 20.0)
            sc_c = np.where(vf_c, _num(cal["n_inliers"], -np.inf), -np.inf)
            neg_c = sc_c[~y_c]
            fin_neg = np.sort(neg_c[np.isfinite(neg_c)])
            max_fp = int(math.floor(0.05 * len(neg_c)))
            idx = len(fin_neg) - max_fp - 1
            thr = float(fin_neg[idx]) + 1e-6 if idx >= 0 else -np.inf

            vf_t = (_num(tst["valid_fit"], 0) == 1) & (tst["status"] == "ok")
            y_t = vf_t & (_num(tst["mu_ed"], np.inf) <= 20.0)
            sc_t = np.where(vf_t, _num(tst["n_inliers"], -np.inf), -np.inf)
            acc = vf_t & (sc_t >= thr)
            n_acc = int(acc.sum())
            tp = int((acc & y_t).sum())
            fp = n_acc - tp
            n_pos = int(y_t.sum())
            n_neg = int((~y_t).sum())
            n_sub = int(tst.loc[acc, "subclass_19"].nunique()) if n_acc > 0 else 0
            per_seed.append(dict(
                seed=int(sd), thr=round(thr, 1), n_acc=n_acc, tp=tp, fp=fp, n_pos=n_pos,
                n_sub=n_sub, cov=n_acc / len(tst), prec=(tp / n_acc if n_acc else np.nan),
                fpr=fp / max(n_neg, 1),
            ))
            if n_acc > 0:
                all_test_y.append(y_t[acc].astype(int))
                all_test_cl.append(tst.loc[acc, "subclass_19"].to_numpy(str))

        # Joint seed x subclass bootstrap CI on precision (A3, A31!)
        if all_test_y:
            y_cat = np.concatenate(all_test_y)
            cl_cat = np.concatenate(all_test_cl)
            ci_info = cluster_boot_rate(y_cat, cl_cat)
        else:
            ci_info = dict(rate=None, ci95=None, ci_unit="none", n_pairs=0, n_clusters=0)

        precs = [r["prec"] for r in per_seed if not math.isnan(r["prec"])]
        ops_v6[bb] = dict(
            n_seeds=len(seeds),
            acc_mean=round(float(np.mean([r["n_acc"] for r in per_seed])), 1),
            tp_mean=round(float(np.mean([r["tp"] for r in per_seed])), 1),
            pos_mean=round(float(np.mean([r["n_pos"] for r in per_seed])), 1),
            cov_mean=round(float(np.mean([r["cov"] for r in per_seed])), 4),
            cov_sd=round(float(np.std([r["cov"] for r in per_seed], ddof=1)), 4) if len(seeds) > 1 else 0.0,
            fpr_mean=round(float(np.mean([r["fpr"] for r in per_seed])), 4),
            fpr_sd=round(float(np.std([r["fpr"] for r in per_seed], ddof=1)), 4) if len(seeds) > 1 else 0.0,
            prec_mean=round(float(np.mean(precs)), 4) if precs else None,
            prec_sd=round(float(np.std(precs, ddof=1)), 4) if len(precs) > 1 else 0.0,
            n_acc_subclasses_mean=round(float(np.mean([r["n_sub"] for r in per_seed])), 1),
            prec_ci95_cluster=ci_info["ci95"],
            prec_ci_unit=ci_info["ci_unit"],
            per_seed=per_seed,
        )
    return dict(am_test_5seed_ops=ops_v6, dense_failure_inlier_inflation=dense_inflation)


def generate_v6_tables_md(m: dict) -> str:
    L = ["# Auto-Generated v6 Tables (from results/immi_v6_reanalysis.json)\n"]

    # --- TABLE 4 (Merged Phenomenon & Remediation with Retained Area + Paired CIs, A2/A6/A9/A23) ---
    L.append("## Table 4 (Merged Phenomenon & End-to-End Remediation Across All 6 Matchers)\n")
    L.append("| Cohort & Remediation | Runs | Ret. Area | Near-ID Int. | Frame Locks | Banner-Mask Locks | Union Locks | Accurate (≤20 px) | Paired Δ vs. Tiled OCR-Hybrid [95% CI] |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    r6a_ov = m["v5"]["arm6_6a_real"]["by_split_treatment"]["all6"]["overlapping"]
    for lbl, k in [
        ("Real 3-vendor overlapping (19 pairs) — Raw", "raw"),
        ("Real 3-vendor overlapping — OCR-Hybrid Crop", "ocr_hybrid_crop"),
        ("Real 3-vendor overlapping — Standalone OCR Crop", "ocr_crop"),
        ("Real 3-vendor overlapping — Blind Bottom-15% Crop", "blind_crop15"),
    ]:
        d = r6a_ov[k]
        L.append(f"| {lbl} | {d['n']} | — | {d['near_id_interior']} | — | {d['bml']} | {d['bml']} (BML) | N/A | — |")

    rem = m["arm7_remediation"]
    def _pdelta(pd_dict: dict | None) -> str:
        if not pd_dict or pd_dict.get("ci95") is None:
            return "—"
        return f"{100*pd_dict['delta']:+.1f} pp [{100*pd_dict['ci95'][0]:+.1f}, {100*pd_dict['ci95'][1]:+.1f}]"

    for lbl, k in [
        ("Real 4-vendor non-overlapping (24 pairs) — Raw", "raw"),
        ("Real 4-vendor non-overlapping — Tiled OCR-Hybrid", "ocr_hybrid_tiled"),
        ("Real 4-vendor non-overlapping — Standalone OCR", "ocr_standalone"),
        ("Real 4-vendor non-overlapping — Adaptive Pixel-Band", "pixel_band_adaptive"),
        ("Real 4-vendor non-overlapping — Blind Bottom-15%", "blind_crop15"),
        ("Real 4-vendor non-overlapping — Blind Bottom-18%", "blind_bot18"),
        ("Real 4-vendor non-overlapping — Blind Bottom-20%", "blind_bot20"),
    ]:
        d = rem["non_overlapping_24"][k]
        ra = f"{100*d['ret_area_mean']:.1f}%" if d["ret_area_mean"] else "—"
        L.append(f"| {lbl} | {d['n']} | {ra} | — | {d['frame']} | {d['bml']} | {d['union']} | N/A | — |")

    for cohort_lbl, ck, keys in [
        ("Contrast-perturbed 5-vendor GT (35 pairs)", "contrast_gt_35",
         [("Raw", "raw"), ("Tiled OCR-Hybrid", "ocr_hybrid_tiled"), ("Standalone OCR", "ocr_standalone"),
          ("Adaptive Pixel-Band", "pixel_band_adaptive"), ("Blind Bottom-15%", "blind_crop15"),
          ("Blind Bottom-18%", "blind_bot18"), ("Blind Bottom-20%", "blind_bot20")]),
        ("AmalgaMatch-187 (blind)", "am187_blind",
         [("Tiled OCR-Hybrid", "ocr_hybrid_tiled"), ("Standalone OCR", "ocr_standalone"),
          ("Adaptive Pixel-Band", "pixel_band_adaptive"), ("Blind Bottom-15%", "blind_crop15"),
          ("Blind Bottom-18%", "blind_bot18"), ("Blind Bottom-20%", "blind_bot20")]),
        ("Synthetic 40 × 5 vendors (exact GT BML)", "synth_40x5",
         [("Raw (exact GT BML)", "raw"), ("Untiled OCR-Hybrid (640 px)", "ocr_hybrid_untiled"),
          ("Tiled OCR-Hybrid (v6)", "ocr_hybrid_tiled"), ("Standalone OCR", "ocr_standalone"),
          ("Adaptive Pixel-Band", "pixel_band_adaptive"), ("Blind Bottom-15%", "blind_crop15"),
          ("Blind Bottom-18%", "blind_bot18"), ("Blind Bottom-20%", "blind_bot20")]),
    ]:
        for tlbl, tk in keys:
            d = rem[ck][tk]
            ra = f"{100*d['ret_area_mean']:.1f}%" if d["ret_area_mean"] else "—"
            acc = f"{d['sr']}/{d['n']} ({100*d['sr_rate']:.1f}%)"
            pds = "Reference" if tk == "ocr_hybrid_tiled" else _pdelta(rem[ck]["paired_vs_tiled"].get(tk))
            L.append(f"| {cohort_lbl} — {tlbl} | {d['n']} | {ra} | — | {d['frame']} | {d['bml']} | {d['union']} | {acc} | {pds} |")
    L.append("")

    # --- TABLE 5 (Clean 498-file partition with separate Band & Any + Adaptive + Tiled OCR-Hybrid) ---
    L.append("## Table 5 (498-Micrograph Five-Vendor Detection Benchmark)\n")
    L.append("| File Cohort | Files (TIFF / Other) | Vendor Headers | Pixel-Band (14% cap) Band | Pixel-Band (14% cap) Any | Adaptive Band (24%) | Standalone OCR | Tiled OCR-Hybrid (Ref. / FB) | Tiled Raw Err Med / Max (px) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in m["table5_498"]["rows"]:
        clip_s = f" ({r['v2_clipped']} clipped)" if r["v2_clipped"] else ""
        em = f"{r['tiled_err_med']:.1f} / {r['tiled_err_max']:.1f}" if r["tiled_err_med"] is not None else "—"
        L.append(
            f"| {r['label']} | {r['n']} ({r['n_tiff']} / {r['n_other']}) | {r['hdr']}/{r['n']} | "
            f"{r['v2_band']}/{r['n']}{clip_s} | {r['v2_any']}/{r['n']} | {r['adap']}/{r['n']} | "
            f"{r['ocr']}/{r['n']} | {r['tiled']}/{r['n']} ({r['tiled_ref']} / {r['tiled_fb']}) | {em} |"
        )
    L.append("")

    # --- TABLE 8 (5-Seed Propagated Per-Matcher Operating Points + Explicit CI Sampling Units + Runtime) ---
    L.append("## Table 8 (Per-Matcher Held-Out AmalgaMatch Operating Points, External-58 Transfer, & Runtime)\n")
    L.append("| Matcher (Seeds) | AM Test Prec [Cluster 95% CI] | AM Cov (±SD) / Ret. Pos | AM Acc. Subclasses | AM Ach. FPR | Ext-58 Prec [Cluster 95% CI] | Ext-58 Med / P90 Err (µm) | GPU Med (s) |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    t8 = m["table8_5seed"]["am_test_5seed_ops"]
    ops5 = m["v5"]["arm6_6e"]["e2e_operating_points"]
    ces5 = m["v5"]["arm6_6e"]["continuous_errors"]
    rt = m["arm7_remediation"]["runtime_linux"]
    for bb in ALL6:
        o = t8[bb]
        ex = ops5[bb]["ext58_transfer_fpr5"]
        ce = ces5[bb].get("ext_58", {})
        pr_s = f"{100*o['prec_mean']:.1f}% [{100*o['prec_ci95_cluster'][0]:.1f}–{100*o['prec_ci95_cluster'][1]:.1f}%]" if (o["prec_mean"] is not None and o["prec_ci95_cluster"]) else "—"
        cov_s = f"{100*o['cov_mean']:.1f}%" + (f" ± {100*o['cov_sd']:.1f}%" if o["n_seeds"] > 1 else "") + f" / {o['tp_mean']:.1f}/{o['pos_mean']:.1f}"
        ex_s = f"{100*ex['precision']:.1f}% [{100*ex['precision_ci95'][0]:.1f}–{100*ex['precision_ci95'][1]:.1f}%]" if (ex["precision"] is not None and ex["precision_ci95"]) else "—"
        um_s = f"{ce['med_um']:.2f} / {ce['p90_um']:.2f}" if "med_um" in ce else "—"
        L.append(
            f"| {BB_LABEL[bb]} ({o['n_seeds']}s) | {pr_s} | {cov_s} | {o['n_acc_subclasses_mean']:.1f}/9 | "
            f"{100*o['fpr_mean']:.1f}% | {ex_s} | {um_s} | {rt[f'gpu_fwd_s_{bb}']['med']:.2f} |"
        )
    L.append("")
    return "\n".join(L)


def refresh_am187_inventory_and_extra_audits(v5: dict) -> dict:
    """Update amalgamatch_187_inventory.csv with v6 tiled OCR-hybrid flags & consolidate extra forensic audits."""
    inv_p = RES_A7 / "amalgamatch_187_inventory.csv"
    inv = pd.read_csv(inv_p)
    d7_sp = pd.read_csv(RES_A7 / "arm7_minima_sp_lg_7b_am187.csv")
    d7_t = d7_sp[(d7_sp["seed"] == 0) & (d7_sp["treatment"] == "ocr_hybrid_tiled")].set_index("pair_id")
    inv["ocr_hybrid_det_s"] = [int(d7_t.loc[p, "det_flag_s"]) for p in inv["pair_id"]]
    inv["ocr_hybrid_det_t"] = [int(d7_t.loc[p, "det_flag_t"]) for p in inv["pair_id"]]
    inv["ocr_hybrid_cropped"] = ((inv["ocr_hybrid_det_s"] == 1) | (inv["ocr_hybrid_det_t"] == 1)).astype(int)
    for stale_c in ("ocr_hybrid_cropped_src", "ocr_hybrid_cropped_tgt", "ocr_hybrid_cropped_any"):
        if stale_c in inv.columns:
            inv = inv.drop(columns=[stale_c])
    inv.to_csv(inv_p, index=False)
    crop_by_cls = {k: dict(count=int(len(g)), cropped=int(g["ocr_hybrid_cropped"].sum())) for k, g in inv.groupby("overlay_class")}

    # Per-matcher x per-vendor raw locks (A15)
    d6a = pd.concat([pd.read_csv(RES_A6 / f"arm6_{bb}_6a_real.csv") for bb in ALL6], ignore_index=True)
    d6b = pd.concat([pd.read_csv(RES_A6 / f"arm6_{bb}_6b_cgt_edge.csv") for bb in ALL6], ignore_index=True)
    pm_pv = {}
    for cname, df_c, is_ov, has_gt in [
        ("real19_ov", d6a[(d6a["overlap_status"] == "overlapping") & (d6a["treatment"] == "raw")], True, False),
        ("real24_nonov", d6a[(d6a["overlap_status"] == "non_overlapping") & (d6a["treatment"] == "raw")], False, False),
        ("cgt35", d6b[(d6b["module"] == "6b_cgt") & (d6b["treatment"] == "raw")], False, True),
    ]:
        mat = {}
        for bb in ALL6:
            mat[bb] = {}
            for vnd, gv in df_c[df_c["backbone"] == bb].groupby("vendor"):
                vf = (_num(gv["valid_fit"], 0) == 1) & (gv["status"] == "ok")
                gtb = _num(gv["f_inl_gtbar_both"], 0.0) >= 0.50
                fl = _num(gv["frame_lock_err_px"], np.inf) <= 20.0
                if has_gt:
                    lk = int((vf & (_num(gv["mu_ed"], np.inf) > 20.0) & (gtb | fl)).sum())
                elif is_ov:
                    lk = int((vf & gtb).sum())
                else:
                    lk = int((vf & (gtb | fl)).sum())
                mat[bb][vnd] = f"{lk}/{len(gv)}"
        pm_pv[cname] = mat

    # Full 5-seed Velox-67 paired CIs (seed 0 from arm4_4a + seeds 1..4 from arm4_4c, A2)
    RES_A4 = ROOT / "results" / "arm4"
    velox67_5s = {}
    for bb in DENSE3:
        d4a = pd.read_csv(RES_A4 / f"arm4_{bb}_4a.csv")
        d4a = d4a[(d4a["dataset"] == "amalgamatch") & (d4a["pair_id"].str.contains("MoTaTiZrHf|C103", na=False))].copy()
        d4a["seed"] = 0
        d4c = pd.read_csv(RES_A4 / f"arm4_{bb}_4c.csv")
        d4c = d4c[d4c["pair_id"].str.contains("MoTaTiZrHf|C103", na=False)].copy()
        comb = pd.concat([d4a, d4c], ignore_index=True)
        gc = comb[comb["treatment"] == "exact_crop"].drop_duplicates(["seed", "pair_id"]).set_index(["seed", "pair_id"]).sort_index()
        gr = comb[comb["treatment"] == "raw"].drop_duplicates(["seed", "pair_id"]).set_index(["seed", "pair_id"]).reindex(gc.index)
        gf = comb[comb["treatment"] == "exact_inpaint"].drop_duplicates(["seed", "pair_id"]).set_index(["seed", "pair_id"]).reindex(gc.index)
        yc = ((_num(gc["valid_fit"], 0) == 1) & (_num(gc["mu_ed"], np.inf) <= 20.0)).astype(float)
        yr = ((_num(gr["valid_fit"], 0) == 1) & (_num(gr["mu_ed"], np.inf) <= 20.0)).astype(float)
        ym = (_num(gr["mask_mu_ed"], np.inf) <= 20.0).astype(float)
        yf = ((_num(gf["valid_fit"], 0) == 1) & (_num(gf["mu_ed"], np.inf) <= 20.0)).astype(float)
        cl = gc.index.get_level_values("pair_id").to_numpy()
        velox67_5s[bb] = dict(
            n_seeds=int(gc.index.get_level_values("seed").nunique()),
            n_pairs=int(len(np.unique(cl))),
            crop_minus_raw=cluster_boot_diff(yc, yr, cl),
            crop_minus_mask=cluster_boot_diff(yc, ym, cl),
            crop_minus_fill=cluster_boot_diff(yc, yf, cl),
        )

    # Full External-58 neural vs classical paired CIs (using official v5_classical_sift_akaze.csv + loc2 ntnu_classical)
    d_cl = pd.read_csv(RES_A6 / "v5_classical_sift_akaze.csv")
    loc2 = json.loads((RES_A6 / "v5_local_diagnostics_ext.json").read_text(encoding="utf-8"))
    d_cl_ext = d_cl[(d_cl["dataset"] == "external") & (d_cl["cond"] == "raw")][["pair_id", "group", "method", "valid_fit", "mu_pct"]].copy()
    d_cl_ext["acc1p"] = ((_num(d_cl_ext["valid_fit"], 0) == 1) & (_num(d_cl_ext["mu_pct"], np.inf) <= 1.0)).astype(float)
    ntnu_rows = [dict(pair_id=r["pair_id"], group="B_anes", method=r["method"], acc1p=float(r["sr1p"])) for r in loc2["ntnu_classical"]]
    d_cl58 = pd.concat([d_cl_ext[["pair_id", "group", "method", "acc1p"]], pd.DataFrame(ntnu_rows)], ignore_index=True)
    d6_ref = pd.read_csv(RES_A6 / "arm6_minima_sp_lg_6e_tau.csv")
    d6_ref_ex = d6_ref[(d6_ref["dataset"].str.contains("ext", case=False, na=False)) & (d6_ref["tau_fit_name"].str.contains("5p5|5.5", na=False)) & (d6_ref["tau_qc_name"].str.contains("coup", na=False))]
    cl_map = dict(zip(d6_ref_ex["pair_id"], d6_ref_ex["cluster"]))
    d_cl58["cluster"] = d_cl58["pair_id"].map(cl_map)
    ext58_paired = {}
    for bb in ACTIVE5:
        d6e = pd.read_csv(RES_A6 / f"arm6_{bb}_6e_tau.csv")
        d6e_ex = d6e[(d6e["dataset"].str.contains("ext", case=False, na=False)) & (d6e["tau_fit_name"].str.contains("5p5|5.5", na=False)) & (d6e["tau_qc_name"].str.contains("coup", na=False))].copy()
        d6e_ex["acc1p"] = ((_num(d6e_ex["valid_fit"], 0) == 1) & (_num(d6e_ex["mu_ed_pct_diag"], np.inf) <= 1.0)).astype(float)
        neu_pp = d6e_ex.groupby("pair_id")["acc1p"].mean()
        ext58_paired[bb] = {}
        for sub_name, is_nist in [("NIST41", True), ("CM17", False)]:
            ext58_paired[bb][sub_name] = {}
            for cm in ("sift", "akaze"):
                sub_cl = d_cl58[(d_cl58["method"] == cm) & ((d_cl58["group"] == "NIST") == is_nist)].set_index("pair_id")
                neu_y = neu_pp.reindex(sub_cl.index).fillna(0.0).to_numpy()
                ext58_paired[bb][sub_name][f"minus_{cm}"] = cluster_boot_diff(neu_y, sub_cl["acc1p"].to_numpy(), sub_cl["cluster"].to_numpy())

    # SIFT frame-lock vs f_border12 reconciliation (A1)
    sift_audit = {}
    for cond in ("raw", "exact_crop"):
        s = d_cl[(d_cl["dataset"] == "amalgamatch") & (d_cl["method"] == "sift") & (d_cl["cond"] == cond)]
        vf = _num(s["valid_fit"], 0) == 1
        inacc = vf & (_num(s["mu_ed"], np.inf) > 20.0)
        fl = inacc & (_num(s["frame_lock_err_px"], np.inf) <= 20.0)
        fb = inacc & (_num(s["f_border_12"], 0.0) > 0.50)
        sift_audit[cond] = dict(frame_locks=int(fl.sum()), fb12_gt50=int(fb.sum()), union=int((fl | fb).sum()))

    # LTT exact threshold trace on MINIMA-RoMa LOGO 20px + 29-pair CP bound (A29)
    ltt_audit = dict(min_n_zero_err_alpha10_delta05=29, cp_ub_n28_k0=0.1015, cp_ub_n29_k0=0.0981)
    d4_mr = pd.read_csv(RES_A4 / "arm4_minima_roma_4a.csv")
    d4_mr = d4_mr[d4_mr["dataset"] == "amalgamatch"].copy()
    ec_mr = d4_mr[d4_mr["treatment"] == "exact_crop"]
    rw_mr = d4_mr[(d4_mr["treatment"] == "raw") & (~d4_mr["pair_id"].isin(ec_mr["pair_id"]))]
    dfc = pd.concat([ec_mr, rw_mr], ignore_index=True)
    fb_col = "border_inlier_frac" if "border_inlier_frac" in dfc.columns else "f_border_12"
    dfc["s_g"] = _num(dfc["s1"], 0.0) * np.sqrt(np.clip(_num(dfc["hull_area_tgt_frac"], 0.0), 0.0, 1.0)) * (1.0 - np.clip(_num(dfc[fb_col], 1.0), 0.0, 1.0))
    dfc["acc20"] = (_num(dfc["valid_fit"], 0) == 1) & (_num(dfc["mu_ed"], np.inf) <= 20.0)
    ltt_audit["minima_roma_group_neg_max_sg"] = {
        gn: round(float(gg[~gg["acc20"]]["s_g"].max()), 4) for gn, gg in dfc.groupby("group")
    }

    return dict(
        am187_tiled_crop_by_class=crop_by_cls,
        per_matcher_x_vendor_raw=pm_pv,
        velox67_5seed_paired=velox67_5s,
        ext58_neural_vs_classical=ext58_paired,
        sift_frame_vs_fb12=sift_audit,
        ltt_audit=ltt_audit,
    )


def main() -> None:
    v5 = json.loads((ROOT / "results" / "immi_v5_reanalysis.json").read_text(encoding="utf-8"))
    loc = json.loads((RES_A7 / "v6_local_diagnostics.json").read_text(encoding="utf-8"))

    master = dict(
        arm7_integrity=verify_arm7_integrity(),
        table5_498=analyze_table5_498(),
        arm7_remediation=analyze_arm7_remediation_and_paired_cis(v5, loc),
        table8_5seed=analyze_table8_5seed_and_dense_inflation(v5),
        extra_v6_audits=refresh_am187_inventory_and_extra_audits(v5),
        local_v6=loc,
        v5=v5,
    )
    OUT_JSON.write_text(json.dumps(master, indent=2), encoding="utf-8")
    md_txt = generate_v6_tables_md(master)
    OUT_MD.write_text(md_txt, encoding="utf-8")
    print(f"Wrote {OUT_JSON} ({OUT_JSON.stat().st_size:,} bytes) and {OUT_MD} ({OUT_MD.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
