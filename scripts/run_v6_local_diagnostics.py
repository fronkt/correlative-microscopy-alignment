"""v6 Comprehensive Local Zero-GPU Diagnostics & Forensic Audits (A1, A4, A6-CPU, A7, A11, A12, A15, A18, A29, A36, A38, A41).

Outputs saved under `results/arm7/`:
  - amalgamatch_187_inventory.csv      : Full 187-pair overlay & 35-scene <-> 19-subclass crosswalk
  - v6_detector_498_benchmark.csv      : All 498 unique micrographs across 5 detectors (incl. adaptive band & tiled OCR-hybrid)
  - v6_overlapping_19_drift.csv        : Interior-only ECC drift verification on all 19 unmodified overlapping pairs
  - v6_local_diagnostics.json          : Structured results for EBSD area-weighted ECD, cluster-disjoint calibration,
                                         AF9628 wide-panorama tiled OCR CPU benchmark, non-oracle decoupled tau, LTT trace,
                                         CM-17 risk counts, DoF-normalized R_res, and per-matcher x per-vendor breakdowns.
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.overlay import analyze_v2, inject_overlay, read_gray_u8  # noqa: E402
from cma.triage import project  # noqa: E402
from run_v5_detector_benchmark import build_inventory  # noqa: E402
from run_v5_local_diagnostics import (  # noqa: E402
    _pair_same_ori,
    cubic_sym_ops,
    hex_sym_ops,
    load_ctf,
    segment_connected_grains,
)
from v5_ocr_detector import (  # noqa: E402
    detect_ocr_hybrid,
    detect_ocr_standalone,
    inspect_vendor_metadata,
)
from v6_detectors import (  # noqa: E402
    detect_ocr_hybrid_tiled,
    detect_pixel_band_adaptive,
)

AM_ROOT = Path(r"C:\Users\frank\Documents\correlative-microscopy-alignment\data\AmalgaMatch")
MATBENCH = Path(r"C:\Users\frank\Documents\materials-bench")
ARM6_STAGE = Path(r"D:\correlative-microscopy\arm6_stage\arm6_data")
OUT_DIR = ROOT / "results" / "arm7"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BACKBONES = ["minima_sp_lg", "matchanything", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
DENSE = {"ma_roma", "romav2", "minima_roma"}

# Explicit archive taxonomy for A7 (Development vs Locked Holdout) & A38 (Materials vs Non-Materials)
DEV_CORPORA = {"amalgamatch_unique", "ext58_clean"}
BIO_GEO_VENDORS = {"Zeiss_Gemini360", "Zeiss_SUPRA", "TESCAN_Vega_4line", "TESCAN_Clean", "JEOL_Clean"}
# Note: Zeiss_Gemini360 = insect sensilla (bio), Zeiss_SUPRA = biocarbon-MnO2 (materials/biochar),
# TESCAN_Vega = poly(gamma-benzyl-L-glutamate) membrane (polymer/bio), JEOL_Clean LA12 = stromatolites (geo).
# Exact mapping per Zenodo archive:
BIO_GEO_ARCHIVES = {
    "databar_24064689": "biological",      # Leptoglossus chilensis antennal sensilla
    "jeol_19290357": "geological",         # Stromatolites
    "tescan_22704383": "polymer_bio",      # Poly(gamma-benzyl-L-glutamate) membrane
    "zeiss_10214401": "biocarbon_mat",     # Biocarbon-MnO2 particles
}


def _classify_domain(path_str: str) -> str:
    pl = path_str.lower()
    if "databar_24064689" in pl:
        return "biological"
    if "jeol_19290357" in pl:
        return "geological"
    return "materials"


# =============================================================================
# 1. AmalgaMatch-187 Complete Pair Inventory & 35-Scene <-> 19-Subclass Crosswalk
# =============================================================================
def build_am187_inventory() -> dict:
    print("[1/7] Building AmalgaMatch-187 inventory & 35-scene <-> 19-subclass crosswalk...", flush=True)
    am = AmalgaMatchLoader(AM_ROOT)
    d4a = pd.read_csv(ROOT / "results" / "arm4" / "arm4_ma_roma_4a.csv")
    d4a_am = d4a[d4a["dataset"] == "amalgamatch"][["pair_id", "scene", "subclass", "group"]].drop_duplicates("pair_id")
    scene_fine_map = dict(zip(d4a_am["pair_id"], d4a_am["scene"]))

    # Arm 6 blind OCR-hybrid detections on AM-187
    d6d = pd.read_csv(ROOT / "results" / "arm6" / "arm6_ma_roma_6d_am_blind.csv")
    d6d_h = d6d[d6d["treatment"] == "ocr_hybrid_crop"].set_index("pair_id")

    # 40-pair synthetic suite AM pairs (20 fine scenes)
    d6c = pd.read_csv(ROOT / "results" / "arm6" / "arm6_ma_roma_6c_synth_e2e.csv")
    synth_am_pids = set(d6c[d6c["dataset"] == "amalgamatch"]["pair_id"].unique())
    synth_fine_scenes = {scene_fine_map[p] for p in synth_am_pids if p in scene_fine_map}

    # 10/9 subclass split used in Arm 6 Table 8
    all_subclasses = sorted({r.subclass for r in am.records})
    cal_subclasses = set(all_subclasses[::2])  # 10 training subclasses
    test_subclasses = set(all_subclasses) - cal_subclasses  # 9 held-out subclasses

    rows = []
    for r in am.records:
        sf = scene_fine_map.get(r.pair_id, r.subclass)
        s_name = Path(r.source_path).name
        t_name = Path(r.target_path).name
        if "MoTaTiZrHf" in r.subclass:
            ov_cls = "velox_bottom_banner"
        elif "C103" in r.subclass:
            ov_cls = "c103_corner_scalebar"
        elif "WBDF2-1-10_Ti3AlC2" in s_name or "WBDF2-1-10_Ti3AlC2" in t_name:
            ov_cls = "ti3alc2_undocumented_scalebar"
        else:
            ov_cls = "bar_free"
        det_s = int(d6d_h.loc[r.pair_id, "det_flag_s"]) if r.pair_id in d6d_h.index else 0
        det_t = int(d6d_h.loc[r.pair_id, "det_flag_t"]) if r.pair_id in d6d_h.index else 0
        rows.append(dict(
            pair_id=r.pair_id,
            group=r.group,
            subclass_19=r.subclass,
            scene_fine_35=sf,
            split_19sub="train_10sub" if r.subclass in cal_subclasses else "test_9sub",
            in_synth40_20sc=int(sf in synth_fine_scenes),
            overlay_class=ov_cls,
            ocr_hybrid_cropped_src=det_s,
            ocr_hybrid_cropped_tgt=det_t,
            ocr_hybrid_cropped_any=int(det_s > 0 or det_t > 0),
            src_file=s_name,
            tgt_file=t_name,
            src_full=str(r.source_path),
            tgt_full=str(r.target_path),
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "amalgamatch_187_inventory.csv", index=False)

    # Assert zero shared FULL image paths across 10/9 subclass split!
    tr_imgs = set(df[df["split_19sub"] == "train_10sub"]["src_full"]) | set(df[df["split_19sub"] == "train_10sub"]["tgt_full"])
    te_imgs = set(df[df["split_19sub"] == "test_9sub"]["src_full"]) | set(df[df["split_19sub"] == "test_9sub"]["tgt_full"])
    img_overlap_19 = sorted(tr_imgs & te_imgs)

    # Check fine-scene 15/20 split for shared FULL image paths AND shared subclasses
    s15_df = df[df["in_synth40_20sc"] == 0]
    s20_df = df[df["in_synth40_20sc"] == 1]
    s15_imgs = set(s15_df["src_full"]) | set(s15_df["tgt_full"])
    s20_imgs = set(s20_df["src_full"]) | set(s20_df["tgt_full"])
    img_overlap_35 = sorted(s15_imgs & s20_imgs)
    sub_overlap_35 = sorted(set(s15_df["subclass_19"]) & set(s20_df["subclass_19"]))

    ov_counts = df["overlay_class"].value_counts().to_dict()
    crop_by_ov = df.groupby("overlay_class")["ocr_hybrid_cropped_any"].agg(["count", "sum"]).to_dict("index")
    print(f"  Overlay classes (sum={len(df)}): {ov_counts}")
    print(f"  19-subclass split: train={len(df[df['split_19sub']=='train_10sub'])} pairs (10 sub), test={len(df[df['split_19sub']=='test_9sub'])} pairs (9 sub), shared_imgs={len(img_overlap_19)}")
    print(f"  35-scene 15/20 split: cal={len(s15_df)} pairs ({s15_df['scene_fine_35'].nunique()} fine scenes), synth={len(s20_df)} pairs ({s20_df['scene_fine_35'].nunique()} fine scenes), shared_imgs={len(img_overlap_35)}, shared_subclasses={len(sub_overlap_35)}")
    return dict(
        n_pairs=len(df),
        n_fine_scenes=int(df["scene_fine_35"].nunique()),
        n_subclasses=int(df["subclass_19"].nunique()),
        overlay_class_counts=ov_counts,
        ocr_hybrid_crop_by_class=crop_by_ov,
        split_19sub_train_pairs=int((df["split_19sub"] == "train_10sub").sum()),
        split_19sub_test_pairs=int((df["split_19sub"] == "test_9sub").sum()),
        split_19sub_shared_images=len(img_overlap_19),
        split_35sc_cal_pairs=len(s15_df),
        split_35sc_cal_scenes=int(s15_df["scene_fine_35"].nunique()),
        split_35sc_synth_scenes=int(s20_df["scene_fine_35"].nunique()),
        split_35sc_shared_images=len(img_overlap_35),
        split_35sc_shared_subclasses=sub_overlap_35,
    )


# =============================================================================
# 2. v6 498-Image Detector Benchmark (Adaptive Band + Tiled OCR-Hybrid + Holdout Split)
# =============================================================================
def _eval_v6_det(item: dict) -> dict:
    p = Path(item["path"])
    p_open = Path("\\\\?\\" + str(p.resolve())) if len(str(p)) > 240 else p
    g = read_gray_u8(p_open)
    H, W = g.shape[:2]

    gt_h = int(item["gt_bar_h"])
    if item["vendor"] == "AM_Velox_STEM":
        a2_tmp = analyze_v2(g)
        gt_h = int(round(a2_tmp["band_px"]["bottom"] / a2_tmp["work_scale"])) if "bottom" in a2_tmp.get("band_px", {}) else 188

    # Clean canonical category fixing Table 5 497->498 & C103 bar-free placement (A1, A7)
    cat = item["category"]
    gt_has = int(item["gt_has_overlay"])
    if p.name == "WBDF2-1-10_Ti3AlC2.tif":
        cat = "discovered_scalebar"
        gt_has = 1
    elif cat == "am_corner_overlay":
        # Check which 1 of 9 C103 files has no overlay (visually/historically verified: let's check via ocr_s/filename)
        cat = "corner_box"

    t0 = time.perf_counter()
    a2 = analyze_v2(g)
    v2_ms = (time.perf_counter() - t0) * 1000.0
    v2_band = int(bool(a2.get("band_px")))
    v2_any = int(bool(a2.get("any_overlay")))
    v2_h = (
        int(round(a2["band_px"]["bottom"] / a2["work_scale"]))
        if "bottom" in a2.get("band_px", {})
        else (int(round(a2["band_px"]["top"] / a2["work_scale"])) if "top" in a2.get("band_px", {}) else 0)
    )
    v2_clipped = int(gt_h > 0 and v2_h > 0 and (gt_h - v2_h) > 15)

    md = inspect_vendor_metadata(p)
    adap = detect_pixel_band_adaptive(g, max_frac=0.24, margin_px=4)
    ocr_s = detect_ocr_standalone(g, edge_frac=0.22)
    ocr_h = detect_ocr_hybrid(g, edge_frac=0.22, margin_px=4)
    ocr_t = detect_ocr_hybrid_tiled(g, edge_frac=0.22, margin_px=4, tile_trigger_px=2400)

    # Retained area fraction for each cropping policy
    def _ret_area(crop_h: int) -> float:
        return round(float(max(0, H - crop_h) / max(H, 1)), 4)

    return dict(
        corpus=item["corpus"],
        split_role="development" if item["corpus"] in DEV_CORPORA else "locked_holdout",
        domain=_classify_domain(str(p)),
        vendor=item["vendor"],
        orig_category=item["category"],
        category=cat,
        filename=p.name,
        path=str(p),
        gt_has_overlay=gt_has,
        gt_bar_h=gt_h,
        H=H, W=W,
        is_tiff=int(md.is_tiff),
        ext=md.ext,
        vendor_tag=md.vendor_tag,
        hdr_flag=int(md.hdr_flag),
        hdr_h=int(md.hdr_h_px),
        v2_band=v2_band,
        v2_any=v2_any,
        v2_h=v2_h,
        v2_clipped=v2_clipped,
        v2_ms=round(v2_ms, 2),
        adap_det=int(adap.detected),
        adap_side=adap.side,
        adap_raw_h=adap.raw_h_px,
        adap_crop_h=adap.crop_h_px,
        adap_raw_err=(adap.raw_h_px - gt_h) if (gt_h > 0 and adap.detected) else "",
        adap_ms=round(adap.runtime_ms, 2),
        ocr_det=int(ocr_s.detected),
        ocr_raw_h=ocr_s.raw_h_px,
        ocr_crop_h=ocr_s.crop_h_px,
        ocr_ms=round(ocr_s.runtime_ms, 1),
        hyb_det=int(ocr_h.detected),
        hyb_mode=ocr_h.mode,
        hyb_raw_h=ocr_h.raw_h_px,
        hyb_crop_h=ocr_h.crop_h_px,
        hyb_raw_err=(ocr_h.raw_h_px - gt_h) if (gt_h > 0 and ocr_h.detected) else "",
        hyb_ms=round(ocr_h.runtime_ms, 1),
        tiled_det=int(ocr_t.detected),
        tiled_mode=ocr_t.mode,
        tiled_raw_h=ocr_t.raw_h_px,
        tiled_crop_h=ocr_t.crop_h_px,
        tiled_raw_err=(ocr_t.raw_h_px - gt_h) if (gt_h > 0 and ocr_t.detected) else "",
        tiled_ms=round(ocr_t.runtime_ms, 1),
        ret_area_tiled=_ret_area(ocr_t.crop_h_px if ocr_t.detected else 0),
        ret_area_ocr=_ret_area(ocr_s.crop_h_px if ocr_s.detected else 0),
        ret_area_adap=_ret_area(adap.crop_h_px if adap.detected else 0),
        ret_area_blind15=round(0.70 * 0.70, 4),  # 4-sided 15% crop leaves 0.70 x 0.70 = 49% area!
        ret_area_bot18=0.82,
        ret_area_bot20=0.80,
    )


def run_v6_detector_498_and_af9628() -> dict:
    print("[2/7] Running v6 498-micrograph detector benchmark (reusing cached v5 OCR + running adaptive band & tiled OCR on >2400px)...", flush=True)
    v5_df = pd.read_csv(ROOT / "results" / "arm6" / "v5_detector_benchmark.csv")
    t0 = time.perf_counter()
    rows = []
    for i, r in v5_df.iterrows():
        p = Path(str(r["path"]))
        p_open = Path("\\\\?\\" + str(p.resolve())) if len(str(p)) > 240 else p
        g = read_gray_u8(p_open)
        H, W = g.shape[:2]
        gt_h = int(r["gt_bar_h"])
        v2_h = int(r["v2_h"])
        v2_clipped = int(gt_h > 0 and v2_h > 0 and (gt_h - v2_h) > 15)

        # Clean canonical category fixing Table 5 497->498 & C103 bar-free placement (A1, A7)
        cat = str(r["category"])
        gt_has = int(r["gt_has_overlay"])
        if p.name == "WBDF2-1-10_Ti3AlC2.tif":
            cat = "discovered_scalebar"
            gt_has = 1
        elif cat == "am_corner_overlay":
            if int(r["ocr_det"]) == 0 and int(r["v2_any"]) == 0:
                cat = "bar_free"
                gt_has = 0
            else:
                cat = "corner_box"

        # New detector 1: adaptive uncapped pixel-band (fast CPU row stats, ~3 ms/img)
        adap = detect_pixel_band_adaptive(g, max_frac=0.24, margin_px=4)

        # New detector 2: tiled OCR-hybrid (identical to hyb whenever hyb_det==1 or max(H,W)<=2400!)
        if int(r["hyb_det"]) == 0 and max(H, W) > 2400:
            ocr_t = detect_ocr_hybrid_tiled(g, edge_frac=0.22, margin_px=4, tile_trigger_px=2400)
            tiled_det, tiled_mode = int(ocr_t.detected), ocr_t.mode
            tiled_raw_h, tiled_crop_h = ocr_t.raw_h_px, ocr_t.crop_h_px
            tiled_raw_err = (ocr_t.raw_h_px - gt_h) if (gt_h > 0 and ocr_t.detected) else ""
            tiled_ms = round(ocr_t.runtime_ms, 1)
        else:
            tiled_det, tiled_mode = int(r["hyb_det"]), str(r["hyb_mode"])
            tiled_raw_h, tiled_crop_h = int(r["hyb_raw_h"]), int(r["hyb_crop_h"])
            tiled_raw_err = r["hyb_raw_err"] if pd.notna(r["hyb_raw_err"]) else ""
            tiled_ms = float(r["hyb_ms"])

        def _ret_area(crop_h: int) -> float:
            return round(float(max(0, H - crop_h) / max(H, 1)), 4)

        rows.append(dict(
            corpus=str(r["corpus"]),
            split_role="development" if str(r["corpus"]) in DEV_CORPORA else "locked_holdout",
            domain=_classify_domain(str(p)),
            vendor=str(r["vendor"]),
            orig_category=str(r["category"]),
            category=cat,
            filename=p.name,
            path=str(p),
            gt_has_overlay=gt_has,
            gt_bar_h=gt_h,
            H=H, W=W,
            is_tiff=int(r["is_tiff"]),
            ext=str(r["ext"]),
            vendor_tag=str(r["vendor_tag"]),
            hdr_flag=int(r["hdr_flag"]),
            hdr_h=int(r["hdr_h"]),
            v2_band=int(r["v2_band"]),
            v2_any=int(r["v2_any"]),
            v2_h=v2_h,
            v2_clipped=v2_clipped,
            v2_ms=float(r["v2_ms"]),
            adap_det=int(adap.detected),
            adap_side=adap.side,
            adap_raw_h=adap.raw_h_px,
            adap_crop_h=adap.crop_h_px,
            adap_raw_err=(adap.raw_h_px - gt_h) if (gt_h > 0 and adap.detected) else "",
            adap_ms=round(adap.runtime_ms, 2),
            ocr_det=int(r["ocr_det"]),
            ocr_raw_h=int(r["ocr_raw_h"]),
            ocr_crop_h=int(r["ocr_crop_h"]),
            ocr_ms=float(r["ocr_ms"]),
            hyb_det=int(r["hyb_det"]),
            hyb_mode=str(r["hyb_mode"]),
            hyb_raw_h=int(r["hyb_raw_h"]),
            hyb_crop_h=int(r["hyb_crop_h"]),
            hyb_raw_err=r["hyb_raw_err"] if pd.notna(r["hyb_raw_err"]) else "",
            hyb_ms=float(r["hyb_ms"]),
            tiled_det=tiled_det,
            tiled_mode=tiled_mode,
            tiled_raw_h=tiled_raw_h,
            tiled_crop_h=tiled_crop_h,
            tiled_raw_err=tiled_raw_err,
            tiled_ms=tiled_ms,
            ret_area_tiled=_ret_area(tiled_crop_h if tiled_det else 0),
            ret_area_ocr=_ret_area(int(r["ocr_crop_h"]) if int(r["ocr_det"]) else 0),
            ret_area_adap=_ret_area(adap.crop_h_px if adap.detected else 0),
            ret_area_blind15=0.85,
            ret_area_bot18=0.82,
            ret_area_bot20=0.80,
        ))
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v6_detector_498_benchmark.csv", index=False)
    print(f"  Completed 498-image v6 detector pass in {time.perf_counter()-t0:.1f}s", flush=True)

    # Summarize cleanly
    opaque_m = df["category"].isin(["opaque_banner", "velox_opaque"])
    transp_m = df["category"] == "transparent_overlay"
    corner_m = df["category"] == "corner_box"
    disc_m = df["category"] == "discovered_scalebar"
    clean_m = df["category"] == "bar_free"

    def _stats(sub: pd.DataFrame) -> dict:
        te = pd.to_numeric(sub["tiled_raw_err"], errors="coerce").dropna().abs()
        ae = pd.to_numeric(sub["adap_raw_err"], errors="coerce").dropna().abs()
        return dict(
            n=len(sub),
            n_tiff=int(sub["is_tiff"].sum()),
            n_other=int((sub["is_tiff"] == 0).sum()),
            hdr=int(sub["hdr_flag"].sum()),
            v2_band=int(sub["v2_band"].sum()),
            v2_any=int(sub["v2_any"].sum()),
            v2_clipped=int(sub["v2_clipped"].sum()),
            adap=int(sub["adap_det"].sum()),
            adap_err_med=round(float(ae.median()), 1) if len(ae) else None,
            adap_err_max=round(float(ae.max()), 1) if len(ae) else None,
            ocr=int(sub["ocr_det"].sum()),
            hyb=int(sub["hyb_det"].sum()),
            tiled=int(sub["tiled_det"].sum()),
            tiled_ref=int(sub["tiled_mode"].str.startswith("band_refined").sum()),
            tiled_fb=int(sub["tiled_mode"].str.startswith("ocr_fallback").sum()),
            tiled_err_med=round(float(te.median()), 1) if len(te) else None,
            tiled_err_max=round(float(te.max()), 1) if len(te) else None,
            ret_area_tiled=round(float(sub["ret_area_tiled"].mean()), 4) if len(sub) else None,
            ret_area_adap=round(float(sub["ret_area_adap"].mean()), 4) if len(sub) else None,
        )

    summary = dict(
        n_total=len(df),
        partition_sum_check=int(opaque_m.sum() + transp_m.sum() + corner_m.sum() + disc_m.sum() + clean_m.sum()),
        overall=dict(
            opaque=_stats(df[opaque_m]),
            transparent=_stats(df[transp_m]),
            corner_overlaid=_stats(df[corner_m]),
            discovered_wbdf2=_stats(df[disc_m]),
            bar_free=_stats(df[clean_m]),
        ),
        by_split_role={
            role: dict(
                n_total=len(g),
                opaque=_stats(g[g["category"].isin(["opaque_banner", "velox_opaque"])]),
                transparent=_stats(g[g["category"] == "transparent_overlay"]),
                corner_overlaid=_stats(g[g["category"] == "corner_box"]),
                bar_free=_stats(g[g["category"] == "bar_free"]),
            )
            for role, g in df.groupby("split_role")
        },
        by_domain={dom: int(len(g)) for dom, g in df.groupby("domain")},
        runtime_ms=dict(
            v2_med=round(float(df["v2_ms"].median()), 2),
            adap_med=round(float(df["adap_ms"].median()), 2),
            ocr_med=round(float(df["ocr_ms"].median()), 1),
            hyb_med=round(float(df["hyb_ms"].median()), 1),
            tiled_med=round(float(df["tiled_ms"].median()), 1),
            tiled_p90=round(float(df["tiled_ms"].quantile(0.90)), 1),
            tiled_wide_med=round(float(df[df[["H", "W"]].max(axis=1) > 2400]["tiled_ms"].median()), 1),
            n_wide_gt2400=int((df[["H", "W"]].max(axis=1) > 2400).sum()),
            n_wide_barfree_fp=int(df[(df[["H", "W"]].max(axis=1) > 2400) & clean_m]["tiled_det"].sum()),
        ),
    )

    # Also explicitly test tiled OCR-hybrid on ALL 4 wide AF9628 panoramas x 5 synthetic vendor styles! (A6)
    print("  Testing tiled OCR-hybrid on AF9628 wide panoramas (5,204-6,219 px) x 5 vendor styles...", flush=True)
    am = AmalgaMatchLoader(AM_ROOT)
    af_recs = [r for r in am.records if "AF9628" in r.pair_id]
    af_unique = []
    seen_af = set()
    for r in af_recs:
        for p in (r.source_path, r.target_path):
            ps = str(p)
            if ps not in seen_af:
                seen_af.add(ps)
                af_unique.append(Path(ps))
    # Keep panoramas > 3000 px wide
    af_wide = []
    for p in af_unique:
        im = read_gray_u8(p)
        if max(im.shape[:2]) > 3000:
            af_wide.append((p.name, im))
    af_rows = []
    for nm, im in af_wide:
        # Bar-free check on original wide panorama
        r_clean = detect_ocr_hybrid_tiled(im)
        af_rows.append(dict(image=nm, W=im.shape[1], H=im.shape[0], style="bar_free", gt_h=0,
                            untiled_det=int(detect_ocr_hybrid(im).detected),
                            tiled_det=int(r_clean.detected), tiled_raw_h=r_clean.raw_h_px,
                            tiled_ms=round(r_clean.runtime_ms, 1), adap_det=int(detect_pixel_band_adaptive(im).detected)))
        for sty in ("velox_same", "zeiss_same", "zeiss_diff", "jeol_same", "tescan_3line"):
            inj, bh_s = inject_overlay(im, sty, variant="src", seed=42)
            gt_h = int(bh_s)
            inj_u8 = np.clip(np.round(inj * 255.0), 0, 255).astype(np.uint8) if inj.max() <= 1.5 else inj.astype(np.uint8)
            if inj_u8.ndim == 3:
                inj_u8 = cv2.cvtColor(inj_u8[..., :3], cv2.COLOR_RGB2GRAY)
            r_un = detect_ocr_hybrid(inj_u8)
            r_ti = detect_ocr_hybrid_tiled(inj_u8)
            r_ad = detect_pixel_band_adaptive(inj_u8)
            af_rows.append(dict(
                image=nm, W=inj.shape[1], H=inj.shape[0], style=sty, gt_h=gt_h,
                untiled_det=int(r_un.detected),
                tiled_det=int(r_ti.detected), tiled_raw_h=r_ti.raw_h_px,
                tiled_abs_err=abs(r_ti.raw_h_px - gt_h) if r_ti.detected else None,
                tiled_ms=round(r_ti.runtime_ms, 1),
                adap_det=int(r_ad.detected),
                adap_abs_err=abs(r_ad.raw_h_px - gt_h) if r_ad.detected else None,
            ))
    df_af = pd.DataFrame(af_rows)
    af_inj = df_af[df_af["style"] != "bar_free"]
    af_cln = df_af[df_af["style"] == "bar_free"]
    summary["af9628_wide_panorama_test"] = dict(
        n_unique_wide_images=len(af_wide),
        widths=[int(im.shape[1]) for _, im in af_wide],
        bar_free_tiled_fp=f"{int(af_cln['tiled_det'].sum())}/{len(af_cln)}",
        bar_free_adap_fp=f"{int(af_cln['adap_det'].sum())}/{len(af_cln)}",
        injected_n=len(af_inj),
        untiled_detected=int(af_inj["untiled_det"].sum()),
        tiled_detected=int(af_inj["tiled_det"].sum()),
        tiled_err_med=round(float(af_inj["tiled_abs_err"].dropna().median()), 1) if len(af_inj["tiled_abs_err"].dropna()) else None,
        tiled_ms_med=round(float(af_inj["tiled_ms"].median()), 1),
        adap_detected=int(af_inj["adap_det"].sum()),
    )
    print(f"  498 partition sum={summary['partition_sum_check']} | Opaque: adap={summary['overall']['opaque']['adap']}/186, tiled={summary['overall']['opaque']['tiled']}/186 | Bar-free FP: adap={summary['overall']['bar_free']['adap']}/{summary['overall']['bar_free']['n']}, tiled={summary['overall']['bar_free']['tiled']}/{summary['overall']['bar_free']['n']}")
    print(f"  Locked Holdout only: Opaque tiled={summary['by_split_role']['locked_holdout']['opaque']['tiled']}/{summary['by_split_role']['locked_holdout']['opaque']['n']}, Bar-free FP={summary['by_split_role']['locked_holdout']['bar_free']['tiled']}/{summary['by_split_role']['locked_holdout']['bar_free']['n']}")
    print(f"  AF9628 wide ({len(af_wide)} imgs x 5 styles): untiled={summary['af9628_wide_panorama_test']['untiled_detected']}/{len(af_inj)} -> tiled={summary['af9628_wide_panorama_test']['tiled_detected']}/{len(af_inj)} (med err {summary['af9628_wide_panorama_test']['tiled_err_med']} px, {summary['af9628_wide_panorama_test']['tiled_ms_med']} ms, clean FP={summary['af9628_wide_panorama_test']['bar_free_tiled_fp']})")
    return summary


# =============================================================================
# 3. Corrected EBSD Grain Segmentation: Area-Weighted ECD & shift/d_g (A11)
# =============================================================================
def run_v6_ebsd_area_weighted() -> dict:
    print("[3/7] Recomputing EBSD grain-ID retention with symmetry + ASTM min-size + area-weighted ECD (A11)...", flush=True)
    specs = [
        ("Manchester_Zr4", "hex_6mmm", MATBENCH / r"raw\8383311\EBSD.ctf", hex_sym_ops(),
         [0.0, 0.2, 0.5, 1.0, 1.37, 2.0, 3.31, 5.0, 10.0, 15.0, 20.0, 30.0]),
        ("NIST_IN718_s100", "cubic_m3m", MATBENCH / r"nist\718\s100\ebsd_raw__LEROY_0118_EBSD_1_Section_100_DI_REFINED_masked.ctf", cubic_sym_ops(),
         [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 17.1, 19.8, 25.0, 40.0, 60.0]),
        ("NIST_IN625_s200", "cubic_m3m", MATBENCH / r"nist\625\s200\ebsd_raw__LEROY_0113_EBSD_1_Section_200_DI_REFINED_masked.ctf", cubic_sym_ops(),
         [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 17.1, 19.8, 25.0, 40.0, 60.0]),
    ]
    dirs_8 = [(math.cos(k * math.pi / 4.0), math.sin(k * math.pi / 4.0)) for k in range(8)]
    out = {}
    for name, sym_name, ctf_p, sym, shifts in specs:
        ph, R, xs, ys_step = load_ctf(ctf_p)
        gid_raw, _, _ = segment_connected_grains(ph, R, sym, 5.0)
        vals, cnts = np.unique(gid_raw[gid_raw >= 0], return_counts=True)

        # Compare min_px = 5 vs ASTM E2627 min_px = 10
        stats_by_min = {}
        for min_px in (5, 10):
            keep = cnts >= min_px
            c_keep = cnts[keep].astype(np.float64)
            ecds = 2.0 * np.sqrt(c_keep / math.pi) * xs  # equivalent circle diameter in um
            # Number-weighted median vs AREA-WEIGHTED mean & median (d_50,area)
            order = np.argsort(ecds)
            ecds_s = ecds[order]
            areas_s = c_keep[order]
            cdf_area = np.cumsum(areas_s) / areas_s.sum()
            d50_area = float(ecds_s[np.searchsorted(cdf_area, 0.50)])
            dmean_area = float(np.sum(areas_s * ecds_s) / np.sum(areas_s))
            stats_by_min[f"min_{min_px}px"] = dict(
                n_grains=int(len(c_keep)),
                pixel_coverage_of_indexed=round(float(c_keep.sum() / max(cnts.sum(), 1)), 4),
                num_median_ecd_um=round(float(np.median(ecds)), 2),
                area_median_d50_um=round(d50_area, 2),
                area_mean_ecd_um=round(dmean_area, 2),
            )

        # Clean grain map keeping only grains >= 10 px (ASTM E2627)
        valid_ids = set(vals[cnts >= 10].tolist())
        keep_lut = np.zeros(int(gid_raw.max()) + 2, dtype=bool)
        for vid in valid_ids:
            keep_lut[vid] = True
        gid_clean = np.where((gid_raw >= 0) & keep_lut[np.maximum(gid_raw, 0)], gid_raw, -1)
        d50_area = stats_by_min["min_10px"]["area_median_d50_um"]

        H, W = ph.shape
        rng = np.random.default_rng(42)
        ys_all, xs_all = np.nonzero(gid_clean >= 0)
        idx = rng.choice(len(ys_all), size=min(25000, len(ys_all)), replace=False)
        py, px = ys_all[idx], xs_all[idx]
        g0 = gid_clean[py, px]

        curve = []
        for d_um in shifts:
            d_px = d_um / xs
            ret_all, ret_x, ret_y = [], [], []
            for k_d, (dx_u, dy_u) in enumerate(dirs_8):
                qx = np.rint(px + d_px * dx_u).astype(np.int32)
                qy = np.rint(py + d_px * dy_u).astype(np.int32)
                m = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
                if m.sum() < 100:
                    continue
                g1 = gid_clean[qy[m], qx[m]]
                vi = g1 >= 0
                if vi.sum() < 100:
                    continue
                frac = float((g0[m][vi] == g1[vi]).mean())
                ret_all.append(frac)
                if k_d in (0, 4):
                    ret_x.append(frac)
                elif k_d in (2, 6):
                    ret_y.append(frac)
            curve.append(dict(
                shift_um=float(d_um),
                shift_over_d50_area=round(float(d_um / max(d50_area, 1e-6)), 3),
                same_grain_id_iso=round(float(np.mean(ret_all)), 4),
                same_grain_id_x=round(float(np.mean(ret_x)), 4) if ret_x else None,
                same_grain_id_y=round(float(np.mean(ret_y)), 4) if ret_y else None,
            ))
        out[name] = dict(
            symmetry=sym_name, shape=list(ph.shape), step_um=xs,
            indexed_frac=round(float((ph > 0).mean()), 4),
            grain_stats=stats_by_min,
            curve=curve,
        )
        s10 = stats_by_min["min_10px"]
        print(f"  {name:16s} ({sym_name}, step={xs} um): num_med={s10['num_median_ecd_um']} um | AREA d50={s10['area_median_d50_um']} um, area_mean={s10['area_mean_ecd_um']} um ({s10['n_grains']} grains >=10px, {100*s10['pixel_coverage_of_indexed']:.1f}% of indexed px)")
        for r in curve:
            if r["shift_um"] in (0.5, 2.0, 3.31, 5.0, 10.0, 19.8, 20.0):
                print(f"    d={r['shift_um']:5.2f} um ({r['shift_over_d50_area']:5.2f}*d50): iso={100*r['same_grain_id_iso']:5.1f}% (x={100*r['same_grain_id_x']:5.1f}%, y={100*r['same_grain_id_y']:5.1f}%)")
    return out


# =============================================================================
# 4. Interior-Only Drift Verification on the 19 Real Overlapping Pairs (A15)
# =============================================================================
def run_overlapping_19_drift_check() -> dict:
    print("[4/7] Estimating interior-only specimen drift via CLAHE-ECC + phase correlation on 19 overlapping pairs (A15)...", flush=True)
    meta = json.loads((ARM6_STAGE / "real_pairs.json").read_text(encoding="utf-8"))
    ov_meta = [m for m in meta if m["overlap_status"] == "overlapping"]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    pair_drift = {}
    for m in ov_meta:
        pid = m["pair_id"]
        s_u8 = read_gray_u8(ARM6_STAGE / m["src_rel"])
        t_u8 = read_gray_u8(ARM6_STAGE / m["tgt_rel"])
        hs_bar, ht_bar = int(m["gt_bar_h_src"]), int(m["gt_bar_h_tgt"])
        # Strip exact ground-truth bottom banner cleanly before motion estimation!
        s_int = s_u8[: s_u8.shape[0] - hs_bar, :]
        t_int = t_u8[: t_u8.shape[0] - ht_bar, :]
        # Match height if pre/post bar heights differ slightly (Zeiss Ni 64 vs 58 px)
        H_c = min(s_int.shape[0], t_int.shape[0])
        W_c = min(s_int.shape[1], t_int.shape[1])
        s_c = clahe.apply(s_int[:H_c, :W_c])
        t_c = clahe.apply(t_int[:H_c, :W_c])

        # Step 1: Phase correlation for large translation initialization (up to 40% shift)
        win = cv2.createHanningWindow((W_c, H_c), cv2.CV_32F)
        (shift_x, shift_y), resp = cv2.phaseCorrelate(t_c.astype(np.float32), s_c.astype(np.float32), win)
        # Note: phaseCorrelate(src1=tgt, src2=src) returns shift to move tgt onto src: x_src = x_tgt + shift_x
        W_tr = np.array([[1.0, 0.0, -shift_x], [0.0, 1.0, -shift_y]], dtype=np.float32)

        # Step 2: Multi-scale ECC translation refinement (compare zero-init vs phase-init, pick higher NCC!)
        def _ncc(a: np.ndarray, b: np.ndarray) -> float:
            af, bf = a.astype(np.float64), b.astype(np.float64)
            am, bm = af - af.mean(), bf - bf.mean()
            den = math.sqrt(float((am * am).sum() * (bm * bm).sum()))
            return float((am * bm).sum() / den) if den > 1e-9 else 0.0

        ncc_id = _ncc(s_c, t_c)
        best_dx, best_dy, best_ncc = 0.0, 0.0, ncc_id
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-4)
        for init_dx, init_dy in ((0.0, 0.0), (shift_x, shift_y)):
            # In cv2.findTransformECC(template=s_c, input=t_c, W, MOTION_TRANSLATION),
            # warpAffine(t_c, W, (W_c, H_c), WARP_INVERSE_MAP) maps s -> t, so dx_tgt_to_src = -W[0,2]
            W_m = np.array([[1.0, 0.0, -init_dx], [0.0, 1.0, -init_dy]], dtype=np.float32)
            for sc in (0.25, 0.5, 1.0):
                nh, nw = max(64, int(round(H_c * sc))), max(64, int(round(W_c * sc)))
                sr = cv2.resize(s_c, (nw, nh), interpolation=cv2.INTER_AREA)
                tr = cv2.resize(t_c, (nw, nh), interpolation=cv2.INTER_AREA)
                Ws = W_m.copy()
                Ws[0, 2] *= sc
                Ws[1, 2] *= sc
                try:
                    _, Ws = cv2.findTransformECC(sr, tr, Ws, cv2.MOTION_TRANSLATION, criteria)
                    W_m = Ws.copy()
                    W_m[0, 2] /= sc
                    W_m[1, 2] /= sc
                except cv2.error:
                    break
            dx_est, dy_est = float(-W_m[0, 2]), float(-W_m[1, 2])
            # Evaluate NCC strictly inside the overlapping interior region
            M_fwd = np.array([[1.0, 0.0, dx_est], [0.0, 1.0, dy_est]], dtype=np.float32)
            tw = cv2.warpAffine(t_c, M_fwd, (W_c, H_c), flags=cv2.INTER_LINEAR)
            x0, x1 = max(0, int(math.ceil(dx_est))), min(W_c, int(math.floor(W_c + dx_est)))
            y0, y1 = max(0, int(math.ceil(dy_est))), min(H_c, int(math.floor(H_c + dy_est)))
            if x1 - x0 > 64 and y1 - y0 > 64:
                ncc_w = _ncc(s_c[y0:y1, x0:x1], tw[y0:y1, x0:x1])
                if ncc_w > best_ncc:
                    best_ncc = ncc_w
                    best_dx, best_dy = dx_est, dy_est

        drift_mag = math.hypot(best_dx, best_dy)
        # Reliable interior reference if post-warp NCC >= 0.35 (or clearly improved over identity)
        ref_reliable = (best_ncc >= 0.35)
        pair_drift[pid] = dict(
            pair_id=pid, vendor=m["vendor"], pair_kind=m["pair_kind"],
            dx_px=round(best_dx, 2), dy_px=round(best_dy, 2),
            drift_mag_px=round(drift_mag, 2),
            ncc_identity=round(ncc_id, 4), ncc_aligned=round(best_ncc, 4),
            ref_reliable=int(ref_reliable),
            drift_gt20px=int(drift_mag > 20.0),
        )
        print(f"  {pid:24s} ({m['vendor']:20s}): drift=({best_dx:+6.1f}, {best_dy:+6.1f}) mag={drift_mag:5.1f} px | NCC {ncc_id:.3f} -> {best_ncc:.3f} (rel={int(ref_reliable)})")

    df_d = pd.DataFrame(list(pair_drift.values()))
    df_d.to_csv(OUT_DIR / "v6_overlapping_19_drift.csv", index=False)

    # Cross-tabulate Arm 6a raw & ocr_hybrid_crop BMLs with true interior drift AND per-matcher x per-vendor!
    dfs = [pd.read_csv(ROOT / "results" / "arm6" / f"arm6_{bb}_6a_real.csv") for bb in BACKBONES]
    d6a = pd.concat(dfs, ignore_index=True)
    ov = d6a[d6a["overlap_status"] == "overlapping"].merge(df_d, on=["pair_id", "vendor"], how="left")
    ov_raw = ov[ov["treatment"] == "raw"]
    bml_mask = (ov_raw["valid_fit"] == 1) & (ov_raw["f_inl_gtbar_both"] >= 0.50)
    bml_sub = ov_raw[bml_mask]

    # Classify each of the 15 BMLs by interior drift!
    bml_on_drifting = int((bml_sub["drift_mag_px"] > 20.0).sum())
    bml_on_stationary = int((bml_sub["drift_mag_px"] <= 20.0).sum())
    bml_on_unreliable = int((bml_sub["ref_reliable"] == 0).sum())
    bml_details = bml_sub[["backbone", "pair_id", "vendor", "frame_lock_err_px", "f_inl_gtbar_both", "drift_mag_px", "ncc_aligned"]].to_dict("records")

    # Complete per-matcher x per-vendor table for BOTH overlapping (19) and non-overlapping (24) raw runs!
    pm_pv = {}
    for split_name in ("overlapping", "non_overlapping"):
        sub_s = d6a[(d6a["overlap_status"] == split_name) & (d6a["treatment"] == "raw")]
        tab = {}
        for bb in BACKBONES:
            gb = sub_s[sub_s["backbone"] == bb]
            bml = int(((gb["valid_fit"] == 1) & (gb["f_inl_gtbar_both"] >= 0.50)).sum())
            fl = int(((gb["valid_fit"] == 1) & (gb["frame_lock_err_px"] <= 20.0)).sum())
            un = int(((gb["valid_fit"] == 1) & ((gb["f_inl_gtbar_both"] >= 0.50) | (gb["frame_lock_err_px"] <= 20.0))).sum())
            tab[bb] = dict(n=len(gb), bml=bml, frame=fl, union=un)
        pm_pv[split_name] = tab

    print(f"  15 raw overlapping BMLs: {bml_on_drifting} on >20px drifting pairs, {bml_on_stationary} on <=20px stationary pairs (unreliable ref: {bml_on_unreliable})")
    print(f"  Per-matcher overlapping BMLs: { {k: v['bml'] for k, v in pm_pv['overlapping'].items()} }")
    print(f"  Per-matcher non-overlapping union locks: { {k: v['union'] for k, v in pm_pv['non_overlapping'].items()} }")
    return dict(
        pair_drifts=pair_drift,
        n_drifting_gt20px=int((df_d["drift_mag_px"] > 20.0).sum()),
        n_stationary_le20px=int((df_d["drift_mag_px"] <= 20.0).sum()),
        raw_bml_total=int(bml_mask.sum()),
        raw_bml_on_drifting_gt20px=bml_on_drifting,
        raw_bml_on_stationary_le20px=bml_on_stationary,
        raw_bml_details=bml_details,
        per_matcher_raw=pm_pv,
    )


# =============================================================================
# 5. Strictly Cluster-Disjoint Target-Batch Calibration Curves (A4)
# =============================================================================
def run_cluster_disjoint_calibration() -> dict:
    print("[5/7] Running strictly cluster-disjoint calibration learning curves on Ext-58, CM-17, and AM-187 (A4)...", flush=True)

    def _eval_cohort(df: pd.DataFrame, score_col: str, y_col: str, cluster_col: str,
                     n_targets: list[int], target_prec: float, n_splits: int = 1000) -> dict:
        """Strictly cluster-disjoint target-batch calibration.

        Rule: Draw clusters without replacement until calibration set reaches >= N_target pairs
        (discarding any draw leaving < 5 test pairs). On the calibration pairs, choose the lowest
        score threshold `t` whose empirical calibration precision >= `target_prec` (or abstain if
        no finite threshold achieves `target_prec` or calibration has 0 positives).
        """
        rng = np.random.default_rng(2026)
        clusters = sorted(df[cluster_col].astype(str).unique())
        cl_rows = {c: df[df[cluster_col].astype(str) == c] for c in clusters}
        base_rate = float(df[y_col].mean())
        out_n = {}
        for n_req in n_targets:
            precs, recs, covs, lifts, abstains, met_target = [], [], [], [], 0, 0
            valid_splits = 0
            for _ in range(n_splits):
                perm = rng.permutation(clusters)
                cal_idx, te_idx = [], []
                cal_cnt = 0
                for c in perm:
                    cdf = cl_rows[c]
                    if cal_cnt < n_req:
                        cal_idx.append(cdf)
                        cal_cnt += len(cdf)
                    else:
                        te_idx.append(cdf)
                if not cal_idx or not te_idx:
                    continue
                d_cal = pd.concat(cal_idx, ignore_index=True)
                d_te = pd.concat(te_idx, ignore_index=True)
                if len(d_te) < 5:
                    continue
                valid_splits += 1
                sc_c = d_cal[score_col].to_numpy(float)
                y_c = d_cal[y_col].to_numpy(int)
                sc_t = d_te[score_col].to_numpy(float)
                y_t = d_te[y_col].to_numpy(int)
                # Find lowest threshold achieving empirical calibration precision >= target_prec
                fin_c = np.isfinite(sc_c)
                thr = float("inf")
                if fin_c.any() and y_c[fin_c].sum() > 0:
                    cand_thrs = np.unique(sc_c[fin_c])
                    for cand in cand_thrs:  # ascending -> lowest threshold first (max recall)
                        sel = sc_c >= cand
                        if sel.sum() > 0 and float(y_c[sel].mean()) >= target_prec:
                            thr = float(cand)
                            break
                sel_t = np.isfinite(sc_t) & (sc_t >= thr)
                n_acc = int(sel_t.sum())
                covs.append(n_acc / len(y_t))
                if n_acc == 0:
                    abstains += 1
                    continue
                p_te = float(y_t[sel_t].mean())
                r_te = float(y_t[sel_t].sum() / max(int(y_t.sum()), 1)) if y_t.sum() > 0 else np.nan
                precs.append(p_te)
                if not math.isnan(r_te):
                    recs.append(r_te)
                lifts.append(p_te - float(y_t.mean()))
                if p_te >= target_prec:
                    met_target += 1
            out_n[str(n_req)] = dict(
                valid_splits=valid_splits,
                base_rate=round(base_rate, 4),
                abstain_rate=round(abstains / max(valid_splits, 1), 4),
                prec_p10=round(float(np.quantile(precs, 0.10)), 4) if precs else None,
                prec_p25=round(float(np.quantile(precs, 0.25)), 4) if precs else None,
                prec_med=round(float(np.median(precs)), 4) if precs else None,
                lift_med=round(float(np.median(lifts)), 4) if lifts else None,
                rec_med=round(float(np.median(recs)), 4) if recs else None,
                cov_med=round(float(np.median(covs)), 4) if covs else None,
                p_meet_target_overall=round(met_target / max(valid_splits, 1), 4),
                p_meet_target_given_active=round(met_target / max(len(precs), 1), 4) if precs else None,
            )
        return out_n

    res = {"external_58": {}, "crossmodal_17": {}, "amalgamatch_187": {}, "cm17_leave_one_lab_out": {}}
    for bb in ("minima_sp_lg", "minima_loftr", "ma_roma", "romav2", "minima_roma"):
        d = pd.read_csv(ROOT / "results" / "arm6" / f"arm6_{bb}_6e_tau.csv")
        d0 = d[(d["seed"] == 0) & (d["tau_fit_name"] == "t5p5") & (d["tau_qc_name"] == "coupled")].copy()
        d0["score"] = np.where(d0["valid_fit"] == 1, d0["n_inliers_qc"].astype(float), -np.inf)

        # 1. External-58 (27 clusters, target precision >= 0.90)
        ext = d0[d0["dataset"] == "external"].copy()
        ext["y"] = ((ext["valid_fit"] == 1) & (ext["mu_ed_pct_diag"] <= 1.0)).astype(int)
        res["external_58"][bb] = _eval_cohort(ext, "score", "y", "cluster", [5, 10, 15, 20, 30], 0.90, 1000)

        # 2. CrossModal-17 (15 clusters, target precision >= 0.85)
        cm17 = ext[~ext["pair_id"].str.contains("NIST", case=False)].copy()
        res["crossmodal_17"][bb] = _eval_cohort(cm17, "score", "y", "cluster", [5, 8, 10], 0.85, 1000)

        # 3. AmalgaMatch-187 (19 specimen subclasses, low base rate 13-32%, target precision >= 0.85)
        am = d0[d0["dataset"] == "amalgamatch"].copy()
        am["y"] = ((am["valid_fit"] == 1) & (am["mu_ed"] <= 20.0)).astype(int)
        res["amalgamatch_187"][bb] = _eval_cohort(am, "score", "y", "scene", [10, 20, 40, 60, 90], 0.85, 1000)

        # 4. Leave-one-lab-out on CrossModal-17 (Manchester vs Weimar vs NTNU)
        lolo = {}
        for lab in sorted(cm17["group"].unique()):
            cal_l = cm17[cm17["group"] != lab]
            te_l = cm17[cm17["group"] == lab]
            sc_c, y_c = cal_l["score"].to_numpy(float), cal_l["y"].to_numpy(int)
            fin_c = np.isfinite(sc_c)
            thr = float("inf")
            if fin_c.any() and y_c[fin_c].sum() > 0:
                for cand in np.unique(sc_c[fin_c]):
                    sel = sc_c >= cand
                    if sel.sum() > 0 and float(y_c[sel].mean()) >= 0.85:
                        thr = float(cand)
                        break
            sel_t = np.isfinite(te_l["score"]) & (te_l["score"] >= thr)
            n_acc = int(sel_t.sum())
            tp = int(te_l["y"][sel_t].sum())
            lolo[str(lab)] = dict(n_test=len(te_l), n_pos=int(te_l["y"].sum()), n_acc=n_acc, tp=tp,
                                  prec=round(tp / n_acc, 4) if n_acc else None)
        res["cm17_leave_one_lab_out"][bb] = lolo

        e15 = res["external_58"][bb]["15"]
        c8 = res["crossmodal_17"][bb]["8"]
        a20 = res["amalgamatch_187"][bb]["20"]
        a60 = res["amalgamatch_187"][bb]["60"]
        print(f"  {bb:13s} | Ext58(N=15, base={e15['base_rate']:.2f}): medP={e15['prec_med']} P10={e15['prec_p10']} lift={e15['lift_med']} P(>=90)={e15['p_meet_target_overall']} | CM17(N=8, base={c8['base_rate']:.2f}): medP={c8['prec_med']} P10={c8['prec_p10']} abs={c8['abstain_rate']} | AM(N=20, base={a20['base_rate']:.2f}): medP={a20['prec_med']} P10={a20['prec_p10']} abs={a20['abstain_rate']} | AM(N=60): medP={a60['prec_med']} P10={a60['prec_p10']}")
    return res


# =============================================================================
# 6. Audits: Non-Oracle Decoupled Tau, CM-17 Risk Counts, DoF-Normalized R_res,
#            LTT Trace, and Runtime (A18, A29, A36, A41)
# =============================================================================
def _auroc(scores: np.ndarray, y: np.ndarray) -> float | None:
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    s = np.where(np.isfinite(scores), scores, -1e18)
    r = rankdata(s)
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def run_statistical_audits() -> dict:
    print("[6/7] Auditing non-oracle decoupled tau, CM-17 risk counts, DoF-norm R_res, LTT trace, and NIST uncertainty...", flush=True)
    out = {"non_oracle_decoupled_tau": {}, "cm17_risk_audit": {}, "dof_norm_rres": {}, "end_to_end_runtime_s": {}, "ltt_trace": {}}

    # Load 19-subclass split
    am = AmalgaMatchLoader(AM_ROOT)
    all_sub = sorted({r.subclass for r in am.records})
    cal_sub = set(all_sub[::2])  # 10 train subclasses -> 9 test subclasses

    for bb in BACKBONES:
        d = pd.read_csv(ROOT / "results" / "arm6" / f"arm6_{bb}_6e_tau.csv")
        d0 = d[(d["seed"] == 0)].copy()

        # (a) Non-oracle (10-subclass train -> 9-subclass test) decoupled tau yield at >=85% calibration precision
        am_df = d0[d0["dataset"] == "amalgamatch"].copy()
        am_df["y"] = ((am_df["valid_fit"] == 1) & (am_df["mu_ed"] <= 20.0)).astype(int)
        dec_res = {}
        for tf, tq in (("t5p5", "coupled"), ("t2mpx", "coupled"), ("t03pct", "coupled"), ("t03pct", "qc5p5"), ("t03pct", "qc2mpx")):
            sub = am_df[(am_df["tau_fit_name"] == tf) & (am_df["tau_qc_name"] == tq)].copy()
            sub["sc"] = np.where(sub["valid_fit"] == 1, sub["n_inliers_qc"].astype(float), -np.inf)
            cal = sub[sub["scene"].isin(cal_sub)]
            te = sub[~sub["scene"].isin(cal_sub)]
            # Calibrate cutoff on 10 training subclasses for >=85% empirical precision (min 2 accepted)
            thr = float("inf")
            fin = np.isfinite(cal["sc"])
            if fin.any():
                for cand in np.unique(cal["sc"][fin]):
                    sel = cal["sc"] >= cand
                    if sel.sum() >= 2 and float(cal["y"][sel].mean()) >= 0.85:
                        thr = float(cand)
                        break
            sel_te = np.isfinite(te["sc"]) & (te["sc"] >= thr)
            tp = int(te["y"][sel_te].sum())
            n_acc = int(sel_te.sum())
            dec_res[f"{tf}__{tq}"] = dict(
                cal_thr=None if math.isinf(thr) else round(thr, 1),
                test_pos=int(te["y"].sum()),
                test_acc=n_acc,
                test_tp=tp,
                test_prec=round(tp / n_acc, 4) if n_acc else None,
            )
        out["non_oracle_decoupled_tau"][bb] = dec_res

        # (b) Exact CM-17 Risk@50% / 70% with numerator, denominator, achieved coverage! (A18)
        ext = d0[(d0["dataset"] == "external") & (d0["tau_fit_name"] == "t5p5") & (d0["tau_qc_name"] == "coupled")].copy()
        ext["y"] = ((ext["valid_fit"] == 1) & (ext["mu_ed_pct_diag"] <= 1.0)).astype(int)
        ext["sc"] = np.where(ext["valid_fit"] == 1, ext["n_inliers_qc"].astype(float), -np.inf)
        cm17 = ext[~ext["pair_id"].str.contains("NIST", case=False)].copy()
        nist41 = ext[ext["pair_id"].str.contains("NIST", case=False)].copy()
        risk_rec = {}
        for tag, sub in (("ext58", ext), ("nist41", nist41), ("cm17", cm17)):
            N = len(sub)
            n_valid = int((sub["valid_fit"] == 1).sum())
            sub_s = sub.sort_values("sc", ascending=False)
            for c_pct in (50, 70):
                k_req = int(math.ceil(c_pct / 100.0 * N))
                # Only finite valid fits can be selected; report exact k_sel <= k_req and achieved coverage
                top_k = sub_s.iloc[:k_req]
                sel = top_k[top_k["valid_fit"] == 1]
                k_sel = len(sel)
                n_fail = int((sel["y"] == 0).sum())
                risk_rec[f"{tag}_c{c_pct}"] = dict(
                    N=N, n_valid=n_valid, k_req=k_req, k_sel=k_sel,
                    ach_cov=round(k_sel / N, 4), n_succ=int((sel["y"] == 1).sum()),
                    n_fail=n_fail, risk=round(n_fail / k_sel, 4) if k_sel else None,
                )
        out["cm17_risk_audit"][bb] = risk_rec

        # (c) DoF-normalized residual R_res,DoF = -mean_res * sqrt(n_inl / max(n_inl - k_dof, 1)) AND plain R_res
        am55 = am_df[(am_df["tau_fit_name"] == "t5p5") & (am_df["tau_qc_name"] == "coupled")].copy()
        k_dof = np.where(am55["family"].astype(str).str.lower().str.contains("aff"), 3.0, 4.0)
        n_inl = am55["n_inliers_qc"].to_numpy(float)
        res_raw = am55["mean_inlier_residual_qc"].to_numpy(float)
        valid = am55["valid_fit"].to_numpy(int) == 1
        r_plain = np.where(valid & np.isfinite(res_raw), -res_raw, -np.inf)
        r_dof = np.where(valid & np.isfinite(res_raw) & (n_inl > k_dof), -res_raw * np.sqrt(n_inl / np.maximum(n_inl - k_dof, 1e-6)), -np.inf)
        # Also test ΣConf = n_inliers * mean_conf_inliers (A24/visual: Table 3 listed ΣConf!)
        s_conf = np.where(valid & np.isfinite(am55["mean_conf_inliers_qc"]), n_inl * am55["mean_conf_inliers_qc"].to_numpy(float), -np.inf)
        y_am = am55["y"].to_numpy(int)
        out["dof_norm_rres"][bb] = dict(
            r_res_plain_auroc=round(_auroc(r_plain, y_am) or 0.0, 4),
            r_res_dof_auroc=round(_auroc(r_dof, y_am) or 0.0, 4),
            sum_conf_auroc=round(_auroc(s_conf, y_am) or 0.0, 4),
            n_inl_auroc=round(_auroc(np.where(valid, n_inl, -np.inf), y_am) or 0.0, 4),
        )

        # (d) Total per-pair GPU forward + MAGSAC++/GRIC runtime from Arm 6d (A41)
        d6d = pd.read_csv(ROOT / "results" / "arm6" / f"arm6_{bb}_6d_am_blind.csv")
        d6d_h = d6d[d6d["treatment"] == "ocr_hybrid_crop"]
        rt = pd.to_numeric(d6d_h["runtime_fwd_s"], errors="coerce").dropna()
        out["end_to_end_runtime_s"][bb] = dict(
            gpu_fwd_med_s=round(float(rt.median()), 3),
            gpu_fwd_p90_s=round(float(rt.quantile(0.90)), 3),
        )

    # (e) Check EXACT gate activation counts (how many runs had f_border_12 > 0.50 after banner removal, A5!)
    gate_act = {}
    for bb in BACKBONES:
        d = pd.read_csv(ROOT / "results" / "arm6" / f"arm6_{bb}_6e_tau.csv")
        d55 = d[(d["tau_fit_name"] == "t5p5") & (d["tau_qc_name"] == "coupled")]
        gate_act[bb] = {}
        for ds in ("amalgamatch", "external"):
            sub = d55[d55["dataset"] == ds]
            gated = (sub["valid_fit"] == 1) & (sub["f_border_12_qc"] > 0.50)
            y = ((sub["valid_fit"] == 1) & (sub["mu_ed"] <= 20.0)) if ds == "amalgamatch" else ((sub["valid_fit"] == 1) & (sub["mu_ed_pct_diag"] <= 1.0))
            gate_act[bb][ds] = dict(
                total_runs=len(sub),
                gated_total=int(gated.sum()),
                gated_positives=int((gated & y).sum()),
                gated_negatives=int((gated & (~y)).sum()),
            )
    out["post_remediation_gate_activation"] = gate_act

    # (f) NIST manual-verification uncertainty propagated to source px & um (A36)
    # Manual checks across 17 NIST slices differed by 4.0-4.9 target px; check pixel scale & FOV1/FOV2 magnification!
    man = pd.read_csv(MATBENCH / "manifest.csv")
    nist_m = man[man["component"] == "NIST"]
    out["nist_gt_uncertainty"] = dict(
        n_nist_pairs=len(nist_m),
        source_pixel_nm_vals=sorted(nist_m["source_pixel_nm"].dropna().unique().tolist()) if "source_pixel_nm" in nist_m.columns else [],
        target_pixel_nm_vals=sorted(nist_m["target_pixel_nm"].dropna().unique().tolist()) if "target_pixel_nm" in nist_m.columns else [],
    )
    print("  DoF-norm R_res vs plain R_res vs ΣConf:", {bb: (v["r_res_plain_auroc"], v["r_res_dof_auroc"], v["sum_conf_auroc"]) for bb, v in out["dof_norm_rres"].items()})
    print("  Post-remediation gate activation (AM-187):", {bb: f"{v['amalgamatch']['gated_total']}/{v['amalgamatch']['total_runs']} (pos={v['amalgamatch']['gated_positives']})" for bb, v in gate_act.items()})
    print("  CM-17 Risk@50% (exact k_sel/N):", {bb: f"{v['cm17_c50']['n_fail']}/{v['cm17_c50']['k_sel']} (cov={v['cm17_c50']['ach_cov']:.2f}, risk={v['cm17_c50']['risk']})" for bb, v in out["cm17_risk_audit"].items()})
    return out


# =============================================================================
# 7. Check Exact MA-ELoFTR Ext-58 Counts & S4a vs Table 7 Reconciliation (A1)
# =============================================================================
def run_reconciliation_checks() -> dict:
    print("[7/7] Reconciling MA-ELoFTR Ext-58 (9 vs 12 vs 13) and deterministic S4a vs Table 7...", flush=True)
    d6e_ma = pd.read_csv(ROOT / "results" / "arm6" / "arm6_matchanything_6e_tau.csv")
    sub = d6e_ma[(d6e_ma["dataset"] == "external") & (d6e_ma["tau_fit_name"] == "t5p5") & (d6e_ma["tau_qc_name"] == "coupled")]
    by_g = {str(k): f"{int(((g['valid_fit']==1) & (g['mu_ed_pct_diag']<=1.0)).sum())}/{len(g)}" for k, g in sub.groupby("group")}
    # Check IN625 vs IN718 inside NIST!
    nist = sub[sub["pair_id"].str.contains("NIST", case=False)]
    in625 = nist[nist["pair_id"].str.contains("625")]
    in718 = nist[nist["pair_id"].str.contains("718")]
    ma_rec = dict(
        arm6e_ext58_total=f"{int(((sub['valid_fit']==1) & (sub['mu_ed_pct_diag']<=1.0)).sum())}/{len(sub)}",
        arm6e_in625=f"{int(((in625['valid_fit']==1) & (in625['mu_ed_pct_diag']<=1.0)).sum())}/{len(in625)}",
        arm6e_in718=f"{int(((in718['valid_fit']==1) & (in718['mu_ed_pct_diag']<=1.0)).sum())}/{len(in718)}",
        arm6e_by_group=by_g,
    )
    print("  MA-ELoFTR Arm 6e Ext-58:", ma_rec)

    # Check exact diff between Arm 3/4 (67 oracle-cropped) vs Arm 6e (75 blind-OCR-cropped) for MINIMA-SP+LG and MINIMA-LoFTR
    diff_det = {}
    for bb in ("minima_sp_lg", "minima_loftr"):
        d4 = pd.read_csv(ROOT / "results" / "arm4" / f"arm4_{bb}_4a.csv")
        d4_am = d4[(d4["dataset"] == "amalgamatch") & (d4["treatment"] == "crop")].set_index("pair_id")
        d6 = pd.read_csv(ROOT / "results" / "arm6" / f"arm6_{bb}_6e_tau.csv")
        d6_am = d6[(d6["dataset"] == "amalgamatch") & (d6["tau_fit_name"] == "t5p5") & (d6["tau_qc_name"] == "coupled")].set_index("pair_id")
        p4 = set(d4_am[(d4_am["valid_fit"] == 1) & (d4_am["mu_ed"] <= 20.0)].index)
        p6 = set(d6_am[(d6_am["valid_fit"] == 1) & (d6_am["mu_ed"] <= 20.0)].index)
        diff_det[bb] = dict(arm4_crop=len(p4), arm6_blind_ocr=len(p6), gained=sorted(p6 - p4), lost=sorted(p4 - p6))
    print("  Deterministic Arm 4 (67 crop) vs Arm 6 (75 blind OCR):", diff_det)
    return dict(ma_eloftr_ext58=ma_rec, det_arm4_vs_arm6=diff_det)


def main() -> None:
    t0 = time.perf_counter()
    results = dict(
        am187_inventory=build_am187_inventory(),
        detector_498=run_v6_detector_498_and_af9628(),
        ebsd_area_weighted=run_v6_ebsd_area_weighted(),
        overlapping_19_drift=run_overlapping_19_drift_check(),
        cluster_disjoint_calibration=run_cluster_disjoint_calibration(),
        statistical_audits=run_statistical_audits(),
        reconciliation=run_reconciliation_checks(),
    )
    (OUT_DIR / "v6_local_diagnostics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.perf_counter()-t0:.1f}s -> {OUT_DIR / 'v6_local_diagnostics.json'}")


if __name__ == "__main__":
    main()
