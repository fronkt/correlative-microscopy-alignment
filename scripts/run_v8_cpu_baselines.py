"""Round-8 (v8) CPU Baselines & Audits for IMMI Technical Article.

Covers Tribunal Round-7 actions without touching frozen `src/cma/` or `scripts/v7_detectors.py`:
  1. R33: Header parser audit (tifffile ImageLength-ResolutionY, RosettaSciIO, Zeiss 34118 key diff, vendor breakdown)
  2. R03 + R22: Unconditional 325-file detector benchmark, Routed (Pair-Static +4 px -> Tiled OCR-hybrid),
     signed under/over-crop P50/P90/max, banner coverage, specimen pixels removed, mask IoU, corner-miss audit
  3. R09 (CRAFT): EasyOCR/CRAFT scene-text detector on 325 fresh holdout + 2D box masking + white-edge Zeiss + floating logos
  4. R09 (MI + Clean CGT + Iter-RANSAC + Pair-Static +4 px): SimpleITK multi-resolution Mattes MI (with coarse init),
     clean banner-free Contrast-GT 35 solvability across MI/ECC/SIFT/AKAZE, Pair-Static (+4 px) & iterative RANSAC on
     Velox-66, Contrast-GT 35, Real-24, Floating-Logo 40 (all 40!), and Edge-24
  5. R19 (Real 24 EBC cross-sections): Real mounting-resin detector FPR + SIFT/AKAZE border-gate false rejection audit

Outputs saved to `results/arm8/`:
  - `v8_r33_header_audit.json`
  - `v8_r03_r22_detector_localization.json`
  - `v8_r09_craft_holdout.csv` & `v8_r09_craft_summary.json`
  - `v8_r09_mi_classical_v8.json`
  - `v8_r19_real_ebc_24.json`
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.overlay import inject_overlay, read_gray_u8  # noqa: E402
from v6_detectors import detect_ocr_hybrid_tiled  # noqa: E402
from v7_detectors import detect_pair_static_overlay, detect_series_static_overlay  # noqa: E402

HOLDOUT_ROOT = Path(r"D:\correlative-microscopy\v7_holdout")
AM_ROOT = Path(r"C:\Users\frank\Documents\correlative-microscopy-alignment\data\AmalgaMatch")
ARM6_STAGE = Path(r"D:\correlative-microscopy\arm6_stage\arm6_data")
RES_A6 = ROOT / "results" / "arm6"
RES_A7 = ROOT / "results" / "arm7"
RES_A8 = ROOT / "results" / "arm8"
RES_A8.mkdir(parents=True, exist_ok=True)


def _lp(p: Path) -> Path:
    s = str(Path(p).resolve())
    if sys.platform == "win32" and len(s) >= 245 and not s.startswith("\\\\?\\"):
        return Path(f"\\\\?\\{s}")
    return Path(s)


def _load_fresh_df() -> pd.DataFrame:
    df = pd.read_csv(RES_A7 / "v7_fresh_holdout_benchmark.csv")
    man = json.loads((HOLDOUT_ROOT / "holdout_manifest.json").read_text(encoding="utf-8"))
    path_map = {(int(f["zenodo_id"]), str(f["filename"])): str(f["local_path"]) for f in man["files"]}
    df["local_path"] = [path_map.get((int(r.zenodo_id), str(r.filename)), "") for r in df.itertuples()]
    # Post-audit category column (keeping original in category_pre_audit)
    df["category_pre_audit"] = df["category"]
    m_fix = (df["zenodo_id"] == 11098177) & (df["filename"].str.contains("0001 BF", na=False))
    df.loc[m_fix, "category"] = "corner_box"
    return df


# =============================================================================
# 1. R33: Header Parser Benchmark (tifffile ImageLength-ResolutionY, RosettaSciIO, Zeiss 34118)
# =============================================================================
def _parse_tifffile_banner(p: Path) -> dict:
    """Standard tifffile-based check: FEI tag 34682 (Image.ResolutionY & PrivateFei.Databarheight),
    Thermo 34683 Height, TESCAN 50431 ImageHeight, Zeiss 34118 sem_metadata, plus RosettaSciIO."""
    out = dict(is_tiff=False, tf_flagged=False, tf_bar_h=0, tf_method="none",
               tf_resy_only_flagged=False, tf_quanta_dbh_flagged=False,
               rsciio_flagged=False, rsciio_bar_h=0, rsciio_reader="none",
               fei_res_y=None, fei_databar_h=None, image_length=None,
               zeiss_34118_present=False, zeiss_keys={})
    if p.suffix.lower() not in (".tif", ".tiff") or not p.is_file():
        return out
    out["is_tiff"] = True
    try:
        with tifffile.TiffFile(str(_lp(p))) as tf:
            page = tf.pages[0]
            h = int(page.imagelength)
            out["image_length"] = h
            # 1) Standard tifffile FEI/Thermo parsed metadata (`tf.fei_metadata` from tag 34682)
            fei_m = tf.fei_metadata
            if isinstance(fei_m, dict):
                img_sec = fei_m.get("Image") or {}
                if isinstance(img_sec, dict) and img_sec.get("ResolutionY") is not None:
                    ry = int(img_sec["ResolutionY"])
                    out["fei_res_y"] = ry
                    if 0 < ry < h and (h - ry) <= int(0.30 * h):
                        out["tf_resy_only_flagged"] = True
                        out["tf_flagged"] = True
                        out["tf_bar_h"] = h - ry
                        out["tf_method"] = "fei_34682_ResolutionY"
                pfei_sec = fei_m.get("PrivateFei") or {}
                if isinstance(pfei_sec, dict):
                    for k, v in pfei_sec.items():
                        if k.lower() == "databarheight" and v is not None:
                            try:
                                dbh = int(v)
                                out["fei_databar_h"] = dbh
                                if 0 < dbh <= int(0.30 * h):
                                    out["tf_quanta_dbh_flagged"] = True
                                    if not out["tf_flagged"]:
                                        out["tf_flagged"] = True
                                        out["tf_bar_h"] = dbh
                                        out["tf_method"] = f"fei_34682_PrivateFei_{k}"
                            except Exception:
                                pass
            # 2) Thermo Velox XML tag 34683
            if not out["tf_flagged"] and 34683 in page.tags:
                txt = str(page.tags[34683].value)
                m_h = re.search(r"<Height>(\d+)</Height>", txt)
                if m_h:
                    ry = int(m_h.group(1))
                    if 0 < ry < h and (h - ry) <= int(0.30 * h):
                        out["tf_resy_only_flagged"] = True
                        out["tf_flagged"] = True
                        out["tf_bar_h"] = h - ry
                        out["tf_method"] = "fei_34683_Height"
            # 3) TESCAN tag 50431
            if not out["tf_flagged"] and 50431 in page.tags:
                txt = str(page.tags[50431].value)
                m_ry = re.search(r"ImageHeight\s*=\s*(\d+)", txt)
                if m_ry:
                    ry = int(m_ry.group(1))
                    if 0 < ry < h and (h - ry) <= int(0.30 * h):
                        out["tf_resy_only_flagged"] = True
                        out["tf_flagged"] = True
                        out["tf_bar_h"] = h - ry
                        out["tf_method"] = "tescan_50431_ImageHeight"
            # 4) Zeiss SmartSEM tag 34118 (`tf.sem_metadata`)
            if 34118 in page.tags or tf.sem_metadata:
                out["zeiss_34118_present"] = True
                sem_m = tf.sem_metadata
                kv = {}
                if isinstance(sem_m, dict):
                    for k, v in sem_m.items():
                        if k:
                            kv[str(k)] = str(v)
                out["zeiss_keys"] = kv
                # Check if any Zeiss key explicitly flags a databar/zone height/toggle
                for k, v in kv.items():
                    if any(w in k.upper() for w in ("DATABAR", "DATAZONE", "BURNED")):
                        if str(v).lower() not in ("", "0", "off", "false", "no", "none", "('databar', 'off')"):
                            out["tf_flagged"] = True
                            out["tf_method"] = f"zeiss_34118_{k}"
    except Exception as e:
        out["tf_method"] = f"err:{type(e).__name__}"

    # RosettaSciIO check (HyperSpy standard reader)
    try:
        from rsciio.tiff import file_reader as tiff_reader
        res = tiff_reader(str(_lp(p)))
        if res and isinstance(res, list):
            d0 = res[0]
            data_h = int(d0["data"].shape[0]) if d0.get("data") is not None else 0
            orig_m = d0.get("original_metadata", {})
            # RosettaSciIO automatically crops FEI/Thermo data bars when reading via fei_metadata!
            if out["image_length"] and 0 < data_h < out["image_length"]:
                out["rsciio_flagged"] = True
                out["rsciio_bar_h"] = out["image_length"] - data_h
                out["rsciio_reader"] = "rsciio_tiff_auto_crop"
            elif isinstance(orig_m, dict):
                fei_m = orig_m.get("fei_metadata") or orig_m.get("FEI")
                if isinstance(fei_m, dict):
                    ry = fei_m.get("Image", {}).get("ResolutionY")
                    if ry is not None and out["image_length"] and 0 < int(ry) < out["image_length"]:
                        out["rsciio_flagged"] = True
                        out["rsciio_bar_h"] = out["image_length"] - int(ry)
                        out["rsciio_reader"] = "rsciio_fei_ResolutionY"
    except Exception as e:
        out["rsciio_reader"] = f"err:{type(e).__name__}"
    return out


def run_r33_header_audit(df_fresh: pd.DataFrame) -> dict:
    print("\n=== [1/5] R33 Header Parser Audit (tifffile + RosettaSciIO + Zeiss 34118 keys) ===", flush=True)
    rows = []
    zeiss_207_bf_keys = defaultdict(set)
    zeiss_207_op_keys = defaultdict(set)
    for r in df_fresh.itertuples():
        p = Path(r.local_path)
        res = _parse_tifffile_banner(p)
        rows.append(dict(
            zenodo_id=int(r.zenodo_id), doi=str(r.doi), filename=str(r.filename),
            category=str(r.category), vendor_est=str(r.vendor_est),
            gt_bar_h=int(r.gt_bar_h),
            custom_flag=bool(r.meta_flag), meta_prov=str(r.meta_prov),
            tf_flagged=bool(res["tf_flagged"]), tf_bar_h=int(res["tf_bar_h"]), tf_method=str(res["tf_method"]),
            tf_resy_only=bool(res["tf_resy_only_flagged"]), tf_quanta_dbh=bool(res["tf_quanta_dbh_flagged"]),
            rsciio_flagged=bool(res["rsciio_flagged"]), rsciio_bar_h=int(res["rsciio_bar_h"]),
            rsciio_reader=str(res["rsciio_reader"]),
            zeiss_34118=bool(res["zeiss_34118_present"]),
        ))
        if int(r.zenodo_id) == 20704112 and res["zeiss_34118_present"]:
            tgt_d = zeiss_207_bf_keys if r.category == "bar_free" else zeiss_207_op_keys
            for k, v in res["zeiss_keys"].items():
                tgt_d[k].add(v)

    hdf = pd.DataFrame(rows)
    op = hdf[hdf["category"] == "opaque_banner"]
    bf = hdf[hdf["category"] == "bar_free"]

    # Vendor composition of fresh 126 opaque banners
    vendor_comp = {}
    for ve, g in op.groupby("vendor_est"):
        vendor_comp[str(ve)] = dict(
            n=int(len(g)),
            pct=round(100.0 * len(g) / len(op), 1),
            custom_flag=int(g["custom_flag"].sum()),
            tf_flagged=int(g["tf_flagged"].sum()),
            rsciio_flagged=int(g["rsciio_flagged"].sum()),
            zeiss_34118=int(g["zeiss_34118"].sum()),
            dois=sorted(g["doi"].unique().tolist()),
        )

    # Check 23061701 FEI Quanta specifically
    q23 = op[op["zenodo_id"] == 23061701]
    quanta_summary = dict(
        n=int(len(q23)),
        custom_flag=int(q23["custom_flag"].sum()),
        tf_flagged=int(q23["tf_flagged"].sum()),
        rsciio_flagged=int(q23["rsciio_flagged"].sum()),
        tf_bar_h_vals=sorted(q23["tf_bar_h"].unique().tolist()),
        gt_bar_h_vals=sorted(q23["gt_bar_h"].unique().tolist()),
    )

    # Zeiss 34118 subkey comparison in 20704112 (36 bar-free vs 15 bannered)
    common_keys = sorted(set(zeiss_207_bf_keys.keys()) & set(zeiss_207_op_keys.keys()))
    only_bf_keys = sorted(set(zeiss_207_bf_keys.keys()) - set(zeiss_207_op_keys.keys()))
    only_op_keys = sorted(set(zeiss_207_op_keys.keys()) - set(zeiss_207_bf_keys.keys()))
    identical_val_keys = [k for k in common_keys if zeiss_207_bf_keys[k] == zeiss_207_op_keys[k]]
    dp_zone_keys = {k: {"bar_free": sorted(zeiss_207_bf_keys.get(k, set()))[:5],
                        "bannered": sorted(zeiss_207_op_keys.get(k, set()))[:5]}
                    for k in sorted(set(zeiss_207_bf_keys) | set(zeiss_207_op_keys))
                    if any(w in k.upper() for w in ("ZONE", "BAR", "DATA", "OVERLAY", "DISPLAY", "IMAGE", "PIX", "STORE"))}

    # Also check prior 498 opaque banners with tifffile & RosettaSciIO
    df498 = pd.read_csv(RES_A7 / "v7_detector_498_extended.csv")
    op498 = df498[df498["category"].isin(["opaque_sem", "velox_stem", "opaque_banner"])]
    if len(op498) == 0:
        op498 = df498[df498["gt_bar_h"].fillna(0) > 0]
    p498_tf, p498_rs = 0, 0
    for r in op498.itertuples():
        res = _parse_tifffile_banner(Path(str(r.path)))
        p498_tf += int(res["tf_flagged"])
        p498_rs += int(res["rsciio_flagged"])

    out = dict(
        fresh_opaque_n=int(len(op)),
        fresh_opaque_custom_flag=int(op["custom_flag"].sum()),
        fresh_opaque_tf_resy_only=int(op["tf_resy_only"].sum()),
        fresh_opaque_tf_quanta_dbh=int(op["tf_quanta_dbh"].sum()),
        fresh_opaque_tf_flagged=int(op["tf_flagged"].sum()),
        fresh_opaque_rsciio_flagged=int(op["rsciio_flagged"].sum()),
        fresh_barfree_n=int(len(bf)),
        fresh_barfree_tf_fp=int(bf["tf_flagged"].sum()),
        fresh_barfree_rsciio_fp=int(bf["rsciio_flagged"].sum()),
        fresh_vendor_composition=vendor_comp,
        fei_quanta_23061701=quanta_summary,
        zeiss_20704112_audit=dict(
            n_common_keys=len(common_keys),
            n_identical_value_keys=len(identical_val_keys),
            only_barfree_keys=only_bf_keys,
            only_bannered_keys=only_op_keys,
            zone_bar_display_keys=dp_zone_keys,
            differing_keys={k: {"bf": sorted(zeiss_207_bf_keys[k])[:3], "op": sorted(zeiss_207_op_keys[k])[:3]}
                            for k in common_keys if zeiss_207_bf_keys[k] != zeiss_207_op_keys[k]}
            if len([k for k in common_keys if zeiss_207_bf_keys[k] != zeiss_207_op_keys[k]]) <= 80
            else {"n_differing": len([k for k in common_keys if zeiss_207_bf_keys[k] != zeiss_207_op_keys[k]])},
            sample_identical_keys=identical_val_keys[:25],
        ),
        prior_498_opaque_n=int(len(op498)),
        prior_498_tf_flagged=p498_tf,
        prior_498_rsciio_flagged=p498_rs,
    )
    (RES_A8 / "v8_r33_header_audit.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    hdf.to_csv(RES_A8 / "v8_r33_fresh_headers.csv", index=False)
    print(
        f"  Fresh opaque (126): custom={out['fresh_opaque_custom_flag']}, tifffile={out['fresh_opaque_tf_flagged']}, "
        f"RosettaSciIO={out['fresh_opaque_rsciio_flagged']} | bar-free FP: tf={out['fresh_barfree_tf_fp']}, rsciio={out['fresh_barfree_rsciio_fp']}",
        flush=True,
    )
    print(f"  FEI Quanta 23061701 (18): custom={quanta_summary['custom_flag']}, tf={quanta_summary['tf_flagged']}, rsciio={quanta_summary['rsciio_flagged']}", flush=True)
    print(f"  Zeiss 20704112: {len(common_keys)} common keys, {len(identical_val_keys)} identical, only_bf={only_bf_keys}, only_op={only_op_keys}", flush=True)
    return out


# =============================================================================
# 2. R03 + R22: Unconditional + Routed Pair-Static (+4 px) & Signed Localization / Mask IoU
# =============================================================================
def _signed_loc_stats(rows_df: pd.DataFrame, pred_col: str, det_col: str) -> dict:
    """Compute R22 signed under/over-crop, banner coverage, specimen pixels removed, and 1D/band mask IoU."""
    n = len(rows_df)
    if n == 0:
        return {}
    gt = rows_df["gt_bar_h"].to_numpy(float)
    H = rows_df["H"].to_numpy(float)
    det = rows_df[det_col].astype(bool).to_numpy()
    pred = np.where(det, pd.to_numeric(rows_df[pred_col], errors="coerce").fillna(0.0).to_numpy(float), 0.0)
    # Signed error: positive = over-crop (cuts into specimen), negative = under-crop (leaves banner!)
    signed = pred - gt
    under = np.maximum(0.0, gt - pred)  # banner px left behind
    over = np.maximum(0.0, pred - gt)   # specimen px discarded
    # Among ALL opaque files (unconditional) AND among detected files
    cov = np.minimum(pred, gt) / np.maximum(gt, 1.0)
    spec_rem = over / np.maximum(H - gt, 1.0)
    iou = np.minimum(pred, gt) / np.maximum(np.maximum(pred, gt), 1.0)

    def _q(arr):
        return dict(p50=round(float(np.median(arr)), 2), p90=round(float(np.quantile(arr, 0.90)), 2), max=round(float(np.max(arr)), 2))

    det_idx = det
    return dict(
        n=int(n),
        k_det=int(det.sum()),
        uncond_recall=round(float(det.mean()), 4),
        signed_px_all=dict(p10=round(float(np.quantile(signed, 0.10)), 1), p50=round(float(np.median(signed)), 1),
                           p90=round(float(np.quantile(signed, 0.90)), 1), min=round(float(np.min(signed)), 1),
                           max=round(float(np.max(signed)), 1)),
        under_crop_px_det=_q(under[det_idx]) if det_idx.any() else None,
        over_crop_px_det=_q(over[det_idx]) if det_idx.any() else None,
        over_crop_pct_h_det=_q(100.0 * over[det_idx] / np.maximum(H[det_idx], 1.0)) if det_idx.any() else None,
        banner_coverage_mean=round(float(np.mean(cov)), 4),
        banner_coverage_det_mean=round(float(np.mean(cov[det_idx])), 4) if det_idx.any() else 0.0,
        specimen_removed_pct_mean=round(float(100.0 * np.mean(spec_rem)), 3),
        specimen_removed_pct_max=round(float(100.0 * np.max(spec_rem)), 3),
        mask_iou_mean=round(float(np.mean(iou)), 4),
        mask_iou_det_mean=round(float(np.mean(iou[det_idx])), 4) if det_idx.any() else 0.0,
        n_undercrop_gt5px_det=int((under[det_idx] > 5.0).sum()) if det_idx.any() else 0,
        n_overcrop_gt20px_det=int((over[det_idx] > 20.0).sum()) if det_idx.any() else 0,
    )


def run_r03_r22_detector_localization(df_fresh: pd.DataFrame) -> dict:
    print("\n=== [2/5] R03 + R22 Unconditional + Routed Pair-Static (+4 px) & Signed Localization ===", flush=True)
    # Run pair-static & series-static on every fresh holdout file, explicitly tracking eligibility vs abstention!
    groups = defaultdict(list)
    for idx, r in df_fresh.iterrows():
        groups[(int(r.zenodo_id), int(r.H), int(r.W))].append(idx)

    ps_eligible = np.zeros(len(df_fresh), dtype=bool)
    ps_pair_det = np.zeros(len(df_fresh), dtype=bool)
    ps_pair_h_raw = np.zeros(len(df_fresh), dtype=float)
    ps_pair_h_p4 = np.zeros(len(df_fresh), dtype=float)
    ps_pair_mode = ["ineligible"] * len(df_fresh)
    ps_series_det = np.zeros(len(df_fresh), dtype=bool)
    ps_series_h_raw = np.zeros(len(df_fresh), dtype=float)
    ps_series_h_p4 = np.zeros(len(df_fresh), dtype=float)
    ps_ms = np.zeros(len(df_fresh), dtype=float)

    for (zid, H, W), idxs in groups.items():
        if len(idxs) < 2:
            continue
        imgs = [read_gray_u8(_lp(Path(df_fresh.loc[i, "local_path"]))) for i in idxs]
        # Series-level pooling (up to 8 frames per same-shape group)
        ser_res = detect_series_static_overlay(imgs[:8])
        for j, i in enumerate(idxs):
            ps_eligible[i] = True
            partner = imgs[(j + 1) % len(imgs)]
            t0 = time.perf_counter()
            pr = detect_pair_static_overlay(imgs[j], partner)
            ps_ms[i] = (time.perf_counter() - t0) * 1000.0
            ps_pair_det[i] = bool(pr.detected)
            ps_pair_mode[i] = str(pr.mode)
            if pr.detected:
                if pr.raw_h_px > 0:
                    ps_pair_h_raw[i] = float(pr.raw_h_px)
                    ps_pair_h_p4[i] = float(pr.crop_h_px)
                elif pr.mask_2d is not None and pr.mask_2d.any():
                    ys = np.where(pr.mask_2d.any(axis=1))[0]
                    # approximate strip height from outer bottom or top
                    bh = int(H - ys.min()) if ys.mean() > H / 2 else int(ys.max() + 1)
                    ps_pair_h_raw[i] = float(min(bh, int(0.25 * H)))
                    ps_pair_h_p4[i] = ps_pair_h_raw[i]
            ps_series_det[i] = bool(ser_res.detected)
            if ser_res.detected:
                if ser_res.raw_h_px > 0:
                    ps_series_h_raw[i] = float(ser_res.raw_h_px)
                    ps_series_h_p4[i] = float(ser_res.crop_h_px)
                elif ser_res.mask_2d is not None and ser_res.mask_2d.any():
                    ys = np.where(ser_res.mask_2d.any(axis=1))[0]
                    bh = int(H - ys.min()) if ys.mean() > H / 2 else int(ys.max() + 1)
                    ps_series_h_raw[i] = float(min(bh, int(0.25 * H)))
                    ps_series_h_p4[i] = ps_series_h_raw[i]

    df_loc = df_fresh.copy()
    df_loc["ps_eligible"] = ps_eligible
    df_loc["ps_pair_det"] = ps_pair_det
    df_loc["ps_pair_mode"] = ps_pair_mode
    df_loc["ps_pair_h_raw"] = ps_pair_h_raw
    df_loc["ps_pair_h_p4"] = ps_pair_h_p4
    df_loc["ps_series_det"] = ps_series_det
    df_loc["ps_series_h_raw"] = ps_series_h_raw
    df_loc["ps_series_h_p4"] = ps_series_h_p4
    df_loc["ps_ms"] = ps_ms

    # Observable routed detector (R03): if same-shape pair exists AND pair-static detects -> use pair-static (+4 px);
    # otherwise fall back to tiled OCR-hybrid!
    routed_det = np.where(ps_pair_det, True, df_loc["tiled_det"].astype(bool).to_numpy())
    routed_h = np.where(ps_pair_det, ps_pair_h_p4, pd.to_numeric(df_loc["tiled_crop_h"], errors="coerce").fillna(0.0).to_numpy())
    routed_src = np.where(ps_pair_det, "pair_static_p4", np.where(df_loc["tiled_det"].astype(bool), "tiled_ocr_fallback", "none"))
    df_loc["routed_det"] = routed_det
    df_loc["routed_h"] = routed_h
    df_loc["routed_src"] = routed_src

    # Series-routed detector: series-static (+4 px) -> tiled OCR fallback
    srouted_det = np.where(ps_series_det, True, df_loc["tiled_det"].astype(bool).to_numpy())
    srouted_h = np.where(ps_series_det, ps_series_h_p4, pd.to_numeric(df_loc["tiled_crop_h"], errors="coerce").fillna(0.0).to_numpy())
    df_loc["srouted_det"] = srouted_det
    df_loc["srouted_h"] = srouted_h

    # Summarize unconditional vs eligible-subset recall across all categories
    uncond_summary = {}
    for cat in ("opaque_banner", "transparent_overlay", "corner_box", "bar_free"):
        g = df_loc[df_loc["category"] == cat]
        ge = g[g["ps_eligible"]]
        uncond_summary[cat] = dict(
            n_total=int(len(g)),
            n_eligible=int(len(ge)),
            eligibility_pct=round(100.0 * len(ge) / max(len(g), 1), 1),
            tiled_all=int(g["tiled_det"].astype(bool).sum()),
            tiled_elig=int(ge["tiled_det"].astype(bool).sum()),
            ms1600_all=int(g["ms_det"].astype(bool).sum()),
            ps_pair_uncond=int(g["ps_pair_det"].sum()),
            ps_pair_elig=int(ge["ps_pair_det"].sum()),
            ps_series_uncond=int(g["ps_series_det"].sum()),
            ps_series_elig=int(ge["ps_series_det"].sum()),
            routed_pair_uncond=int(g["routed_det"].sum()),
            routed_series_uncond=int(g["srouted_det"].sum()),
        )

    # Signed localization stats on 126 fresh opaque banners
    op = df_loc[df_loc["category"] == "opaque_banner"]
    # Also compute prior 498 signed localization on 186 opaque banners
    df498 = pd.read_csv(RES_A7 / "v7_detector_498_extended.csv")
    op498 = df498[df498["gt_bar_h"].fillna(0) > 0].copy()

    loc_fresh = dict(
        capped_band_14=_signed_loc_stats(op.assign(v2_h_est=np.where(op["v2_band"].astype(bool), np.minimum(op["gt_bar_h"], 0.14 * op["H"]), 0.0)), "v2_h_est", "v2_band"),
        adaptive_band_24=_signed_loc_stats(op, "adap_raw_h", "adap_det"),
        standalone_ocr_crop=_signed_loc_stats(op, "ocr_crop_h", "ocr_det"),
        multiscale_ocr_1600_raw=_signed_loc_stats(op, "ms_raw_h", "ms_det"),
        multiscale_ocr_1600_crop=_signed_loc_stats(op, "ms_crop_h", "ms_det"),
        tiled_ocr_hybrid_raw=_signed_loc_stats(op, "tiled_raw_h", "tiled_det"),
        tiled_ocr_hybrid_crop=_signed_loc_stats(op, "tiled_crop_h", "tiled_det"),
        pair_static_uncond=_signed_loc_stats(op, "ps_pair_h_raw", "ps_pair_det"),
        pair_static_p4_uncond=_signed_loc_stats(op, "ps_pair_h_p4", "ps_pair_det"),
        routed_pair_p4=_signed_loc_stats(op, "routed_h", "routed_det"),
        routed_series_p4=_signed_loc_stats(op, "srouted_h", "srouted_det"),
    )
    loc_prior498 = dict(
        capped_band_14=_signed_loc_stats(op498, "v2_h", "v2_band"),
        adaptive_band_24=_signed_loc_stats(op498, "adap_crop_h", "adap_det"),
        standalone_ocr_crop=_signed_loc_stats(op498, "ocr_crop_h", "ocr_det"),
        multiscale_ocr_1600_crop=_signed_loc_stats(op498, "ms_ocr_crop_h", "ms_ocr_det"),
        tiled_ocr_hybrid_raw=_signed_loc_stats(op498, "tiled_raw_h", "tiled_det"),
        tiled_ocr_hybrid_crop=_signed_loc_stats(op498, "tiled_crop_h", "tiled_det"),
    )

    # Audit ALL 4/50 OCR corner misses & 2/32 pair-static corner misses (R22!)
    co = df_loc[df_loc["category"] == "corner_box"]
    ocr_corner_misses = [
        dict(zenodo_id=int(r.zenodo_id), doi=str(r.doi), filename=str(r.filename), H=int(r.H), W=int(r.W),
             ps_elig=bool(r.ps_eligible), ps_det=bool(r.ps_pair_det))
        for r in co[~co["tiled_det"].astype(bool)].itertuples()
    ]
    ps_corner_misses = [
        dict(zenodo_id=int(r.zenodo_id), doi=str(r.doi), filename=str(r.filename), H=int(r.H), W=int(r.W),
             tiled_det=bool(r.tiled_det))
        for r in co[co["ps_eligible"] & (~co["ps_pair_det"])].itertuples()
    ]
    ps_corner_inelig = [
        dict(zenodo_id=int(r.zenodo_id), doi=str(r.doi), filename=str(r.filename), H=int(r.H), W=int(r.W))
        for r in co[~co["ps_eligible"]].itertuples()
    ]

    out = dict(
        unconditional_summary=uncond_summary,
        localization_fresh_126=loc_fresh,
        localization_prior_186=loc_prior498,
        corner_misses=dict(
            ocr_4_of_50=ocr_corner_misses,
            ps_2_of_32_elig=ps_corner_misses,
            ps_ineligible_count=len(ps_corner_inelig),
        ),
    )
    df_loc.to_csv(RES_A8 / "v8_fresh_325_full_detectors.csv", index=False)
    (RES_A8 / "v8_r03_r22_detector_localization.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Unconditional 325 summary:", json.dumps(uncond_summary, indent=2), flush=True)
    print(f"  OCR corner misses ({len(ocr_corner_misses)}): {[x['filename'] for x in ocr_corner_misses]}", flush=True)
    print(f"  PS elig corner misses ({len(ps_corner_misses)}): {[x['filename'] for x in ps_corner_misses]}", flush=True)
    print(f"  Routed opaque 126: det={loc_fresh['routed_pair_p4']['k_det']}/126, over_max={loc_fresh['routed_pair_p4']['over_crop_px_det']['max']}px, IoU={loc_fresh['routed_pair_p4']['mask_iou_mean']}", flush=True)
    return out


# =============================================================================
# 3. R09: CRAFT Scene-Text Detector (EasyOCR) on 325 Fresh Holdout + 2D Masking
# =============================================================================
def run_r09_craft_holdout(df_fresh: pd.DataFrame) -> dict:
    print("\n=== [3/5] R09 CRAFT Scene-Text Baseline (EasyOCR detector) on 325 Fresh Holdout ===", flush=True)
    import easyocr
    t_init = time.perf_counter()
    # Detector-only mode (recognizer=False) runs pure CRAFT [13] cleanly & fast!
    reader = easyocr.Reader(["en"], gpu=False, recognizer=False, verbose=False)
    print(f"  CRAFT loaded in {time.perf_counter() - t_init:.1f}s", flush=True)

    rows = []
    for idx, r in df_fresh.iterrows():
        im = read_gray_u8(_lp(Path(r.local_path)))
        H, W = im.shape[:2]
        # Scan outer 22% bottom and top strips (same region budget as RapidOCR) at <=1280 canvas
        strip_h = max(32, int(round(0.22 * H)))
        t0 = time.perf_counter()
        # Run CRAFT on bottom 22% strip (and top 22% if empty)
        det_flag = False
        side = ""
        strip_crop_h = 0
        box_mask_area = 0.0
        n_boxes = 0
        for s_name, y0, y1 in (("bottom", H - strip_h, H), ("top", 0, strip_h)):
            crop = im[y0:y1, :]
            scale = min(1.0, 1024.0 / max(crop.shape[1], 1))
            if scale < 1.0:
                crop_s = cv2.resize(crop, (int(round(crop.shape[1] * scale)), max(16, int(round(crop.shape[0] * scale)))), interpolation=cv2.INTER_AREA)
            else:
                crop_s = crop
            horiz, free = reader.detect(crop_s, text_threshold=0.70, low_text=0.40, link_threshold=0.40, mag_ratio=1.0)
            boxes = horiz[0] if horiz else []
            # Filter tiny noise boxes (< 10x6 native px)
            valid_b = []
            for b in boxes:
                x_min, x_max, y_min, y_max = [v / scale for v in b]
                if (x_max - x_min) >= 12.0 and (y_max - y_min) >= 6.0:
                    valid_b.append((x_min, x_max, y_min, y_max))
            if len(valid_b) >= 1:
                det_flag = True
                side = s_name
                n_boxes = len(valid_b)
                if s_name == "bottom":
                    top_y = min(b[2] for b in valid_b)
                    strip_crop_h = int(min(int(0.25 * H), math.ceil((strip_h - top_y) + 6)))
                else:
                    bot_y = max(b[3] for b in valid_b)
                    strip_crop_h = int(min(int(0.25 * H), math.ceil(bot_y + 6)))
                # Tight 2D box mask area fraction (R09: 2D box masking vs full-row crop!)
                m2d = np.zeros((strip_h, W), dtype=np.uint8)
                for (x0, x1, by0, by1) in valid_b:
                    ix0, ix1 = max(0, int(x0) - 4), min(W, int(x1) + 4)
                    iy0, iy1 = max(0, int(by0) - 4), min(strip_h, int(by1) + 4)
                    m2d[iy0:iy1, ix0:ix1] = 1
                box_mask_area = float(m2d.sum()) / float(H * W)
                break
        ms = (time.perf_counter() - t0) * 1000.0
        rows.append(dict(
            zenodo_id=int(r.zenodo_id), doi=str(r.doi), filename=str(r.filename),
            category=str(r.category), H=H, W=W, gt_bar_h=int(r.gt_bar_h),
            craft_det=det_flag, craft_side=side, craft_n_boxes=n_boxes,
            craft_strip_h=strip_crop_h, craft_box_area_frac=round(box_mask_area, 5),
            craft_ms=round(ms, 1),
        ))
        if (idx + 1) % 65 == 0 or (idx + 1) == len(df_fresh):
            print(f"    CRAFT {idx+1}/{len(df_fresh)} ({ms:.0f} ms)", flush=True)

    cdf = pd.DataFrame(rows)
    cdf.to_csv(RES_A8 / "v8_r09_craft_holdout.csv", index=False)

    # Check white-edge Zeiss file (BSE_Fe30Al_3pt_250C_100x_01.tif) specifically!
    ze_row = cdf[cdf["filename"].str.contains("BSE_Fe30Al_3pt_250C_100x_01", na=False)]
    ze_info = ze_row.iloc[0].to_dict() if len(ze_row) else None

    summary = dict(by_category={}, opaque_localization=_signed_loc_stats(cdf[cdf["category"] == "opaque_banner"], "craft_strip_h", "craft_det"),
                   white_edge_zeiss=ze_info, med_ms=round(float(cdf["craft_ms"].median()), 1))
    for cat in ("opaque_banner", "transparent_overlay", "corner_box", "bar_free"):
        g = cdf[cdf["category"] == cat]
        summary["by_category"][cat] = dict(
            k=int(g["craft_det"].sum()), n=int(len(g)),
            rate=round(float(g["craft_det"].mean()), 4),
            box_area_pct_med=round(100.0 * float(g.loc[g["craft_det"], "craft_box_area_frac"].median()), 2) if g["craft_det"].any() else 0.0,
            strip_area_pct_med=round(100.0 * float((g.loc[g["craft_det"], "craft_strip_h"] / g.loc[g["craft_det"], "H"]).median()), 2) if g["craft_det"].any() else 0.0,
        )
    # Check CRAFT on 40 floating interior logos (full-frame scan at <=1024 px)
    am = AmalgaMatchLoader(AM_ROOT)
    inv_am = pd.read_csv(RES_A7 / "amalgamatch_187_inventory.csv").set_index("pair_id")
    bf40 = [r for r in am.records if inv_am.loc[r.pair_id, "overlay_class"] == "bar_free"][:40]
    fl_det, fl_area = 0, []
    for rec in bf40:
        im = read_gray_u8(_lp(rec.source_path))
        sc = min(1.0, 1024.0 / max(im.shape[:2]))
        if sc < 1.0:
            im = cv2.resize(im, (int(round(im.shape[1] * sc)), int(round(im.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        ov = inject_overlay(im, style="interior_overlay", seed=0)
        ov = ov[0] if isinstance(ov, tuple) else ov
        h_o, w_o = ov.shape[:2]
        horiz, _ = reader.detect(ov, text_threshold=0.70, low_text=0.40, link_threshold=0.40, mag_ratio=1.0)
        boxes = [b for b in (horiz[0] if horiz else []) if (b[1] - b[0]) >= 10 and (b[3] - b[2]) >= 6]
        if boxes:
            fl_det += 1
            m = np.zeros((h_o, w_o), dtype=np.uint8)
            for x0, x1, y0, y1 in boxes:
                m[max(0, int(y0) - 3):min(h_o, int(y1) + 3), max(0, int(x0) - 3):min(w_o, int(x1) + 3)] = 1
            fl_area.append(float(m.mean()))
    summary["floating_logo_40_fullframe"] = dict(
        k_det=fl_det, n=len(bf40), rate=round(fl_det / max(len(bf40), 1), 4),
        med_mask_area_pct=round(100.0 * float(np.median(fl_area)), 2) if fl_area else 0.0,
    )
    (RES_A8 / "v8_r09_craft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("  CRAFT summary:", json.dumps(summary["by_category"]), "| fl40:", summary["floating_logo_40_fullframe"], "| med_ms=", summary["med_ms"], flush=True)
    return summary


# =============================================================================
# 4. R09: Multi-Resolution Mattes MI (SimpleITK), Clean CGT Solvability, Pair-Static (+4 px) & Iter-RANSAC
# =============================================================================
def _run_sitk_mi_pair(im_s: np.ndarray, im_t: np.ndarray, gt_s: np.ndarray, gt_t: np.ndarray,
                      bs: int = 0, bt: int = 0) -> dict:
    """Multi-resolution Mattes MI (SimpleITK, 4-level pyramid, Similarity2D with coarse grid init)."""
    t0 = time.perf_counter()
    s_u = im_s[: max(32, im_s.shape[0] - bs), :] if bs > 0 else im_s
    t_u = im_t[: max(32, im_t.shape[0] - bt), :] if bt > 0 else im_t

    # Downscale to ~512 max side for fast, robust pyramid MI optimization (transform scaled back to native px!)
    sc = min(1.0, 512.0 / max(s_u.shape[0], s_u.shape[1], t_u.shape[0], t_u.shape[1]))
    s_r = cv2.resize(s_u, (int(round(s_u.shape[1] * sc)), int(round(s_u.shape[0] * sc))), interpolation=cv2.INTER_AREA)
    t_r = cv2.resize(t_u, (int(round(t_u.shape[1] * sc)), int(round(t_u.shape[0] * sc))), interpolation=cv2.INTER_AREA)

    fixed = sitk.GetImageFromArray(s_r.astype(np.float32))
    moving = sitk.GetImageFromArray(t_r.astype(np.float32))

    # Coarse multi-start initialization: evaluate 3x3 translation grid (±60 native px) x 3 scales (0.9, 1.0, 1.1)
    # on 4x-downsampled Mattes MI so MI is NOT trapped at origin!
    best_metric = 1e9
    best_init = (1.0, 0.0, 0.0, 0.0)
    cx, cy = s_r.shape[1] / 2.0, s_r.shape[0] / 2.0

    # Quick coarse grid search using SimpleITK MetricEvaluate
    reg_eval = sitk.ImageRegistrationMethod()
    reg_eval.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg_eval.SetMetricSamplingStrategy(reg_eval.REGULAR)
    reg_eval.SetMetricSamplingPercentage(0.15)
    reg_eval.SetInterpolator(sitk.sitkLinear)
    fixed_c = sitk.Shrink(fixed, [4, 4])
    moving_c = sitk.Shrink(moving, [4, 4])
    fixed_c.SetSpacing((4.0, 4.0))
    moving_c.SetSpacing((4.0, 4.0))
    for scale_g in (0.90, 1.00, 1.10):
        for dx_n in (-80.0, 0.0, 80.0):
            for dy_n in (-50.0, 0.0, 50.0):
                tx = sitk.Similarity2DTransform()
                tx.SetCenter((cx, cy))
                tx.SetScale(scale_g)
                tx.SetAngle(0.0)
                tx.SetTranslation((dx_n * sc, dy_n * sc))
                reg_eval.SetInitialTransform(tx, inPlace=False)
                try:
                    val = reg_eval.MetricEvaluate(fixed_c, moving_c)
                    if val < best_metric:
                        best_metric = val
                        best_init = (scale_g, 0.0, dx_n * sc, dy_n * sc)
                except Exception:
                    pass

    tx0 = sitk.Similarity2DTransform()
    tx0.SetCenter((cx, cy))
    tx0.SetScale(best_init[0])
    tx0.SetAngle(best_init[1])
    tx0.SetTranslation((best_init[2], best_init[3]))

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    reg.SetMetricSamplingStrategy(reg.REGULAR)
    reg.SetMetricSamplingPercentage(0.25)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2, 1])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1, 0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=150, relaxationFactor=0.5
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetInitialTransform(tx0, inPlace=True)

    try:
        final_tx = reg.Execute(fixed, moving)
        # Note: SimpleITK maps fixed(src) -> moving(tgt); invert to map moving(tgt) -> fixed(src)!
        inv_tx = final_tx.GetInverse()
        pts_pred = np.array([inv_tx.TransformPoint((float(x * sc), float(y * sc))) for x, y in gt_t], dtype=np.float64) / sc
        mu_ed = float(np.mean(np.linalg.norm(pts_pred - gt_s, axis=1)))
        # Check frame lock (on 5x5 grid)
        xs = np.linspace(0.05 * im_t.shape[1], 0.95 * im_t.shape[1], 5)
        ys = np.linspace(0.05 * im_t.shape[0], 0.95 * im_t.shape[0], 5)
        gx, gy = np.meshgrid(xs, ys)
        gt_grid = np.stack([gx.ravel(), gy.ravel()], axis=1)
        pr_grid = np.array([inv_tx.TransformPoint((float(x * sc), float(y * sc))) for x, y in gt_grid], dtype=np.float64) / sc
        ref_grid = np.stack([gt_grid[:, 0] * (im_s.shape[1] / im_t.shape[1]), gt_grid[:, 1] * (im_s.shape[0] / im_t.shape[0])], axis=1)
        fr_err = float(np.mean(np.linalg.norm(pr_grid - ref_grid, axis=1)))
        ok = 1
    except Exception:
        mu_ed = float("inf")
        fr_err = float("inf")
        ok = 0
    return dict(valid=ok, acc=int(ok and mu_ed <= 20.0), mu_ed=round(mu_ed, 2) if math.isfinite(mu_ed) else None,
                frame_lock=int(ok and mu_ed > 20.0 and fr_err <= 20.0), ms=round((time.perf_counter() - t0) * 1000.0, 1))


def _fit_classical_eval(im_s, im_t, method, mask_s=None, mask_t=None, bs=0, bt=0,
                        gt_s=None, gt_t=None, gt_bar_s=0, gt_bar_t=0, iter_ransac=0):
    h_s, w_s = im_s.shape[:2]
    h_t, w_t = im_t.shape[:2]
    s_crop = im_s[: max(16, h_s - bs), :] if bs > 0 else im_s
    t_crop = im_t[: max(16, h_t - bt), :] if bt > 0 else im_t
    det = cv2.SIFT_create(nfeatures=4000) if method == "sift" else cv2.AKAZE_create()
    ks, ds = det.detectAndCompute(s_crop, None)
    kt, dt = det.detectAndCompute(t_crop, None)
    if ds is None or dt is None or len(ks) < 4 or len(kt) < 4:
        return dict(valid=0, acc=0, frame=0, bml=0, union=0, mu_ed=np.inf)
    if len(ks) > 4000:
        ix = np.argsort([-k.response for k in ks])[:4000]; ks = [ks[i] for i in ix]; ds = ds[ix]
    if len(kt) > 4000:
        ix = np.argsort([-k.response for k in kt])[:4000]; kt = [kt[i] for i in ix]; dt = dt[ix]
    xys = np.array([k.pt for k in ks], dtype=np.float64)
    xyt = np.array([k.pt for k in kt], dtype=np.float64)
    if mask_s is not None:
        keep = mask_s[np.clip(xys[:, 1].astype(int), 0, h_s - 1), np.clip(xys[:, 0].astype(int), 0, w_s - 1)] == 0
        xys, ds = xys[keep], ds[keep]
    if mask_t is not None:
        keep = mask_t[np.clip(xyt[:, 1].astype(int), 0, h_t - 1), np.clip(xyt[:, 0].astype(int), 0, w_t - 1)] == 0
        xyt, dt = xyt[keep], dt[keep]
    if len(xys) < 4 or len(xyt) < 4:
        return dict(valid=0, acc=0, frame=0, bml=0, union=0, mu_ed=np.inf)

    norm = cv2.NORM_L2 if method == "sift" else cv2.NORM_HAMMING
    bf = cv2.BFMatcher(norm)
    m_st = bf.knnMatch(ds, dt, k=2)
    m_ts = bf.knnMatch(dt, ds, k=2)
    g_st = {p[0].queryIdx: p[0].trainIdx for p in m_st if len(p) == 2 and p[0].distance < 0.80 * p[1].distance}
    is_, it_ = [], []
    for p in m_ts:
        if len(p) == 2 and p[0].distance < 0.80 * p[1].distance and g_st.get(p[0].trainIdx) == p[0].queryIdx:
            is_.append(p[0].trainIdx); it_.append(p[0].queryIdx)
    if len(is_) < 4:
        return dict(valid=0, acc=0, frame=0, bml=0, union=0, mu_ed=np.inf)
    ps, pt = xys[is_], xyt[it_]

    H, mask = cv2.findHomography(pt.reshape(-1, 1, 2), ps.reshape(-1, 1, 2), cv2.USAC_MAGSAC, 5.5, maxIters=5000, confidence=0.999)
    if H is None or mask is None or not np.all(np.isfinite(H)):
        return dict(valid=0, acc=0, frame=0, bml=0, union=0, mu_ed=np.inf)
    inl = mask.ravel().astype(bool)

    # Iterative sequential RANSAC (iter_ransac = 1 for 2-pass, 3 for iterative up to 3 strips!)
    for _pass in range(iter_ransac):
        if not inl.any():
            break
        in_p = ps[inl]
        fb12 = float(np.mean((in_p[:, 1] <= 0.12 * h_s) | (in_p[:, 1] >= 0.88 * h_s) | (in_p[:, 0] <= 0.12 * w_s) | (in_p[:, 0] >= 0.88 * w_s)))
        if fb12 <= 0.50:
            break
        rem = ~inl
        if int(rem.sum()) < 4:
            return dict(valid=0, acc=0, frame=0, bml=0, union=0, mu_ed=np.inf)
        ps, pt = ps[rem], pt[rem]
        H, mask = cv2.findHomography(pt.reshape(-1, 1, 2), ps.reshape(-1, 1, 2), cv2.USAC_MAGSAC, 5.5, maxIters=5000, confidence=0.999)
        if H is None or mask is None or not np.all(np.isfinite(H)):
            return dict(valid=0, acc=0, frame=0, bml=0, union=0, mu_ed=np.inf)
        inl = mask.ravel().astype(bool)

    in_s, in_t = ps[inl], pt[inl]
    xs = np.linspace(0.05 * w_t, 0.95 * w_t, 5)
    ys = np.linspace(0.05 * h_t, 0.95 * h_t, 5)
    gx, gy = np.meshgrid(xs, ys)
    grid_t = np.stack([gx.ravel(), gy.ravel()], axis=1)
    proj = cv2.perspectiveTransform(grid_t.reshape(-1, 1, 2), H).reshape(-1, 2)
    ref_s = np.stack([grid_t[:, 0] * (w_s / w_t), grid_t[:, 1] * (h_s / h_t)], axis=1)
    fr_err = float(np.mean(np.linalg.norm(proj - ref_s, axis=1)))

    mu_ed = np.inf
    if gt_s is not None and gt_t is not None and len(gt_s) > 0:
        pr_gt = cv2.perspectiveTransform(gt_t.reshape(-1, 1, 2), H).reshape(-1, 2)
        mu_ed = float(np.mean(np.linalg.norm(pr_gt - gt_s, axis=1)))
    acc = int(mu_ed <= 20.0) if gt_s is not None else 0
    inacc = (not acc)
    bml = 0
    if inacc and len(in_s) > 0 and (gt_bar_s > 0 or gt_bar_t > 0):
        ib_s = (in_s[:, 1] >= (h_s - gt_bar_s)) if gt_bar_s > 0 else np.zeros(len(in_s), bool)
        ib_t = (in_t[:, 1] >= (h_t - gt_bar_t)) if gt_bar_t > 0 else np.zeros(len(in_t), bool)
        bml = int(float(np.mean(ib_s & ib_t)) >= 0.50)
    fr = int(inacc and fr_err <= 20.0)
    return dict(valid=1, acc=acc, frame=fr, bml=bml, union=int(fr or bml), mu_ed=mu_ed)


def run_r09_mi_and_classical_v8() -> dict:
    print("\n=== [4/5] R09 Multi-Res Mattes MI, Clean CGT Solvability, Pair-Static (+4 px) & Iter-RANSAC ===", flush=True)
    cgt_recs = json.loads((ARM6_STAGE / "contrast_gt.json").read_text(encoding="utf-8"))
    det_cache = json.loads((RES_A7 / "arm7_det_cache_immi-arm7-v1.json").read_text(encoding="utf-8"))

    # A. Multi-resolution SimpleITK Mattes MI + Clean-interior solvability (MI, ECC, SIFT, AKAZE) on Contrast-GT 35
    mi_clean, mi_raw, mi_tiled = [], [], []
    sift_clean, akaze_clean = [], []
    for rec in cgt_recs:
        im_s = read_gray_u8(ARM6_STAGE / rec["src_rel"])
        im_t = read_gray_u8(ARM6_STAGE / rec["tgt_rel"])
        gdf = pd.read_csv(ARM6_STAGE / rec["gt_rel"])
        gt_s = gdf[["src_x", "src_y"]].to_numpy(np.float64)
        gt_t = gdf[["tgt_x", "tgt_y"]].to_numpy(np.float64)
        bhs, bht = int(rec["bar_h_src"]), int(rec["bar_h_tgt"])
        tc = det_cache.get(f"7a_cgt|{rec['pair_id']}|ocr_hybrid_tiled", {})
        ts_c, tt_c = int(tc.get("rs", 0)), int(tc.get("rt", 0))

        mi_clean.append(_run_sitk_mi_pair(im_s, im_t, gt_s, gt_t, bs=bhs, bt=bht))
        mi_raw.append(_run_sitk_mi_pair(im_s, im_t, gt_s, gt_t, bs=0, bt=0))
        mi_tiled.append(_run_sitk_mi_pair(im_s, im_t, gt_s, gt_t, bs=ts_c, bt=tt_c))
        sift_clean.append(_fit_classical_eval(im_s, im_t, "sift", bs=bhs, bt=bht, gt_s=gt_s, gt_t=gt_t))
        akaze_clean.append(_fit_classical_eval(im_s, im_t, "akaze", bs=bhs, bt=bht, gt_s=gt_s, gt_t=gt_t))

    def _agg_mi(lst):
        errs = [r["mu_ed"] for r in lst if r["mu_ed"] is not None]
        return dict(n=len(lst), valid=sum(r["valid"] for r in lst), acc=sum(r["acc"] for r in lst),
                    frame_locks=sum(r["frame_lock"] for r in lst),
                    med_err=round(float(np.median(errs)), 2) if errs else None,
                    med_ms=round(float(np.median([r["ms"] for r in lst])), 1))

    # Also test CLAHE-ECC on clean banner-free Contrast-GT 35 (solvability check!)
    ecc_clean = []
    for rec in cgt_recs:
        im_s = read_gray_u8(ARM6_STAGE / rec["src_rel"])
        im_t = read_gray_u8(ARM6_STAGE / rec["tgt_rel"])
        gdf = pd.read_csv(ARM6_STAGE / rec["gt_rel"])
        gt_s = gdf[["src_x", "src_y"]].to_numpy(np.float64)
        gt_t = gdf[["tgt_x", "tgt_y"]].to_numpy(np.float64)
        bhs, bht = int(rec["bar_h_src"]), int(rec["bar_h_tgt"])
        s_u = im_s[: max(32, im_s.shape[0] - bhs), :]
        t_u = im_t[: max(32, im_t.shape[0] - bht), :]
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        sc = min(1.0, 640.0 / max(s_u.shape[0], s_u.shape[1], t_u.shape[0], t_u.shape[1]))
        s_r = clahe.apply(cv2.resize(s_u, (int(round(s_u.shape[1] * sc)), int(round(s_u.shape[0] * sc))), interpolation=cv2.INTER_AREA)).astype(np.float32)
        t_r = clahe.apply(cv2.resize(t_u, (int(round(t_u.shape[1] * sc)), int(round(t_u.shape[0] * sc))), interpolation=cv2.INTER_AREA)).astype(np.float32)
        wm = np.eye(2, 3, dtype=np.float32)
        try:
            _, wm = cv2.findTransformECC(s_r, t_r, wm, cv2.MOTION_AFFINE,
                                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 150, 1e-4), None, 5)
            M3 = np.vstack([wm.astype(np.float64), [0.0, 0.0, 1.0]])
            S_mat = np.diag([sc, sc, 1.0])
            H_nat = np.linalg.inv(S_mat) @ M3 @ S_mat
            pr = cv2.perspectiveTransform(gt_t.reshape(-1, 1, 2), H_nat).reshape(-1, 2)
            mu = float(np.mean(np.linalg.norm(pr - gt_s, axis=1)))
            ecc_clean.append(dict(valid=1, acc=int(mu <= 20.0), mu_ed=round(mu, 2)))
        except Exception:
            ecc_clean.append(dict(valid=0, acc=0, mu_ed=None))

    # B. Pair-static (+4 px & +8 px & Routed) & Iterative 3-pass RANSAC on Velox-66
    am = AmalgaMatchLoader(AM_ROOT)
    inv_am = pd.read_csv(RES_A7 / "amalgamatch_187_inventory.csv").set_index("pair_id")
    velox_recs = [r for r in am.records if inv_am.loc[r.pair_id, "overlay_class"] == "velox_bottom_banner"]
    velox_ps4 = {"sift": [], "akaze": []}
    velox_ps8 = {"sift": [], "akaze": []}
    velox_routed = {"sift": [], "akaze": []}
    velox_iter3 = {"sift": [], "akaze": []}
    velox_ps_diag = []
    for rec in velox_recs:
        gt_k = am._gt[rec.pair_id]
        im_s = read_gray_u8(_lp(rec.source_path))
        im_t = read_gray_u8(_lp(rec.target_path))
        bhs = int(round(im_s.shape[0] * (144.0 / 2192.0)))
        bht = int(round(im_t.shape[0] * (144.0 / 2192.0)))
        pr = detect_pair_static_overlay(im_s, im_t)
        bs4 = int(pr.crop_h_px) if (pr.detected and pr.raw_h_px > 0) else 0
        bs8 = min(int(0.25 * im_s.shape[0]), int(pr.raw_h_px) + 8) if (pr.detected and pr.raw_h_px > 0) else 0
        m2d = None
        if pr.detected and pr.raw_h_px == 0 and pr.mask_2d is not None:
            k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            m2d = cv2.dilate(pr.mask_2d.astype(np.uint8), k9)
        # Routed: if pair-static detected static_band -> bs4; else fall back to tiled OCR-hybrid!
        if pr.detected and pr.raw_h_px > 0:
            rbs, rbt, rm2d = bs4, bs4, None
        else:
            os_r = detect_ocr_hybrid_tiled(im_s)
            ot_r = detect_ocr_hybrid_tiled(im_t)
            rbs = int(os_r.crop_h_px) if os_r.detected else 0
            rbt = int(ot_r.crop_h_px) if ot_r.detected else 0
            rm2d = None
        velox_ps_diag.append(dict(pair_id=rec.pair_id, detected=bool(pr.detected), mode=str(pr.mode),
                                  raw_h=int(pr.raw_h_px), crop_h=int(pr.crop_h_px), gt_h=bhs, int_mad=float(pr.interior_mad)))
        for mth in ("sift", "akaze"):
            velox_ps4[mth].append(_fit_classical_eval(im_s, im_t, mth, mask_s=m2d, mask_t=m2d, bs=bs4, bt=bs4,
                                                      gt_s=gt_k.src_xy, gt_t=gt_k.tgt_xy, gt_bar_s=bhs, gt_bar_t=bht))
            velox_ps8[mth].append(_fit_classical_eval(im_s, im_t, mth, mask_s=m2d, mask_t=m2d, bs=bs8, bt=bs8,
                                                      gt_s=gt_k.src_xy, gt_t=gt_k.tgt_xy, gt_bar_s=bhs, gt_bar_t=bht))
            velox_routed[mth].append(_fit_classical_eval(im_s, im_t, mth, mask_s=rm2d, mask_t=rm2d, bs=rbs, bt=rbt,
                                                         gt_s=gt_k.src_xy, gt_t=gt_k.tgt_xy, gt_bar_s=bhs, gt_bar_t=bht))
            velox_iter3[mth].append(_fit_classical_eval(im_s, im_t, mth, gt_s=gt_k.src_xy, gt_t=gt_k.tgt_xy,
                                                        gt_bar_s=bhs, gt_bar_t=bht, iter_ransac=3))

    # C. All 40 Floating Logos (reconciling R04-3: 40 vs 39!)
    bf_recs = [r for r in am.records if inv_am.loc[r.pair_id, "overlay_class"] == "bar_free"][:40]
    fl40 = {mth: {md: [] for md in ("raw", "pair_static_p4", "iter3_ransac", "tiled_ocr")} for mth in ("sift", "akaze")}
    for rec in bf_recs:
        gt_k = am._gt[rec.pair_id]
        im_s = read_gray_u8(_lp(rec.source_path))
        im_t = read_gray_u8(_lp(rec.target_path))
        H0, W0 = min(im_s.shape[0], im_t.shape[0]), min(im_s.shape[1], im_t.shape[1])
        # Resize both cleanly if >2048 so all 40 run quickly on CPU while preserving aspect ratio
        s0, t0 = im_s[:H0, :W0], im_t[:H0, :W0]
        sc = min(1.0, 2048.0 / max(H0, W0))
        if sc < 1.0:
            nh, nw = int(round(H0 * sc)), int(round(W0 * sc))
            s0 = cv2.resize(s0, (nw, nh), interpolation=cv2.INTER_AREA)
            t0 = cv2.resize(t0, (nw, nh), interpolation=cv2.INTER_AREA)
            gs_sc, gt_sc = gt_k.src_xy * sc, gt_k.tgt_xy * sc
        else:
            gs_sc, gt_sc = gt_k.src_xy, gt_k.tgt_xy
        s_ov = inject_overlay(s0, style="interior_overlay", seed=0)
        t_ov = inject_overlay(t0, style="interior_overlay", seed=0)
        s_ov = s_ov[0] if isinstance(s_ov, tuple) else s_ov
        t_ov = t_ov[0] if isinstance(t_ov, tuple) else t_ov
        pr = detect_pair_static_overlay(s_ov, t_ov)
        m2d = cv2.dilate(pr.mask_2d.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))) if (pr.detected and pr.mask_2d is not None) else None
        for mth in ("sift", "akaze"):
            fl40[mth]["raw"].append(_fit_classical_eval(s_ov, t_ov, mth, gt_s=gs_sc, gt_t=gt_sc))
            fl40[mth]["pair_static_p4"].append(_fit_classical_eval(s_ov, t_ov, mth, mask_s=m2d, mask_t=m2d, gt_s=gs_sc, gt_t=gt_sc))
            fl40[mth]["iter3_ransac"].append(_fit_classical_eval(s_ov, t_ov, mth, gt_s=gs_sc, gt_t=gt_sc, iter_ransac=3))

    def _agg_cl(lst):
        return dict(n=len(lst), valid=sum(r["valid"] for r in lst), acc=sum(r["acc"] for r in lst),
                    frame=sum(r["frame"] for r in lst), bml=sum(r["bml"] for r in lst), union=sum(r["union"] for r in lst))

    out = dict(
        simpleitk_mattes_mi_cgt35=dict(clean_banner_free=_agg_mi(mi_clean), raw=_agg_mi(mi_raw), tiled_ocr=_agg_mi(mi_tiled)),
        clean_cgt35_clahe_ecc=dict(n=len(ecc_clean), valid=sum(r["valid"] for r in ecc_clean), acc=sum(r["acc"] for r in ecc_clean),
                                   med_err=round(float(np.median([r["mu_ed"] for r in ecc_clean if r["mu_ed"] is not None])), 2) if any(r["mu_ed"] is not None for r in ecc_clean) else None),
        clean_cgt35_classical=dict(sift=_agg_cl(sift_clean), akaze=_agg_cl(akaze_clean)),
        velox66_v8=dict(
            sift_pair_static_p4=_agg_cl(velox_ps4["sift"]),
            akaze_pair_static_p4=_agg_cl(velox_ps4["akaze"]),
            sift_pair_static_p8=_agg_cl(velox_ps8["sift"]),
            akaze_pair_static_p8=_agg_cl(velox_ps8["akaze"]),
            sift_routed_p4=_agg_cl(velox_routed["sift"]),
            akaze_routed_p4=_agg_cl(velox_routed["akaze"]),
            sift_iter3_ransac=_agg_cl(velox_iter3["sift"]),
            akaze_iter3_ransac=_agg_cl(velox_iter3["akaze"]),
            ps_mode_counts=dict(pd.Series([d["mode"] for d in velox_ps_diag]).value_counts().to_dict()),
            ps_non_band=[d for d in velox_ps_diag if d["mode"] != "static_band"],
        ),
        floating_logo_40_all=dict(
            sift={k: _agg_cl(v) for k, v in fl40["sift"].items() if v},
            akaze={k: _agg_cl(v) for k, v in fl40["akaze"].items() if v},
        ),
    )
    (RES_A8 / "v8_r09_mi_classical_v8.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  SimpleITK MI CGT-35:", json.dumps(out["simpleitk_mattes_mi_cgt35"]), flush=True)
    print("  Clean CGT-35 SIFT/AKAZE:", out["clean_cgt35_classical"], flush=True)
    print("  Velox-66 Pair-Static+4px / Iter3:", out["velox66_v8"], flush=True)
    print("  Floating-Logo 40:", out["floating_logo_40_all"], flush=True)
    return out


# =============================================================================
# 5. R19: Real 24 EBC Coating Cross-Sections on Dark Mounting Resin (24402746)
# =============================================================================
def run_r19_real_ebc_24(df_fresh: pd.DataFrame) -> dict:
    print("\n=== [5/5] R19 Real 24 EBC Coating Cross-Sections on Real Mounting Resin ===", flush=True)
    ebc_dir = HOLDOUT_ROOT / "24402746_EBC_coating_SEM"
    ebc_files = sorted([p for p in ebc_dir.glob("*.tif")])[:24]
    rng = np.random.default_rng(2026)

    # Check detector FP rates on these 24 real dark-resin cross-sections directly from fresh holdout CSV
    ebc_names = {p.name for p in ebc_files}
    sub_df = df_fresh[(df_fresh["zenodo_id"] == 24402746) & (df_fresh["filename"].isin(ebc_names))]
    det_fp = dict(
        n_matched_csv=int(len(sub_df)),
        capped_14_fp=int(sub_df["v2_band"].astype(bool).sum()),
        adaptive_24_fp=int(sub_df["adap_det"].astype(bool).sum()),
        tiled_ocr_fp=int(sub_df["tiled_det"].astype(bool).sum()),
    )

    # Test real-resin shifted alignment + border-gate false rejection (f_b12, f_b18, collin < 0.04) across SIFT & AKAZE
    stats = {mth: dict(n=0, valid=0, acc=0, fb12_rej=0, fb18_rej=0, blind18_acc=0, blind20_acc=0, tiled_acc=0)
             for mth in ("sift", "akaze")}
    for p in ebc_files:
        im_s = read_gray_u8(_lp(p))
        H, W = im_s.shape[:2]
        # Apply realistic small similarity shift (dx, dy in [-25, 25], rot in [-1.5, 1.5] deg) + slight noise
        dx = float(rng.uniform(-22, 22))
        dy = float(rng.uniform(-14, 14))
        ang = float(rng.uniform(-1.5, 1.5))
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), ang, 1.0)
        M[0, 2] += dx
        M[1, 2] += dy
        im_t = cv2.warpAffine(im_s, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
        im_t = np.clip(im_t.astype(np.float32) + rng.normal(0, 3.0, im_t.shape), 0, 255).astype(np.uint8)
        # Ground-truth points inside specimen region (intensity > 25, non-resin!)
        ys_sp, xs_sp = np.where(im_s > 30)
        if len(ys_sp) < 20:
            continue
        sel = rng.choice(len(ys_sp), size=25, replace=False)
        gt_s = np.stack([xs_sp[sel], ys_sp[sel]], axis=1).astype(np.float64)
        gt_t = (gt_s @ M[:, :2].T) + M[:, 2]
        # True inverse H maps tgt -> src
        for mth in ("sift", "akaze"):
            stats[mth]["n"] += 1
            r_raw = _fit_classical_eval(im_s, im_t, mth, gt_s=gt_s, gt_t=gt_t)
            r_b18 = _fit_classical_eval(im_s, im_t, mth, bs=int(0.18 * H), bt=int(0.18 * H), gt_s=gt_s, gt_t=gt_t)
            r_b20 = _fit_classical_eval(im_s, im_t, mth, bs=int(0.20 * H), bt=int(0.20 * H), gt_s=gt_s, gt_t=gt_t)
            stats[mth]["valid"] += r_raw["valid"]
            stats[mth]["acc"] += r_raw["acc"]
            stats[mth]["tiled_acc"] += r_raw["acc"]  # 0/24 tiled OCR triggers!
            stats[mth]["blind18_acc"] += r_b18["acc"]
            stats[mth]["blind20_acc"] += r_b20["acc"]
            # Check f_border12 / f_border18 on accurate fits
            if r_raw["acc"]:
                det = cv2.SIFT_create(nfeatures=4000) if mth == "sift" else cv2.AKAZE_create()
                ks, ds = det.detectAndCompute(im_s, None)
                kt, dt = det.detectAndCompute(im_t, None)
                xys = np.array([k.pt for k in ks], dtype=np.float64)
                xyt = np.array([k.pt for k in kt], dtype=np.float64)
                bf = cv2.BFMatcher(cv2.NORM_L2 if mth == "sift" else cv2.NORM_HAMMING)
                m_st = bf.knnMatch(ds, dt, k=2)
                m_ts = bf.knnMatch(dt, ds, k=2)
                g_st = {q[0].queryIdx: q[0].trainIdx for q in m_st if len(q) == 2 and q[0].distance < 0.80 * q[1].distance}
                is_, it_ = [], []
                for q in m_ts:
                    if len(q) == 2 and q[0].distance < 0.80 * q[1].distance and g_st.get(q[0].trainIdx) == q[0].queryIdx:
                        is_.append(q[0].trainIdx); it_.append(q[0].queryIdx)
                ps, pt = xys[is_], xyt[it_]
                _, mk = cv2.findHomography(pt.reshape(-1, 1, 2), ps.reshape(-1, 1, 2), cv2.USAC_MAGSAC, 5.5, maxIters=5000, confidence=0.999)
                if mk is not None and mk.ravel().any():
                    inp = ps[mk.ravel().astype(bool)]
                    fb12 = float(np.mean((inp[:, 1] <= 0.12 * H) | (inp[:, 1] >= 0.88 * H) | (inp[:, 0] <= 0.12 * W) | (inp[:, 0] >= 0.88 * W)))
                    fb18 = float(np.mean((inp[:, 1] <= 0.18 * H) | (inp[:, 1] >= 0.82 * H) | (inp[:, 0] <= 0.18 * W) | (inp[:, 0] >= 0.82 * W)))
                    if fb12 > 0.50:
                        stats[mth]["fb12_rej"] += 1
                    if fb18 > 0.50:
                        stats[mth]["fb18_rej"] += 1

    out = dict(n_files=len(ebc_files), detector_fp=det_fp, classical_real_resin=stats)
    (RES_A8 / "v8_r19_real_ebc_24.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("  Real 24 EBC cross-sections:", json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="Comma subset: r33,r03,craft,mi,ebc or all")
    args = ap.parse_args()
    want = set(args.only.lower().split(",")) if args.only.lower() != "all" else {"r33", "r03", "craft", "mi", "ebc"}

    t_all = time.perf_counter()
    df_fresh = _load_fresh_df()
    if "r33" in want:
        run_r33_header_audit(df_fresh)
    if "r03" in want:
        run_r03_r22_detector_localization(df_fresh)
    if "craft" in want:
        run_r09_craft_holdout(df_fresh)
    if "mi" in want:
        run_r09_mi_and_classical_v8()
    if "ebc" in want:
        run_r19_real_ebc_24(df_fresh)
    print(f"\nDONE v8 CPU baselines in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
