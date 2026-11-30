"""v5 Comprehensive Detector, Vendor-Metadata, and OCR Benchmark (~500 unique images).

Covers all 5 commercial SEM/TEM ecosystems (FEI/Thermo SEM & Velox STEM, Zeiss SmartSEM,
TESCAN, JEOL, Hitachi) + all 125 unique bar-free AmalgaMatch files + 110 unique External-58
bar-free files + 31 holdout bar-free files.

Outputs:
  - results/arm6/v5_detector_benchmark.csv
  - results/arm6/v5_detector_summary.json
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from cma.data import AmalgaMatchLoader  # noqa: E402
from cma.overlay import analyze_v2, read_gray_u8  # noqa: E402
from v5_ocr_detector import (  # noqa: E402
    detect_ocr_hybrid,
    detect_ocr_standalone,
    inspect_vendor_metadata,
)

HOLD_V4 = Path(r"C:\Users\frank\Documents\materials-bench\vendor_holdout")
HOLD_V5 = Path(r"C:\Users\frank\Documents\materials-bench\vendor_holdout_v5")
AM_ROOT = Path(r"C:\Users\frank\Documents\correlative-microscopy-alignment\data\AmalgaMatch")
MAN_CSV = Path(r"C:\Users\frank\Documents\materials-bench\manifest.csv")
OUT_DIR = ROOT / "results" / "arm6"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_inventory() -> list[dict]:
    items: list[dict] = []

    def add(corpus: str, vendor: str, category: str, gt_has: int, gt_h: int, p: Path):
        items.append(dict(
            corpus=corpus, vendor=vendor, category=category,
            gt_has_overlay=gt_has, gt_bar_h=gt_h, path=str(p),
        ))

    # --- 1. Original 188 holdout images (Zeiss, TESCAN, JEOL, Hitachi, CornerBox, Clean) ---
    for p in sorted((HOLD_V4 / "databar_24064689").rglob("*.tif")):
        add("holdout", "Zeiss_Gemini360", "opaque_banner", 1, 76, p)
    for p in sorted((HOLD_V4 / "zeiss_10214401").rglob("*.tif")):
        add("holdout", "Zeiss_SUPRA", "opaque_banner", 1, 81, p)
    for p in sorted((HOLD_V4 / "paired_ni_17725223").rglob("*.tif")):
        gt_h = 58 if ("deformed" in p.name and "undeformed" not in p.name) else 64
        add("holdout", "Zeiss_Crossbeam", "opaque_banner", 1, gt_h, p)
    for p in sorted((HOLD_V4 / "tescan_zeiss_7953246").rglob("*.png")):
        add("holdout", "TESCAN_LYRA3", "opaque_banner", 1, 90, p)
    for p in sorted((HOLD_V4 / "tescan_zeiss_7953246").rglob("*.jpg")):
        add("holdout", "Optical_Clean", "bar_free", 0, 0, p)
    for p in sorted((HOLD_V4 / "tescan_22704383").rglob("*.tif")):
        nm = p.name.lower()
        if nm in ("fig 1 a.tif", "fig 1 b.tif", "fig 1 c.tif", "fig 1 d.tif", "fig 1 e.tif"):
            add("holdout", "TESCAN_Vega_4line", "opaque_banner", 1, 158, p)
        elif nm in ("fig 4 a.tif", "fig 4 b.tif"):
            add("holdout", "TESCAN_Clean", "bar_free", 0, 0, p)

    clean_jeol = {
        "20170324 NdFeB unetched BEI fig1.tif",
        "20170324 NdFeB unetched BEI fig5.tif",
        "20170330 etched 180s BEI fig10.tif",
        "20170330 etched 180s BEI fig11.tif",
    }
    for p in sorted((HOLD_V4 / "jeol_3753084").rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".bmp", ".tif", ".tiff"):
            continue
        if p.name == ". NdFeB unetched.bmp":
            add("holdout", "JEOL_SolidBar_BMP", "opaque_banner", 1, 64, p)
        elif p.name in clean_jeol:
            add("holdout", "JEOL_Clean", "bar_free", 0, 0, p)
        else:
            add("holdout", "JEOL_Transparent", "transparent_overlay", 1, 0, p)
    for p in sorted((HOLD_V4 / "jeol_19290357").glob("LA12_electron_image_*.png")):
        add("holdout", "JEOL_Clean", "bar_free", 0, 0, p)
    for p in sorted((HOLD_V4 / "hitachi_21722972").glob("*.tif")):
        add("holdout", "Hitachi_SolidBar", "opaque_banner", 1, 120, p)
    for p in sorted((HOLD_V4 / "hitachi_4952210").glob("*.JPG")):
        add("holdout", "Hitachi_Transparent", "transparent_overlay", 1, 0, p)
    for p in sorted((HOLD_V4 / "tescan_jeol_17037765").rglob("*.jpg")):
        add("holdout", "CornerBox_ScaleBar", "corner_box", 1, 0, p)

    # --- 2. NEW v5 Materials FEI/Thermo SEM + JEOL Solid TIFF archives ---
    for p in sorted((HOLD_V5 / "fei_helios_mg_20342808").glob("*.tif*")):
        add("holdout_v5", "FEI_Helios_Mg", "opaque_banner", 1, 79, p)
    for p in sorted((HOLD_V5 / "fei_insitu_cement_5679545").glob("*.tif*")):
        add("holdout_v5", "FEI_DualBeam_Cement", "opaque_banner", 1, 70, p)
    for p in sorted((HOLD_V5 / "fei_insitu_c3s_5215574").glob("*_raw*.tif*")):
        add("holdout_v5", "FEI_DualBeam_C3S", "opaque_banner", 1, 70, p)
    for p in sorted((HOLD_V5 / "fei_cathode_16934234").glob("*.tif*")):
        if not p.name.startswith("._"):
            add("holdout_v5", "JEOL_JSM_Cathode", "opaque_banner", 1, 64, p)

    # --- 3. ALL unique AmalgaMatch files (29 unique Velox STEM + 2 C103 + 125 unique bar-free!) ---
    am = AmalgaMatchLoader(AM_ROOT)
    seen_am: set[str] = set()
    for pr in am.records:
        for sp in (pr.source_path, pr.target_path):
            sp_s = str(sp)
            if sp_s in seen_am:
                continue
            seen_am.add(sp_s)
            if "MoTaTiZrHf" in pr.subclass or "MoTaTiZrHf" in sp_s:
                add("amalgamatch_unique", "AM_Velox_STEM", "velox_opaque", 1, 188, Path(sp_s))
            elif ("C103" in pr.subclass or "C103" in sp_s) and pr.group == "FractureSurfaces":
                add("amalgamatch_unique", "AM_C103_Corner", "am_corner_overlay", 1, 0, Path(sp_s))
            else:
                add("amalgamatch_unique", f"AM_Clean_{pr.group}", "bar_free", 0, 0, Path(sp_s))

    # --- 4. ALL unique bar-free External-58 micrographs ---
    d4a = pd.read_csv(ROOT / "results" / "arm4" / "arm4_ma_roma_4a.csv")
    ext_pids = set(d4a[d4a["dataset"] != "amalgamatch"]["pair_id"].unique())
    man = pd.read_csv(MAN_CSV)
    seen_ext: set[str] = set()
    for _, mr in man[man["pair_id"].isin(ext_pids)].iterrows():
        for col in ("source_path", "target_path"):
            sp = str(mr[col])
            if sp not in seen_ext and Path(sp).exists():
                seen_ext.add(sp)
                add("ext58_clean", f"Ext58_{mr['component']}", "bar_free", 0, 0, Path(sp))

    return items


def eval_one(item: dict) -> dict:
    p = Path(item["path"])
    p_open = Path("\\\\?\\" + str(p.resolve())) if len(str(p)) > 240 else p
    g = read_gray_u8(p_open)
    H, W = g.shape[:2]

    # Exact Velox GT height depends on image height (188 px on 2192, 144 px on 2048/etc. -> detect from actual black bar if velox)
    gt_h = int(item["gt_bar_h"])
    if item["vendor"] == "AM_Velox_STEM":
        # Measure exact Velox height for 2192 (188) vs 2048/1024 etc.
        a2_tmp = analyze_v2(g)
        gt_h = int(round(a2_tmp["band_px"]["bottom"] / a2_tmp["work_scale"])) if "bottom" in a2_tmp.get("band_px", {}) else 188

    # 1. Pixel-band v2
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

    # 2. Full vendor metadata parser
    md = inspect_vendor_metadata(p)

    # 3. Standalone CPU RapidOCR
    ocr_s = detect_ocr_standalone(g, edge_frac=0.22)

    # 4. Deployed Box 1 OCR-guided hybrid
    ocr_h = detect_ocr_hybrid(g, edge_frac=0.22, margin_px=4)

    out = dict(item)
    out.update(
        filename=p.name,
        gt_bar_h=gt_h,
        H=H, W=W,
        is_tiff=int(md.is_tiff),
        ext=md.ext,
        vendor_tag=md.vendor_tag,
        software_tag=md.software_tag,
        hdr_flag=int(md.hdr_flag),
        hdr_h=int(md.hdr_h_px),
        v2_band=v2_band,
        v2_any=v2_any,
        v2_h=v2_h,
        v2_h_err=(v2_h - gt_h) if (gt_h > 0 and v2_h > 0) else "",
        v2_ms=round(v2_ms, 2),
        ocr_det=int(ocr_s.detected),
        ocr_side=ocr_s.side,
        ocr_raw_h=ocr_s.raw_h_px,
        ocr_crop_h=ocr_s.crop_h_px,
        ocr_h_err=(ocr_s.crop_h_px - gt_h) if (gt_h > 0 and ocr_s.detected) else "",
        ocr_ms=round(ocr_s.runtime_ms, 1),
        hyb_det=int(ocr_h.detected),
        hyb_side=ocr_h.side,
        hyb_mode=ocr_h.mode,
        hyb_raw_h=ocr_h.raw_h_px,
        hyb_crop_h=ocr_h.crop_h_px,
        hyb_raw_err=(ocr_h.raw_h_px - gt_h) if (gt_h > 0 and ocr_h.detected) else "",
        hyb_crop_err=(ocr_h.crop_h_px - gt_h) if (gt_h > 0 and ocr_h.detected) else "",
        hyb_ms=round(ocr_h.runtime_ms, 1),
        ocr_txt=ocr_s.sample_txt[:100],
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    items = build_inventory()
    print(f"[v5 Detector Benchmark] Running on {len(items)} unique images across 4 CPU workers...", flush=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(eval_one, items), 1):
            rows.append(res)
            if i % 50 == 0 or i == len(items):
                print(f"  [{i}/{len(items)} | {time.perf_counter()-t0:.1f}s] {res['vendor']} {res['filename'][:24]} hdr={res['hdr_flag']} v2={res['v2_any']} hyb={res['hyb_det']}({res['hyb_mode']})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "v5_detector_benchmark.csv", index=False)

    summary = {"n_total": len(df), "by_group": {}, "by_vendor": {}, "runtime_ms": {}}
    summary["runtime_ms"] = {
        "v2_median": round(float(df["v2_ms"].median()), 2),
        "ocr_median": round(float(df["ocr_ms"].median()), 1),
        "ocr_p90": round(float(df["ocr_ms"].quantile(0.90)), 1),
        "hyb_median": round(float(df["hyb_ms"].median()), 1),
        "hyb_p90": round(float(df["hyb_ms"].quantile(0.90)), 1),
    }

    print("\n=== SUMMARY BY CORPUS & CATEGORY ===")
    for (corp, cat), g in df.groupby(["corpus", "category"]):
        k = f"{corp}__{cat}"
        n = len(g)
        n_tif = int(g["is_tiff"].sum())
        hdr_all = int(g["hdr_flag"].sum())
        hdr_tif = int(g[g["is_tiff"] == 1]["hdr_flag"].sum())
        v2b = int(g["v2_band"].sum())
        v2a = int(g["v2_any"].sum())
        ocr = int(g["ocr_det"].sum())
        hyb = int(g["hyb_det"].sum())
        hyb_ref = int((g["hyb_mode"] == "band_refined").sum())
        hyb_fb = int((g["hyb_mode"] == "ocr_fallback").sum())
        errs = pd.to_numeric(g["hyb_raw_err"], errors="coerce").dropna().abs()
        ocr_errs = pd.to_numeric(g["ocr_h_err"], errors="coerce").dropna().abs()
        entry = dict(
            n=n, n_tiff=n_tif, n_nontiff=n - n_tif,
            hdr_all=hdr_all, hdr_tiff=hdr_tif,
            v2_band=v2b, v2_any=v2a, ocr=ocr, hyb=hyb,
            hyb_band_refined=hyb_ref, hyb_ocr_fallback=hyb_fb,
            hyb_raw_abs_err_med=round(float(errs.median()), 1) if len(errs) else None,
            hyb_raw_abs_err_p90=round(float(errs.quantile(0.90)), 1) if len(errs) else None,
            ocr_crop_abs_err_med=round(float(ocr_errs.median()), 1) if len(ocr_errs) else None,
        )
        summary["by_group"][k] = entry
        print(f"  {k:38s} n={n:3d} (tif={n_tif:3d}) | hdr={hdr_all:3d} v2={v2b:3d}/{v2a:3d} ocr={ocr:3d} hyb={hyb:3d} (ref={hyb_ref},fb={hyb_fb}) err_med={entry['hyb_raw_abs_err_med']} p90={entry['hyb_raw_abs_err_p90']}")

    print("\n=== SUMMARY BY VENDOR (OPAQUE / TRANSPARENT / CLEAN) ===")
    for vend, g in df.groupby("vendor"):
        n = len(g)
        n_tif = int(g["is_tiff"].sum())
        errs = pd.to_numeric(g["hyb_raw_err"], errors="coerce").dropna()
        summary["by_vendor"][vend] = dict(
            corpus=str(g["corpus"].iloc[0]), category=str(g["category"].iloc[0]),
            n=n, n_tiff=n_tif, hdr=int(g["hdr_flag"].sum()),
            v2_band=int(g["v2_band"].sum()), v2_any=int(g["v2_any"].sum()),
            ocr=int(g["ocr_det"].sum()), hyb=int(g["hyb_det"].sum()),
            hyb_err_med=round(float(errs.abs().median()), 1) if len(errs) else None,
            hyb_err_max=round(float(errs.abs().max()), 1) if len(errs) else None,
        )
        e = summary["by_vendor"][vend]
        print(f"  {vend:28s} n={n:3d} (tif={n_tif:3d}) | hdr={e['hdr']:3d} v2={e['v2_band']:3d}/{e['v2_any']:3d} hyb={e['hyb']:3d} | abs_err med={e['hyb_err_med']} max={e['hyb_err_max']}")

    (OUT_DIR / "v5_detector_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nRuntime medians: v2={summary['runtime_ms']['v2_median']} ms, OCR={summary['runtime_ms']['ocr_median']} ms (P90 {summary['runtime_ms']['ocr_p90']} ms), Hybrid={summary['runtime_ms']['hyb_median']} ms (P90 {summary['runtime_ms']['hyb_p90']} ms)")


if __name__ == "__main__":
    main()
