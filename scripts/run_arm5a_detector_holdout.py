"""Arm 5A: Out-of-sample multi-vendor detector benchmark (CPU).

Evaluates frozen detector v2 (commit ef69de6, zero edits), v1, vendor TIFF metadata
header parsing (H_tiff > H_header), and off-the-shelf RapidOCR (full text detection +
recognition on outer 18% top/bottom strips) across:
  1. 188 untouched real open-access micrographs from 8 Zenodo deposits spanning 4
     non-Velox commercial vendors (Zeiss, TESCAN, JEOL, Hitachi) + bar-free real controls.
  2. All 116 bar-free single images from the 58-pair external validation pool (Ext-58).
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cma.overlay import analyze, analyze_v2, read_gray_u8  # noqa: E402

HOLD = Path(r"C:\Users\frank\Documents\materials-bench\vendor_holdout")
MAN_CSV = Path(r"C:\Users\frank\Documents\materials-bench\manifest.csv")
OUT_DIR = ROOT / "results" / "arm5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

_OCR = None


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, use_cls=False)
    return _OCR


def inspect_tiff_header(path: Path) -> tuple[str, bool, int | None]:
    """Return (vendor_tag, header_flags_bar, header_bar_h_px) using native vendor tags."""
    ext = path.suffix.lower()
    vendor_tag = "none"
    for sc_ext in (".txt", ".hdr"):
        sc = path.with_suffix(sc_ext)
        if sc.exists():
            txt = sc.read_text(encoding="latin-1", errors="ignore")[:4000].lower()
            if "hitachi" in txt or "datasize=" in txt:
                vendor_tag = "Hitachi_txt"
            elif "tescan" in txt:
                vendor_tag = "TESCAN_hdr"
            elif "jeol" in txt:
                vendor_tag = "JEOL_txt"
    if ext not in (".tif", ".tiff"):
        return vendor_tag, False, None
    try:
        with tifffile.TiffFile(path) as tf:
            p0 = tf.pages[0]
            tif_h = int(p0.shape[0])
            tags = {t.code: t for t in p0.tags.values()}
            if 34118 in tags:
                vendor_tag = "Zeiss_34118"
                cz = getattr(tf, "sem_metadata", None) or {}
                sr = cz.get("dp_image_store")
                if sr and isinstance(sr, tuple) and len(sr) >= 2:
                    m = re.search(r"(\d+)\s*\*\s*(\d+)", str(sr[1]))
                    if m:
                        zh = int(m.group(2))
                        if tif_h > zh:
                            return vendor_tag, True, tif_h - zh
                return vendor_tag, False, None
            if 34683 in tags or 34682 in tags:
                vendor_tag = "FEI_34682_34683"
                s = str((tags.get(34683) or tags.get(34682)).value)
                m = re.search(r"<Height>(\d+)</Height>", s) or re.search(r"ResolutionY\s*=\s*(\d+)", s)
                if m:
                    fh = int(m.group(1))
                    if tif_h > fh:
                        return vendor_tag, True, tif_h - fh
                return vendor_tag, False, None
            if 50431 in tags:
                vendor_tag = "TESCAN_50431"
                s = str(tags[50431].value)
                m = re.search(r"ImageHeight\s*=\s*(\d+)", s)
                if m:
                    th = int(m.group(1))
                    if tif_h > th:
                        return vendor_tag, True, tif_h - th
                return vendor_tag, False, None
    except Exception:
        pass
    return vendor_tag, False, None


def run_ocr_edge(gray: np.ndarray, edge_frac: float = 0.18) -> tuple[bool, str, int, int, str]:
    """Run RapidOCR on outer top/bottom strips (width <= 800 px).

    Detects an overlay when >= 2 recognized text boxes (conf >= 0.60, >= 2 alnum chars)
    OR >= 1 microscopy-unit box (kV, um, nm, mm, kx, WD, SE, BSE, Mag) appear in the edge strip.
    """
    ocr = _get_ocr()
    H, W = gray.shape[:2]
    sc = min(1.0, 640.0 / max(H, W))
    g = cv2.resize(gray, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else gray
    gh, gw = g.shape[:2]
    sh = max(32, int(round(edge_frac * gh)))
    unit_re = re.compile(r"(\d\s*(k[vV]|u?µ?m|nm|mm|k[xX]|X\b)|EHT|WD|SEM|ZEISS|TESCAN|JEOL|HV\s*:|MAG)", re.I)

    best = (False, "", 0, 0, "")
    for side, strip in (("bottom", g[gh - sh :, :]), ("top", g[:sh, :])):
        res, _ = ocr(cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB))
        if not res:
            continue
        valid = []
        for box, txt, conf in res:
            t_clean = str(txt).strip()
            alnum = sum(c.isalnum() for c in t_clean)
            if float(conf) >= 0.60 and alnum >= 2:
                valid.append((box, t_clean, float(conf)))
        has_unit = any(unit_re.search(t) for _, t, _ in valid)
        det = (len(valid) >= 2) or (len(valid) >= 1 and has_unit)
        if det:
            if side == "bottom":
                min_y = min(min(pt[1] for pt in b) for b, _, _ in valid)
                est_h = int(round((sh - min_y) / sc))
            else:
                max_y = max(max(pt[1] for pt in b) for b, _, _ in valid)
                est_h = int(round(max_y / sc))
            sample_txt = " | ".join(t for _, t, _ in valid[:4])
            if (not best[0]) or len(valid) > best[2]:
                best = (True, side, len(valid), est_h, sample_txt)
    return best


def build_inventory() -> list[dict]:
    items = []
    # 1. Zeiss GeminiSEM 360 (44 opaque white 2-line, 76 px)
    for p in sorted((HOLD / "databar_24064689").rglob("*.tif")):
        items.append(dict(corpus="holdout", vendor="Zeiss_Gemini360", category="opaque_banner", gt_has_overlay=1, gt_bar_h=76, path=str(p)))
    # 2. Zeiss SUPRA (32 opaque white 2-line, 81 px)
    for p in sorted((HOLD / "zeiss_10214401").rglob("*.tif")):
        items.append(dict(corpus="holdout", vendor="Zeiss_SUPRA", category="opaque_banner", gt_has_overlay=1, gt_bar_h=81, path=str(p)))
    # 3. Zeiss paired Ni micropillars (16 opaque white 2-line + KIT logo, 58 or 64 px)
    for p in sorted((HOLD / "paired_ni_17725223").rglob("*.tif")):
        gt_h = 58 if "deformed" in p.name and "undeformed" not in p.name else 64
        items.append(dict(corpus="holdout", vendor="Zeiss_Crossbeam", category="opaque_banner", gt_has_overlay=1, gt_bar_h=gt_h, path=str(p)))
    # 4. TESCAN LYRA3 (14 opaque gray 3-line, 90 px) + 20 clean optical JPGs from same archive
    for p in sorted((HOLD / "tescan_zeiss_7953246").rglob("*.png")):
        items.append(dict(corpus="holdout", vendor="TESCAN_LYRA3", category="opaque_banner", gt_has_overlay=1, gt_bar_h=90, path=str(p)))
    for p in sorted((HOLD / "tescan_zeiss_7953246").rglob("*.jpg")):
        items.append(dict(corpus="holdout", vendor="Optical_Clean", category="bar_free", gt_has_overlay=0, gt_bar_h=0, path=str(p)))
    # 5. TESCAN Vega (5 unmodified tall 4-line white bars ~158 px + 2 clean cropped SEM)
    for p in sorted((HOLD / "tescan_22704383").rglob("*.tif")):
        nm = p.name.lower()
        if nm in ("fig 1 a.tif", "fig 1 b.tif", "fig 1 c.tif", "fig 1 d.tif", "fig 1 e.tif"):
            items.append(dict(corpus="holdout", vendor="TESCAN_Vega_4line", category="opaque_banner", gt_has_overlay=1, gt_bar_h=158, path=str(p)))
        elif nm in ("fig 4 a.tif", "fig 4 b.tif"):
            items.append(dict(corpus="holdout", vendor="TESCAN_Clean", category="bar_free", gt_has_overlay=0, gt_bar_h=0, path=str(p)))
    # 6. JEOL Nd-Fe-B (1 solid black 64 px bar + 35 transparent white text overlays + 4 clean cropped BSE)
    clean_jeol_names = {
        "20170324 NdFeB unetched BEI fig1.tif",
        "20170324 NdFeB unetched BEI fig5.tif",
        "20170330 etched 180s BEI fig10.tif",
        "20170330 etched 180s BEI fig11.tif",
    }
    for p in sorted((HOLD / "jeol_3753084").rglob("*")):
        if not p.is_file() or p.suffix.lower() not in (".bmp", ".tif", ".tiff"):
            continue
        if p.name == ". NdFeB unetched.bmp":
            items.append(dict(corpus="holdout", vendor="JEOL_SolidBar", category="opaque_banner", gt_has_overlay=1, gt_bar_h=64, path=str(p)))
        elif p.name in clean_jeol_names:
            items.append(dict(corpus="holdout", vendor="JEOL_Clean", category="bar_free", gt_has_overlay=0, gt_bar_h=0, path=str(p)))
        else:
            items.append(dict(corpus="holdout", vendor="JEOL_Transparent", category="transparent_overlay", gt_has_overlay=1, gt_bar_h=0, path=str(p)))
    # 7. JEOL clean PNGs (19290357)
    for p in sorted((HOLD / "jeol_19290357").glob("LA12_electron_image_*.png")):
        items.append(dict(corpus="holdout", vendor="JEOL_Clean", category="bar_free", gt_has_overlay=0, gt_bar_h=0, path=str(p)))
    # 8. Hitachi S4800 (1 solid black bar + 3 transparent multi-kV)
    for p in sorted((HOLD / "hitachi_21722972").glob("*.tif")):
        items.append(dict(corpus="holdout", vendor="Hitachi_SolidBar", category="opaque_banner", gt_has_overlay=1, gt_bar_h=120, path=str(p)))
    for p in sorted((HOLD / "hitachi_4952210").glob("*.JPG")):
        items.append(dict(corpus="holdout", vendor="Hitachi_Transparent", category="transparent_overlay", gt_has_overlay=1, gt_bar_h=0, path=str(p)))
    # 9. Corner-boxed scale bars (17037765)
    for p in sorted((HOLD / "tescan_jeol_17037765").rglob("*.jpg")):
        items.append(dict(corpus="holdout", vendor="CornerBox_ScaleBar", category="corner_box", gt_has_overlay=1, gt_bar_h=0, path=str(p)))

    # 10. Bar-free External-58 images (116 single images — read from Arm 4a ext pair_ids!)
    d4a = pd.read_csv(ROOT / "results" / "arm4" / "arm4_ma_roma_4a.csv")
    ext_pids = set(d4a[d4a["dataset"] != "amalgamatch"]["pair_id"].unique())
    man = pd.read_csv(MAN_CSV)
    seen_ext = set()
    for _, mr in man[man["pair_id"].isin(ext_pids)].iterrows():
        for side_col in ("source_path", "target_path"):
            sp = str(mr[side_col])
            if sp not in seen_ext and Path(sp).exists():
                seen_ext.add(sp)
                items.append(dict(corpus="ext58_clean", vendor=f"Ext58_{mr['component']}", category="bar_free", gt_has_overlay=0, gt_bar_h=0, path=sp))
    return items


def eval_one(item: dict) -> dict:
    p = Path(item["path"])
    g = read_gray_u8(p)
    H, W = g.shape[:2]
    a1 = analyze(g)
    a2 = analyze_v2(g)
    v1_any = int(bool(a1.get("overlay") or a1.get("labels")))
    v2_band = int(bool(a2.get("band_px")))
    v2_any = int(bool(a2.get("any_overlay")))
    v2_h = int(round(a2["band_px"]["bottom"] / a2["work_scale"])) if "bottom" in a2.get("band_px", {}) else (
        int(round(a2["band_px"]["top"] / a2["work_scale"])) if "top" in a2.get("band_px", {}) else 0
    )
    hdr_tag, hdr_flag, hdr_h = inspect_tiff_header(p)
    ocr_det, ocr_side, ocr_n, ocr_h, ocr_txt = run_ocr_edge(g)
    out = dict(item)
    out.update(
        filename=p.name,
        H=H, W=W,
        v1_any=v1_any,
        v2_band=v2_band,
        v2_any=v2_any,
        v2_h=v2_h,
        v2_h_err=(v2_h - item["gt_bar_h"]) if (item["gt_bar_h"] > 0 and v2_h > 0) else "",
        hdr_tag=hdr_tag,
        hdr_flag=int(hdr_flag),
        hdr_h=hdr_h or 0,
        ocr_det=int(ocr_det),
        ocr_side=ocr_side,
        ocr_n=ocr_n,
        ocr_h=ocr_h,
        ocr_txt=ocr_txt[:120],
        hybrid_v2_ocr=int(bool(v2_any or ocr_det)),
    )
    return out


def main() -> None:
    t0 = time.perf_counter()
    items = build_inventory()
    print(f"[Arm 5A] Auditing {len(items)} images (holdout + ext58 clean) across 4 CPU workers...", flush=True)
    rows = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for i, res in enumerate(ex.map(eval_one, items), 1):
            rows.append(res)
            if i % 30 == 0 or i == len(items):
                print(f"  [{i}/{len(items)} | {time.perf_counter()-t0:.1f}s] last={res['vendor']} {res['filename'][:25]} v2={res['v2_any']} ocr={res['ocr_det']}", flush=True)

    df = pd.DataFrame(rows)
    csv_p = OUT_DIR / "arm5a_detector_holdout.csv"
    df.to_csv(csv_p, index=False)

    # Print crisp summary by corpus / category / vendor
    summary = {}
    print("\n=== ARM 5A SUMMARY BY CORPUS & CATEGORY ===")
    for (corp, cat), g in df.groupby(["corpus", "category"]):
        n = len(g)
        rec = dict(
            n=int(n),
            v1_any=int(g["v1_any"].sum()),
            v2_band=int(g["v2_band"].sum()),
            v2_any=int(g["v2_any"].sum()),
            hdr_flag=int(g["hdr_flag"].sum()),
            ocr_det=int(g["ocr_det"].sum()),
            hybrid=int(g["hybrid_v2_ocr"].sum()),
        )
        summary[f"{corp}__{cat}"] = rec
        print(f"  {corp:12s} | {cat:20s} (n={n:3d}) | v1={rec['v1_any']:3d} | v2_band={rec['v2_band']:3d} | v2_any={rec['v2_any']:3d} | hdr={rec['hdr_flag']:3d} | ocr={rec['ocr_det']:3d} | v2|ocr={rec['hybrid']:3d}")

    print("\n=== ARM 5A BREAKDOWN BY VENDOR ===")
    by_vendor = {}
    for (corp, cat, ven), g in df.groupby(["corpus", "category", "vendor"]):
        n = len(g)
        herrs = pd.to_numeric(g["v2_h_err"], errors="coerce").dropna()
        med_err = float(herrs.abs().median()) if len(herrs) else None
        rec = dict(
            corpus=corp, category=cat, n=int(n),
            v1_any=int(g["v1_any"].sum()),
            v2_band=int(g["v2_band"].sum()),
            v2_any=int(g["v2_any"].sum()),
            hdr_flag=int(g["hdr_flag"].sum()),
            ocr_det=int(g["ocr_det"].sum()),
            hybrid=int(g["hybrid_v2_ocr"].sum()),
            v2_med_abs_h_err_px=med_err,
        )
        by_vendor[f"{corp}__{ven}"] = rec
        print(f"  {ven:20s} ({cat:19s}, n={n:3d}) | v1={rec['v1_any']:3d} | v2={rec['v2_any']:3d} (band={rec['v2_band']:3d}, med|dh|={med_err}) | hdr={rec['hdr_flag']:3d} | ocr={rec['ocr_det']:3d} | hyb={rec['hybrid']:3d}")

    (OUT_DIR / "arm5a_summary.json").write_text(json.dumps({"by_category": summary, "by_vendor": by_vendor}, indent=2), encoding="utf-8")
    print(f"\nSaved {csv_p} and arm5a_summary.json in {time.perf_counter()-t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
