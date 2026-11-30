"""Deployed v5 OCR-guided banner detector, full vendor metadata parser, and full-frame text masker.

Lives outside `src/cma/` so the pre-inspection package under `src/cma/` remains untouched at ef69de6.
Provides:
  1. inspect_vendor_metadata(path): parses FEI 34682/34683, Zeiss 34118 (dp_image_store),
     TESCAN 50431, JEOL .txt ($CM_IMAGE_SIZE), and Hitachi .txt (DataSize), cleanly separating
     TIFF vs non-TIFF formats and editor-stripped tags.
  2. detect_ocr_standalone(gray): CPU RapidOCR on outer 22% top/bottom strips with divider margin.
  3. detect_ocr_hybrid(gray): THE deployed Box 1 rule — RapidOCR detection (0% FPR gate) followed
     by uncapped pixel-band boundary refinement up to 24% height, with OCR-box fallback on
     transparent overlays lacking a uniform background band.
  4. detect_ocr_fullframe_boxes(gray): full-frame RapidOCR bounding boxes for masking floating
     interior scale bars and detached corner logos.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile

_OCR = None
_UNIT_RE = re.compile(
    r"(\d\s*(k[vV]|u?µ?m|nm|mm|k[xX]|X\b|nA|pA|V\b)|EHT|WD|HFW|SEM|ZEISS|TESCAN|JEOL|HITACHI|HV\s*:?|MAG|TLD|BSE|SED|SEI|COMPO|DF4|HAADF)",
    re.I,
)


def _get_ocr():
    global _OCR
    if _OCR is None:
        from rapidocr_onnxruntime import RapidOCR
        _OCR = RapidOCR(intra_op_num_threads=1, inter_op_num_threads=1, use_cls=False)
    return _OCR


@dataclass(frozen=True)
class MetadataResult:
    is_tiff: bool
    ext: str
    vendor_tag: str
    software_tag: str
    hdr_flag: bool
    hdr_h_px: int


def inspect_vendor_metadata(path: Path) -> MetadataResult:
    """Parse native vendor TIFF tags and companion .txt/.hdr sidecars."""
    ext = path.suffix.lower()
    is_tiff = ext in (".tif", ".tiff")
    vendor_tag = "none"
    software_tag = ""
    hdr_flag = False
    hdr_h_px = 0

    # 1. Check companion sidecars (.txt / .hdr) for JEOL, Hitachi, TESCAN
    sidecar_h = None
    sidecar_tag = None
    for sc_ext in (".txt", ".hdr", ".TXT", ".HDR"):
        sc = path.with_suffix(sc_ext)
        if sc.exists():
            txt = sc.read_text(encoding="latin-1", errors="ignore")[:8000]
            tl = txt.lower()
            if "$cm_image_size" in tl or "jeol" in tl:
                sidecar_tag = "JEOL_txt"
                m = re.search(r"\$CM_IMAGE_SIZE\s+(\d+)\s+(\d+)", txt, re.I)
                if m:
                    sidecar_h = int(m.group(2))
            elif "datasize=" in tl or "hitachi" in tl:
                sidecar_tag = "Hitachi_txt"
                m = re.search(r"DataSize\s*=\s*(\d+)\s*[xX\*]\s*(\d+)", txt, re.I)
                if m:
                    sidecar_h = int(m.group(2))
            elif "tescan" in tl:
                sidecar_tag = "TESCAN_hdr"
                m = re.search(r"ImageHeight\s*=\s*(\d+)", txt, re.I)
                if m:
                    sidecar_h = int(m.group(1))
            if sidecar_tag:
                break

    if not is_tiff:
        return MetadataResult(False, ext, sidecar_tag or "non_tiff", "", False, 0)

    try:
        p_open = "\\\\?\\" + str(path.resolve()) if len(str(path)) > 240 else str(path)
        with tifffile.TiffFile(p_open) as tf:
            p0 = tf.pages[0]
            tif_h, tif_w = int(p0.shape[0]), int(p0.shape[1])
            tags = {t.code: t for t in p0.tags.values()}
            if 305 in tags:
                software_tag = str(tags[305].value).strip()[:40]

            # Zeiss SmartSEM tag 34118
            if 34118 in tags:
                vendor_tag = "Zeiss_34118"
                cz = getattr(tf, "sem_metadata", None) or {}
                sr = cz.get("dp_image_store")
                if sr and isinstance(sr, tuple) and len(sr) >= 2:
                    m = re.search(r"(\d+)\s*\*\s*(\d+)", str(sr[1]))
                    if m:
                        zw, zh = int(m.group(1)), int(m.group(2))
                        if tif_h > zh and tif_w == zw:
                            return MetadataResult(True, ext, vendor_tag, software_tag, True, tif_h - zh)
                return MetadataResult(True, ext, vendor_tag, software_tag, False, 0)

            # FEI / Thermo Fisher XML tag 34683 or ASCII tag 34682
            if 34683 in tags or 34682 in tags:
                vendor_tag = "FEI_34683" if 34683 in tags else "FEI_34682"
                fh = fw = None
                fei_meta = getattr(tf, "fei_metadata", None)
                if isinstance(fei_meta, dict):
                    img_blk = fei_meta.get("Image", {})
                    if isinstance(img_blk, dict):
                        try:
                            if "ResolutionY" in img_blk:
                                fh = int(img_blk["ResolutionY"])
                            if "ResolutionX" in img_blk:
                                fw = int(img_blk["ResolutionX"])
                        except Exception:
                            fh = fw = None
                if fh is None:
                    s = str((tags.get(34683) or tags.get(34682)).value)
                    m = re.search(r"<Height>(\d+)</Height>", s) or re.search(r"ResolutionY\s*=\s*(\d+)", s)
                    if m:
                        fh = int(m.group(1))
                    mw = re.search(r"<Width>(\d+)</Width>", s) or re.search(r"ResolutionX\s*=\s*(\d+)", s)
                    if mw:
                        fw = int(mw.group(1))
                # Guard against 90-deg rotated TIFFs where ImageLength == ResolutionX and ImageWidth == ResolutionY
                if fh is not None and tif_h > fh and not (fw is not None and tif_h == fw and tif_w == fh):
                    return MetadataResult(True, ext, vendor_tag, software_tag, True, tif_h - fh)
                return MetadataResult(True, ext, vendor_tag, software_tag, False, 0)

            # TESCAN TIFF tag 50431
            if 50431 in tags:
                vendor_tag = "TESCAN_50431"
                s = str(tags[50431].value)
                m = re.search(r"ImageHeight\s*=\s*(\d+)", s)
                if m:
                    th = int(m.group(1))
                    if tif_h > th:
                        return MetadataResult(True, ext, vendor_tag, software_tag, True, tif_h - th)
                return MetadataResult(True, ext, vendor_tag, software_tag, False, 0)

            # Fallback: intact sidecar height mismatch on TIFF (e.g., JEOL .txt / Hitachi .txt)
            if sidecar_tag is not None:
                vendor_tag = sidecar_tag
                if sidecar_h is not None and tif_h > sidecar_h:
                    return MetadataResult(True, ext, vendor_tag, software_tag, True, tif_h - sidecar_h)
                return MetadataResult(True, ext, vendor_tag, software_tag, False, 0)

    except Exception:
        pass
    return MetadataResult(True, ext, vendor_tag, software_tag, hdr_flag, hdr_h_px)


def _refine_opaque_band_height(gray: np.ndarray, side: str, ocr_raw_h: int, max_frac: float = 0.24) -> int | None:
    """Scan inward from the image edge to locate the exact opaque banner transition row.

    Does NOT impose a 14% cap (allows up to 24% height, covering 17%-tall TESCAN Vega bars).
    Skips a 1-2 px outer border frame when estimating modal banner background intensity, and
    accepts an opaque edge band (>= 20 px) even when floating interior measurement annotations
    extend `ocr_raw_h` higher into the micrograph.
    """
    H, W = gray.shape[:2]
    max_h = min(int(round(max_frac * H)), max(ocr_raw_h + max(48, int(round(0.06 * H))), int(round(0.20 * H))))
    if max_h < 16:
        return None
    if side == "bottom":
        rows = gray[H - max_h :, :][::-1, :]
    else:
        rows = gray[:max_h, :]
    q = (rows >> 3).astype(np.int16)
    # Sample modal background from rows [2..8] to ignore a 1-2 px black/white outer border line (e.g. Zeiss white bar)
    r_lo = 2 if len(rows) > 8 else 0
    r_hi = min(len(rows), r_lo + 6)
    outer = q[r_lo:r_hi, :].ravel()
    bg_bin = int(np.bincount(outer, minlength=32).argmax())
    near_bg = np.abs(q - bg_bin) <= 1
    flat_frac = near_bg.mean(axis=1)
    # Require strong flat background right inside the outer border (opaque banner vs transparent microstructure)
    if float(np.median(flat_frac[r_lo:r_hi])) < 0.70:
        return None
    gap = 0
    last_flat = 0
    last_anchor = 0
    for r in range(r_lo, len(flat_frac)):
        f = float(flat_frac[r])
        if f >= 0.45:
            last_flat = r + 1
            if f >= 0.80:
                last_anchor = r + 1
            gap = 0
        else:
            gap += 1
            if gap > 5:
                break
    band_h = last_anchor if last_anchor >= 20 else last_flat
    if band_h < 20:
        return None
    # Verify band_h is consistent with banner scale (not a tiny 20px border when ocr_raw_h is e.g. 160px on an opaque 4-line bar,
    # while allowing floating interior measurement text above a >=40px opaque bar like JEOL cathode P3-004)
    if band_h < ocr_raw_h - 10 and band_h < 40:
        return None
    # Check up to 3 rows just past band_h for a crisp horizontal divider line
    for extra in range(1, 4):
        idx = band_h + extra - 1
        if idx < len(rows):
            r_std = float(rows[idx].std())
            if r_std < 32.0:
                band_h = idx + 1
            else:
                break
    return int(band_h)


@dataclass(frozen=True)
class OCRDetectResult:
    detected: bool
    side: str
    raw_h_px: int
    crop_h_px: int
    mode: str  # "none" | "ocr_only" | "band_refined" | "ocr_fallback"
    n_boxes: int
    sample_txt: str
    runtime_ms: float


def detect_ocr_standalone(gray: np.ndarray, edge_frac: float = 0.22) -> OCRDetectResult:
    """Standalone CPU RapidOCR edge banner detector with fixed divider clearance margin."""
    t0 = time.perf_counter()
    ocr = _get_ocr()
    H, W = gray.shape[:2]
    sc = min(1.0, 640.0 / max(H, W))
    g = cv2.resize(gray, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else gray
    gh, gw = g.shape[:2]
    sh = max(36, int(round(edge_frac * gh)))

    best = None
    for side, strip in (("bottom", g[gh - sh :, :]), ("top", g[:sh, :])):
        res, _ = ocr(cv2.cvtColor(strip, cv2.COLOR_GRAY2RGB))
        if not res:
            continue
        kept = []
        for box, txt, conf in res:
            t_clean = str(txt).strip()
            alnum = sum(c.isalnum() for c in t_clean)
            if float(conf) >= 0.60 and alnum >= 2:
                kept.append((box, t_clean, float(conf)))
        has_unit = any(_UNIT_RE.search(t) for _, t, _ in kept)
        if (len(kept) >= 2) or (len(kept) >= 1 and has_unit):
            if side == "bottom":
                min_y = min(min(pt[1] for pt in b) for b, _, _ in kept)
                raw_h = int(round((sh - min_y) / sc))
            else:
                max_y = max(max(pt[1] for pt in b) for b, _, _ in kept)
                raw_h = int(round(max_y / sc))
            # Margin above text to clear divider/scale-bar graphics
            margin = max(12, int(round(0.018 * H)))
            crop_h = min(int(round(0.25 * H)), raw_h + margin)
            cand = (len(kept), side, raw_h, crop_h, " | ".join(t for _, t, _ in kept[:4]))
            if best is None or cand[0] > best[0]:
                best = cand

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if best is None:
        return OCRDetectResult(False, "", 0, 0, "none", 0, "", dt_ms)
    n_b, side, raw_h, crop_h, txt = best
    return OCRDetectResult(True, side, raw_h, crop_h, "ocr_only", n_b, txt, dt_ms)


def detect_ocr_hybrid(gray: np.ndarray, edge_frac: float = 0.22, margin_px: int = 4) -> OCRDetectResult:
    """Deployed Box 1 detector: OCR detection (0% FPR gate) -> uncapped band refinement -> OCR fallback."""
    t0 = time.perf_counter()
    ocr_res = detect_ocr_standalone(gray, edge_frac=edge_frac)
    if not ocr_res.detected:
        return OCRDetectResult(False, "", 0, 0, "none", 0, "", (time.perf_counter() - t0) * 1000.0)

    H = gray.shape[0]
    band_h = _refine_opaque_band_height(gray, ocr_res.side, ocr_res.raw_h_px, max_frac=0.24)
    if band_h is not None:
        crop_h = min(int(round(0.25 * H)), band_h + margin_px)
        return OCRDetectResult(
            True, ocr_res.side, band_h, crop_h, "band_refined",
            ocr_res.n_boxes, ocr_res.sample_txt, (time.perf_counter() - t0) * 1000.0,
        )
    # Transparent overlay (no uniform band): fall back cleanly to OCR box + clearance margin
    return OCRDetectResult(
        True, ocr_res.side, ocr_res.raw_h_px, ocr_res.crop_h_px, "ocr_fallback",
        ocr_res.n_boxes, ocr_res.sample_txt, (time.perf_counter() - t0) * 1000.0,
    )


def detect_ocr_fullframe_boxes(gray: np.ndarray, pad_frac: float = 0.025) -> tuple[list[tuple[int, int, int, int]], float]:
    """Run CPU RapidOCR over the full frame to detect floating interior scale bars & corner logos."""
    t0 = time.perf_counter()
    ocr = _get_ocr()
    H, W = gray.shape[:2]
    sc = min(1.0, 800.0 / max(H, W))
    g = cv2.resize(gray, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else gray
    res, _ = ocr(cv2.cvtColor(g, cv2.COLOR_GRAY2RGB))
    boxes: list[tuple[int, int, int, int]] = []
    pad_x = max(14, int(round(pad_frac * W)))
    pad_y = max(14, int(round(pad_frac * H)))
    if res:
        for box, txt, conf in res:
            t_clean = str(txt).strip()
            alnum = sum(c.isalnum() for c in t_clean)
            if float(conf) >= 0.55 and alnum >= 2:
                xs = [pt[0] / sc for pt in box]
                ys = [pt[1] / sc for pt in box]
                x0 = max(0, int(round(min(xs))) - pad_x)
                y0 = max(0, int(round(min(ys))) - pad_y)
                x1 = min(W, int(round(max(xs))) + pad_x)
                y1 = min(H, int(round(max(ys))) + pad_y)
                boxes.append((x0, y0, x1, y1))
    return boxes, (time.perf_counter() - t0) * 1000.0
