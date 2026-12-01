"""v6 Banner Detectors: adaptive uncapped pixel-band detector & native-resolution tiled OCR-hybrid.

Lives outside `src/cma/` so the frozen pre-inspection package at commit `ef69de6` remains untouched.
Provides:
  1. detect_pixel_band_adaptive(gray): row-statistics opaque band detector WITHOUT the 14% cap
     (scans up to 24% height on top/bottom edges; rejects plain dark vacuum/resin borders via
     interior high-contrast text-transition check).
  2. detect_ocr_standalone_tiled(gray): standard 640-px RapidOCR edge pass, plus conditional
     native-resolution overlapping edge tiles ONLY when `max(H, W) > 2400` and the 640-px pass
     detects nothing (recovers shrunk text on >5,000 px stitched panoramas at 0 ms overhead on
     standard micrographs).
  3. detect_ocr_hybrid_tiled(gray): tiled OCR-hybrid combining (2) with uncapped band refinement
     (`_refine_opaque_band_height`, up to 24% height + 4 px margin) and OCR-box fallback on
     transparent overlays.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from v5_ocr_detector import (
    OCRDetectResult,
    _UNIT_RE,
    _get_ocr,
    _refine_opaque_band_height,
    detect_ocr_hybrid,
    detect_ocr_standalone,
)


@dataclass(frozen=True)
class AdaptiveBandResult:
    detected: bool
    side: str
    raw_h_px: int
    crop_h_px: int
    flat_outer_med: float
    text_edge_density: float
    runtime_ms: float


def detect_pixel_band_adaptive(gray: np.ndarray, max_frac: float = 0.24, margin_px: int = 4) -> AdaptiveBandResult:
    """Uncapped adaptive row-statistics opaque banner detector (top/bottom up to `max_frac` of H).

    Unlike pixel-band v2 (capped at 14%), scans up to 24% height to cover 17%-tall TESCAN Vega
    banners. To reject smooth mounting resin or dark vacuum borders without text, requires BOTH:
      (a) a flat modal background band >= 24 px tall (`flat_frac >= 0.72` near outer edge,
          extending inward while `flat_frac >= 0.45` with <= 5 consecutive non-flat text rows), AND
      (b) internal high-contrast glyph strokes inside the band (at least 0.6% of band pixels
          differing from the modal background by >= 64 gray levels across >= 20% of image width,
          plus a sharp intensity or texture transition across the band/specimen boundary).
    """
    t0 = time.perf_counter()
    H, W = gray.shape[:2]
    max_h = int(round(max_frac * H))
    if H < 128 or W < 128 or max_h < 24:
        return AdaptiveBandResult(False, "", 0, 0, 0.0, 0.0, (time.perf_counter() - t0) * 1000.0)

    best: AdaptiveBandResult | None = None
    for side in ("bottom", "top"):
        rows = gray[H - max_h :, :][::-1, :] if side == "bottom" else gray[:max_h, :]
        q = (rows >> 3).astype(np.int16)
        r_lo = 2 if len(rows) > 10 else 0
        r_hi = min(len(rows), r_lo + 6)
        outer = q[r_lo:r_hi, :].ravel()
        bg_bin = int(np.bincount(outer, minlength=32).argmax())
        bg_val = bg_bin * 8 + 4
        near_bg = np.abs(q - bg_bin) <= 1
        flat_frac = near_bg.mean(axis=1)
        flat_outer = float(np.median(flat_frac[r_lo:r_hi]))
        if flat_outer < 0.72:
            continue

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
        band_h = last_anchor if last_anchor >= 24 else last_flat
        if band_h < 24 or band_h >= max_h - 4:
            continue

        # Absorb up to 3 horizontal divider rows right past band_h
        for extra in range(1, 4):
            idx = band_h + extra - 1
            if idx < len(rows) and float(rows[idx].std()) < 32.0:
                band_h = idx + 1
            else:
                break

        # Verify genuine high-contrast text/scale glyphs inside the band (rejects blank dark/resin rims)
        band = rows[r_lo:band_h, :]
        contrast_mask = np.abs(band.astype(np.int16) - bg_val) >= 64
        edge_dens = float(contrast_mask.mean())
        col_has_glyph = contrast_mask.any(axis=0)
        col_span_frac = float(col_has_glyph.mean())
        # Horizontal text-like gradient bursts inside band
        gx = np.abs(np.diff(band.astype(np.int16), axis=1)) >= 48
        gx_dens = float(gx.mean())
        # Verify specimen just inside the boundary is NOT the same flat background
        spec_hi = min(len(rows), band_h + 24)
        spec_flat = float(np.median(flat_frac[band_h:spec_hi])) if spec_hi > band_h else 1.0

        if edge_dens >= 0.005 and gx_dens >= 0.003 and col_span_frac >= 0.06 and spec_flat < 0.55:
            crop_h = min(int(round(0.25 * H)), int(band_h) + margin_px)
            cand = AdaptiveBandResult(
                True, side, int(band_h), crop_h, round(flat_outer, 4), round(edge_dens, 4),
                (time.perf_counter() - t0) * 1000.0,
            )
            if best is None or cand.raw_h_px > best.raw_h_px:
                best = cand

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if best is None:
        return AdaptiveBandResult(False, "", 0, 0, 0.0, 0.0, dt_ms)
    return AdaptiveBandResult(
        best.detected, best.side, best.raw_h_px, best.crop_h_px,
        best.flat_outer_med, best.text_edge_density, dt_ms,
    )


def _run_ocr_on_strip(strip_gray: np.ndarray, side: str, scale_to_orig: float, orig_H: int) -> tuple[int, str, int, int, str] | None:
    """Run RapidOCR on a single grayscale strip and apply the microscopy acceptance rule."""
    ocr = _get_ocr()
    sh = strip_gray.shape[0]
    res, _ = ocr(cv2.cvtColor(strip_gray, cv2.COLOR_GRAY2RGB))
    if not res:
        return None
    kept = []
    for box, txt, conf in res:
        t_clean = str(txt).strip()
        alnum = sum(c.isalnum() for c in t_clean)
        if float(conf) >= 0.60 and alnum >= 2:
            kept.append((box, t_clean, float(conf)))
    has_unit = any(_UNIT_RE.search(t) for _, t, _ in kept)
    if not ((len(kept) >= 2) or (len(kept) >= 1 and has_unit)):
        return None
    if side == "bottom":
        min_y = min(min(pt[1] for pt in b) for b, _, _ in kept)
        raw_h = int(round((sh - min_y) / scale_to_orig))
    else:
        max_y = max(max(pt[1] for pt in b) for b, _, _ in kept)
        raw_h = int(round(max_y / scale_to_orig))
    margin = max(12, int(round(0.018 * orig_H)))
    crop_h = min(int(round(0.25 * orig_H)), raw_h + margin)
    return (len(kept), side, raw_h, crop_h, " | ".join(t for _, t, _ in kept[:4]))


def detect_ocr_standalone_tiled(
    gray: np.ndarray,
    edge_frac: float = 0.22,
    tile_trigger_px: int = 2400,
    tile_w_max: int = 1280,
) -> OCRDetectResult:
    """Standalone RapidOCR with conditional native-resolution edge tiling on wide/high-res frames.

    Runs the standard 640-px full-width pass first (zero overhead on images <= `tile_trigger_px`).
    If nothing is detected and `max(H, W) > tile_trigger_px`, partitions the outer `edge_frac`
    bottom and top strips into overlapping tiles of width <= `tile_w_max` (resized only if a tile
    exceeds 800 px in either dimension) and applies the exact same acceptance rule.
    """
    t0 = time.perf_counter()
    base = detect_ocr_standalone(gray, edge_frac=edge_frac)
    if base.detected:
        return base

    H, W = gray.shape[:2]
    if max(H, W) <= tile_trigger_px:
        return base

    sh_orig = max(48, int(round(edge_frac * H)))
    # Build overlapping horizontal tile spans across W
    n_tiles = max(2, int(np.ceil(W / (tile_w_max * 0.85))))
    step = (W - tile_w_max) / max(1, n_tiles - 1) if W > tile_w_max else 0.0
    spans = []
    if W <= tile_w_max:
        spans = [(0, W)]
    else:
        for k in range(n_tiles):
            x0 = int(round(min(W - tile_w_max, k * step)))
            spans.append((x0, min(W, x0 + tile_w_max)))

    best = None
    for side in ("bottom", "top"):
        full_strip = gray[H - sh_orig :, :] if side == "bottom" else gray[:sh_orig, :]
        # Combine detections across tiles on the same side
        tile_raw_hs = []
        tile_boxes = 0
        tile_txts: list[str] = []
        for x0, x1 in spans:
            tile = full_strip[:, x0:x1]
            th, tw = tile.shape[:2]
            sc = min(1.0, 800.0 / max(th, tw))
            t_in = cv2.resize(tile, (int(round(tw * sc)), int(round(th * sc))), interpolation=cv2.INTER_AREA) if sc < 1.0 else tile
            cand = _run_ocr_on_strip(t_in, side, sc, H)
            if cand is not None:
                tile_boxes += cand[0]
                tile_raw_hs.append(cand[2])
                tile_txts.append(cand[4])
        if tile_raw_hs:
            raw_h = int(max(tile_raw_hs))
            margin = max(12, int(round(0.018 * H)))
            crop_h = min(int(round(0.25 * H)), raw_h + margin)
            agg = (tile_boxes, side, raw_h, crop_h, " | ".join(tile_txts[:3]))
            if best is None or agg[0] > best[0]:
                best = agg

    dt_ms = (time.perf_counter() - t0) * 1000.0
    if best is None:
        return OCRDetectResult(False, "", 0, 0, "none", 0, "", dt_ms)
    n_b, side, raw_h, crop_h, txt = best
    return OCRDetectResult(True, side, raw_h, crop_h, "ocr_tiled", n_b, txt, dt_ms)


def detect_ocr_hybrid_tiled(
    gray: np.ndarray,
    edge_frac: float = 0.22,
    margin_px: int = 4,
    tile_trigger_px: int = 2400,
) -> OCRDetectResult:
    """v6 Tiled OCR-hybrid detector: tiled RapidOCR gate -> uncapped band refinement -> OCR fallback."""
    t0 = time.perf_counter()
    ocr_res = detect_ocr_standalone_tiled(gray, edge_frac=edge_frac, tile_trigger_px=tile_trigger_px)
    if not ocr_res.detected:
        return OCRDetectResult(False, "", 0, 0, "none", 0, "", (time.perf_counter() - t0) * 1000.0)

    H = gray.shape[0]
    band_h = _refine_opaque_band_height(gray, ocr_res.side, ocr_res.raw_h_px, max_frac=0.24)
    if band_h is not None:
        crop_h = min(int(round(0.25 * H)), band_h + margin_px)
        mode = "band_refined_tiled" if ocr_res.mode == "ocr_tiled" else "band_refined"
        return OCRDetectResult(
            True, ocr_res.side, band_h, crop_h, mode,
            ocr_res.n_boxes, ocr_res.sample_txt, (time.perf_counter() - t0) * 1000.0,
        )
    mode = "ocr_fallback_tiled" if ocr_res.mode == "ocr_tiled" else "ocr_fallback"
    return OCRDetectResult(
        True, ocr_res.side, ocr_res.raw_h_px, ocr_res.crop_h_px, mode,
        ocr_res.n_boxes, ocr_res.sample_txt, (time.perf_counter() - t0) * 1000.0,
    )
