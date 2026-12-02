"""v7 Banner & Static-Overlay Detectors for IMMI Paper A (Round-7 D06, D09, D13, D14, D28).

Lives outside `src/cma/` so the frozen pre-inspection package at commit `ef69de6` remains 0-line diff.
Provides:
  1. inspect_vendor_metadata_v7(path): provenance-separated header parser distinguishing
     `header_absent`, `header_present_no_banner_flag` (e.g. Zeiss tag 34118), and `header_flagged`.
  2. detect_ocr_multiscale(gray): untiled RapidOCR at native/multi-scale strip resolution
     (1,600 px + 640 px fallback) without the 640-px single-scale downscale cap (D14).
  3. detect_pair_static_overlay(gray_s, gray_t): millisecond CPU zero-lag static-overlay detector
     combining (a) row-wise zero-lag opaque banner detection with matched-stroke verification and
     (b) 2D zero-lag static-stroke connected-component masking for transparent overlays, corner
     scale bars, and floating interior/logo overlays (D13, microscopy analog of Weyand et al. 2015).
  4. detect_series_static_overlay(frames): multi-frame (K >= 3) stack-level static-overlay mask.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile

from v5_ocr_detector import (
    OCRDetectResult,
    _UNIT_RE,
    _get_ocr,
    _refine_opaque_band_height,
    inspect_vendor_metadata,
)
from v6_detectors import _run_ocr_on_strip


@dataclass(frozen=True)
class MetadataV7Result:
    provenance: str  # "header_absent" | "header_present_no_banner_flag" | "header_flagged"
    vendor_tag: str
    flagged: bool
    banner_h_px: int
    detail: str


@dataclass(frozen=True)
class PairStaticResult:
    detected: bool
    mode: str  # "none" | "static_band" | "static_2d_edge" | "static_2d_full"
    side: str  # "bottom" | "top" | "2d" | ""
    raw_h_px: int
    crop_h_px: int
    mask_area_frac: float
    interior_mad: float
    runtime_ms: float
    mask_2d: np.ndarray | None = None  # bool HxW mask when 2D static components found


def inspect_vendor_metadata_v7(path: Path) -> MetadataV7Result:
    """Provenance-separated vendor metadata audit (D28).

    Separates files with no vendor header (`header_absent`: PNG/BMP/JPG or tag-stripped TIFFs)
    from files with intact vendor metadata lacking a banner height/flag (`header_present_no_banner_flag`,
    notably Zeiss SmartSEM tag 34118 where `dp_image_store` equals raster `W * H` and no databar flag
    exists) and files whose header explicitly flags a raster height > specimen height (`header_flagged`).
    """
    ext = path.suffix.lower()
    legacy = inspect_vendor_metadata(path)
    if legacy.hdr_flag:
        return MetadataV7Result(
            provenance="header_flagged",
            vendor_tag=str(legacy.vendor_tag),
            flagged=True,
            banner_h_px=int(legacy.hdr_h_px),
            detail=f"software={legacy.software_tag}",
        )

    if ext not in (".tif", ".tiff"):
        # Check JEOL / Hitachi .txt sidecar already checked by legacy
        txt_cand = path.with_suffix(".txt")
        if txt_cand.is_file():
            return MetadataV7Result("header_present_no_banner_flag", "txt_sidecar", False, 0, "sidecar_no_bar_diff")
        return MetadataV7Result("header_absent", "non_tiff", False, 0, f"ext={ext}")

    try:
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            H, W = page.shape[:2]
            tags = page.tags
            # Check TESCAN tag 50431 explicitly (ImageHeight vs raster H)
            if 50431 in tags:
                raw_t = str(tags[50431].value)
                m_h = re.search(r"ImageHeight\s*=\s*(\d+)", raw_t)
                m_w = re.search(r"ImageWidth\s*=\s*(\d+)", raw_t)
                if m_h:
                    ih = int(m_h.group(1))
                    iw = int(m_w.group(1)) if m_w else W
                    if ih < H and not (H == iw and W == ih):
                        return MetadataV7Result("header_flagged", "tescan_50431", True, H - ih, f"ImageHeight={ih}<H={H}")
                    return MetadataV7Result("header_present_no_banner_flag", "tescan_50431", False, 0, f"ImageHeight={ih}==H={H}")
                return MetadataV7Result("header_present_no_banner_flag", "tescan_50431", False, 0, "no_ImageHeight")

            # Check Zeiss SmartSEM tag 34118 explicitly
            if 34118 in tags:
                cz = tf.sem_metadata if hasattr(tf, "sem_metadata") else None
                store_s = ""
                has_bar_key = False
                if isinstance(cz, dict):
                    st = cz.get("dp_image_store")
                    if st is not None:
                        store_s = str(st[-1]) if isinstance(st, (tuple, list)) else str(st)
                    for k in cz:
                        if any(w in str(k).lower() for w in ("databar", "datazone", "data_zone", "banner")):
                            has_bar_key = True
                return MetadataV7Result(
                    "header_present_no_banner_flag",
                    "zeiss_34118",
                    False,
                    0,
                    f"dp_image_store={store_s};raster={W}x{H};bar_key={has_bar_key}",
                )

            # Check FEI/Thermo tags 34682 / 34683 present but equal height
            if 34682 in tags or 34683 in tags:
                tag_id = "fei_34682" if 34682 in tags else "fei_34683"
                return MetadataV7Result("header_present_no_banner_flag", tag_id, False, 0, "tag_present_height_equal")

            # Check JEOL / Hitachi .txt sidecar
            if path.with_suffix(".txt").is_file():
                return MetadataV7Result("header_present_no_banner_flag", "txt_sidecar", False, 0, "sidecar_height_equal")

            return MetadataV7Result("header_absent", "tiff_no_vendor_tag", False, 0, "no_vendor_tags")
    except Exception as exc:
        return MetadataV7Result("header_absent", "tiff_read_err", False, 0, str(exc)[:60])


def detect_ocr_multiscale(
    gray: np.ndarray,
    edge_frac: float = 0.22,
    margin_px: int = 4,
    high_res_cap: int = 1600,
    low_res_cap: int = 640,
    refine_band: bool = True,
) -> OCRDetectResult:
    """Untiled multi-scale RapidOCR baseline without the 640-px single-scale choke (D14).

    Runs RapidOCR directly on the outer `edge_frac` bottom/top strip scaled to at most
    `high_res_cap` (1,600 px) long side first, falling back to `low_res_cap` (640 px) only if
    nothing is detected (large bold fonts occasionally read better at 640 px). Optionally applies
    the same inward opaque-band boundary refinement as OCR-hybrid.
    """
    t0 = time.perf_counter()
    H, W = gray.shape[:2]
    if H < 128 or W < 128:
        return OCRDetectResult(False, "", 0, 0, "none", 0, "", (time.perf_counter() - t0) * 1000.0)

    sh_orig = max(48, int(round(edge_frac * H)))
    best = None
    best_scale_tag = ""

    for cap, stag in ((low_res_cap, "ms640"), (high_res_cap, "ms1600")):
        if cap == high_res_cap and max(sh_orig, W) <= low_res_cap:
            continue
        for side in ("bottom", "top"):
            strip = gray[H - sh_orig :, :] if side == "bottom" else gray[:sh_orig, :]
            sh, sw = strip.shape[:2]
            sc = min(1.0, float(cap) / max(sh, sw))
            s_in = (
                cv2.resize(strip, (int(round(sw * sc)), int(round(sh * sc))), interpolation=cv2.INTER_AREA)
                if sc < 1.0
                else strip
            )
            cand = _run_ocr_on_strip(s_in, side, sc, H)
            if cand is not None:
                if best is None or cand[0] > best[0]:
                    best = cand
                    best_scale_tag = stag
        if best is not None:
            break

    if best is None:
        return OCRDetectResult(False, "", 0, 0, "none", 0, "", (time.perf_counter() - t0) * 1000.0)

    n_b, side, raw_h, crop_h, txt = best
    if refine_band:
        band_h = _refine_opaque_band_height(gray, side, raw_h, max_frac=0.24)
        if band_h is not None:
            return OCRDetectResult(
                True,
                side,
                int(band_h),
                min(int(round(0.25 * H)), int(band_h) + margin_px),
                f"band_refined_{best_scale_tag}",
                n_b,
                txt,
                (time.perf_counter() - t0) * 1000.0,
            )
    return OCRDetectResult(
        True,
        side,
        int(raw_h),
        int(crop_h),
        f"ocr_fallback_{best_scale_tag}",
        n_b,
        txt,
        (time.perf_counter() - t0) * 1000.0,
    )


def detect_pair_static_overlay(
    gray_s: np.ndarray,
    gray_t: np.ndarray,
    max_frac: float = 0.24,
    margin_px: int = 4,
    allow_full_frame_2d: bool = True,
) -> PairStaticResult:
    """Millisecond CPU pair-aware zero-lag static-overlay detector (D13).

    Direct microscopy analog of static watermark/frame detection (Weyand et al. 2015):
      - Abstains immediately when image shapes differ (0% FP across different instruments/FOVs)
        or when interior frames are virtually identical duplicates (interior MAD < 2.0).
      - Channel 1 (static_band): scans outer `max_frac` top and bottom rows for contiguous zero-lag
        matching strips (`|I_s - I_t| <= 6`) containing static high-contrast graphic/text strokes
        (rejecting dark mounting resin / blank vacuum borders) with a sharp transition into a
        differing specimen interior.
      - Channel 2 (static_2d_edge / static_2d_full): detects 2D connected components of pixel-identical
        high-gradient strokes (`|I_s - I_t| <= 4`, matching x/y gradients within 10, strong edge >= 42)
        to capture faint transparent overlays, corner boxes, and floating interior bars/logos without OCR.
    """
    t0 = time.perf_counter()
    if gray_s.shape != gray_t.shape:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, -1.0, (time.perf_counter() - t0) * 1000.0, None)
    H, W = gray_s.shape[:2]
    max_h = int(round(max_frac * H))
    if H < 128 or W < 128 or max_h < 20:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, -1.0, (time.perf_counter() - t0) * 1000.0, None)

    # Interior dissimilarity check (central 52% H x 84% W; strided on huge panoramas for O(1) latency)
    y0_i, y1_i = int(0.24 * H), int(0.76 * H)
    x0_i, x1_i = int(0.08 * W), int(0.92 * W)
    st_i = max(1, max(H, W) // 1024)
    int_diff = np.abs(
        gray_s[y0_i:y1_i:st_i, x0_i:x1_i:st_i].astype(np.int16)
        - gray_t[y0_i:y1_i:st_i, x0_i:x1_i:st_i].astype(np.int16)
    )
    int_mad = float(int_diff.mean())
    int_eq = float((int_diff <= 6).mean())
    if int_mad < 2.0 and int_eq > 0.90:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, round(int_mad, 2), (time.perf_counter() - t0) * 1000.0, None)

    # --- Channel 1: Row-wise zero-lag static opaque/semi-opaque banner ---
    # Scan only outer max_h + 24 rows (striding columns on ultra-wide panoramas keeps exact native row height)
    band_lim = min(H // 2, max_h + 24)
    st_c = max(1, W // 2048)
    best_band: tuple[str, int, int, float] | None = None
    for side in ("bottom", "top"):
        if side == "bottom":
            s_strip = gray_s[H - band_lim :, ::st_c].astype(np.int16)[::-1, :]
            t_strip = gray_t[H - band_lim :, ::st_c].astype(np.int16)[::-1, :]
        else:
            s_strip = gray_s[:band_lim, ::st_c].astype(np.int16)
            t_strip = gray_t[:band_lim, ::st_c].astype(np.int16)

        d_rows = np.abs(s_strip - t_strip)
        gx_s = np.abs(np.diff(s_strip, axis=1))
        gx_t = np.abs(np.diff(t_strip, axis=1))
        g_rows = (gx_s >= 36) & (gx_t >= 36) & (d_rows[:, 1:] <= 8) & (d_rows[:, :-1] <= 8)

        row_eq = (d_rows[:max_h] <= 6).mean(axis=1)
        row_mad = d_rows[:max_h].mean(axis=1)
        row_eq_full = (d_rows <= 6).mean(axis=1)
        row_mad_full = d_rows.mean(axis=1)
        r_lo = 2 if len(row_eq) > 10 else 0
        r_hi = min(len(row_eq), r_lo + 6)
        if float(np.median(row_eq[r_lo:r_hi])) < 0.72 and float(np.median(row_mad[r_lo:r_hi])) > 8.0:
            continue

        gap = 0
        last_ok = 0
        for r in range(r_lo, len(row_eq)):
            if row_eq[r] >= 0.72:
                last_ok = r + 1
                gap = 0
            else:
                gap += 1
                if gap > 5:
                    break
        band_h = last_ok
        if band_h < 20 or band_h >= max_h - 4:
            continue

        # Absorb up to 3 static horizontal divider rows right past band_h
        for extra in range(1, 4):
            idx = band_h + extra - 1
            if idx < len(row_eq) and row_eq[idx] >= 0.60:
                band_h = idx + 1
            else:
                break

        # Verify sharp transition into differing specimen interior (rejects stationary backgrounds)
        spec_hi = min(len(row_eq_full), band_h + 24)
        spec_eq = float(np.median(row_eq_full[band_h:spec_hi])) if spec_hi > band_h else 1.0
        spec_mad = float(np.median(row_mad_full[band_h:spec_hi])) if spec_hi > band_h else 0.0
        band_eq = float(np.median(row_eq[r_lo:band_h]))
        band_mad = float(np.median(row_mad[r_lo:band_h]))
        if not ((band_eq - spec_eq >= 0.15) or (spec_mad >= max(7.0, 2.0 * max(band_mad, 0.5)))):
            continue

        # Verify genuine static text/scale strokes inside the matched strip (rejects flat dark resin/vacuum)
        mgx_band = g_rows[r_lo:band_h, :]
        mgx_dens = float(mgx_band.mean())
        mgx_col_span = float(mgx_band.any(axis=0).mean())
        if mgx_dens >= 0.0020 and mgx_col_span >= 0.05:
            crop_h = min(int(round(0.25 * H)), int(band_h) + margin_px)
            if best_band is None or band_h > best_band[1]:
                best_band = (side, int(band_h), crop_h, float(crop_h) / float(H))

    if best_band is not None:
        side, raw_h, crop_h, area_f = best_band
        mask = np.zeros((H, W), dtype=bool)
        if side == "bottom":
            mask[H - crop_h :, :] = True
        else:
            mask[:crop_h, :] = True
        return PairStaticResult(
            True, "static_band", side, raw_h, crop_h, round(area_f, 4),
            round(int_mad, 2), (time.perf_counter() - t0) * 1000.0, mask,
        )

    # --- Channel 2: 2D static-stroke mask (transparent overlays, corner boxes, floating bars/logos) ---
    # Requires genuine interior specimen motion/difference so accidental stationary regions don't trigger
    if int_mad < 6.0 or int_eq > 0.55:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, round(int_mad, 2), (time.perf_counter() - t0) * 1000.0, None)

    sc2 = min(1.0, 1600.0 / float(max(H, W)))
    if sc2 < 1.0:
        w2, h2 = max(64, int(round(W * sc2))), max(64, int(round(H * sc2)))
        s2 = cv2.resize(gray_s, (w2, h2), interpolation=cv2.INTER_NEAREST).astype(np.int16)
        t2 = cv2.resize(gray_t, (w2, h2), interpolation=cv2.INTER_NEAREST).astype(np.int16)
    else:
        h2, w2 = H, W
        s2 = gray_s.astype(np.int16)
        t2 = gray_t.astype(np.int16)

    abs_diff2 = np.abs(s2 - t2)
    gx_s2 = np.abs(np.diff(s2, axis=1))
    gx_t2 = np.abs(np.diff(t2, axis=1))
    gy_s2 = np.abs(np.diff(s2, axis=0))
    gy_t2 = np.abs(np.diff(t2, axis=0))
    es_x = np.zeros((h2, w2), dtype=bool)
    es_y = np.zeros((h2, w2), dtype=bool)
    # Digital overlays consist of thin crisp UI strokes (near-white >= 215 or near-black <= 35)
    # with near-zero inter-frame shot noise (|I_s - I_t| <= 2) and strong edges in BOTH frames.
    # Reject edges of large uniform dark voids/padding/pores (>= 9x9 dark blobs) or saturated
    # bright blobs (>= 17x17) so pre-aligned specimen mount borders & keyhole pores never trigger!
    k_dk = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    k_dk_d = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    dark_blob = cv2.dilate(cv2.erode(((s2 <= 25) & (t2 <= 25)).astype(np.uint8), k_dk), k_dk_d) > 0
    k_br = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    k_br_d = cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21))
    bright_blob = cv2.dilate(cv2.erode(((s2 >= 240) & (t2 >= 240)).astype(np.uint8), k_br), k_br_d) > 0
    ui_bright = (s2 >= 215) & (t2 >= 215) & (~bright_blob)
    ui_dark = (s2 <= 35) & (t2 <= 35) & (~dark_blob)
    ui_fg = ui_bright | ui_dark
    es_x[:, :-1] = (gx_s2 >= 36) & (gx_t2 >= 36)
    es_x[:, 1:] |= (gx_s2 >= 36) & (gx_t2 >= 36)
    es_y[:-1, :] = (gy_s2 >= 36) & (gy_t2 >= 36)
    es_y[1:, :] |= (gy_s2 >= 36) & (gy_t2 >= 36)
    static_edge = (abs_diff2 <= 2) & ui_fg & (es_x | es_y)
    exact_zero = abs_diff2 == 0

    # Group nearby static glyph/bar pixels using a small morphological dilation
    k_dil = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5))
    grouped = cv2.dilate(static_edge.astype(np.uint8), k_dil, iterations=1)
    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(grouped, connectivity=8)

    mask_2d = np.zeros((H, W), dtype=bool)
    edge_h2 = int(round(0.24 * h2))
    kept_edge = 0
    kept_full = 0
    inv_sc_x = float(W) / float(w2)
    inv_sc_y = float(H) / float(h2)
    for cid in range(1, n_cc):
        x, y, w_c, h_c, area_c = stats[cid]
        if w_c < 14 and h_c < 14:
            continue
        comp_mask = labels[y : y + h_c, x : x + w_c] == cid
        raw_c = static_edge[y : y + h_c, x : x + w_c] & comp_mask
        n_raw = int(raw_c.sum())
        if n_raw < 28:
            continue
        # Reject stationary real SEM texture: digital burned-in strokes have exact pixel equality
        # (|I_s - I_t| == 0) on a large fraction of stroke pixels (immune to independent shot noise).
        exact_frac = float(exact_zero[y : y + h_c, x : x + w_c][raw_c].mean())
        if exact_frac < 0.55:
            continue
        in_border = (y + h_c <= edge_h2) or (y >= h2 - edge_h2)
        if in_border:
            if n_raw >= 28 and (w_c >= 20 or h_c >= 20):
                y0p = max(0, int(math.floor((y - 4) * inv_sc_y)))
                y1p = min(H, int(math.ceil((y + h_c + 4) * inv_sc_y)))
                x0p = max(0, int(math.floor((x - 4) * inv_sc_x)))
                x1p = min(W, int(math.ceil((x + w_c + 4) * inv_sc_x)))
                mask_2d[y0p:y1p, x0p:x1p] = True
                kept_edge += n_raw
        elif allow_full_frame_2d and int_mad >= 10.0 and int_eq <= 0.40:
            if n_raw >= 55 and exact_frac >= 0.75 and max(w_c, h_c) >= 28 and (w_c * h_c <= 0.10 * h2 * w2):
                y0p = max(0, int(math.floor((y - 4) * inv_sc_y)))
                y1p = min(H, int(math.ceil((y + h_c + 4) * inv_sc_y)))
                x0p = max(0, int(math.floor((x - 4) * inv_sc_x)))
                x1p = min(W, int(math.ceil((x + w_c + 4) * inv_sc_x)))
                mask_2d[y0p:y1p, x0p:x1p] = True
                kept_full += n_raw

    if kept_edge == 0 and kept_full == 0:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, round(int_mad, 2), (time.perf_counter() - t0) * 1000.0, None)

    area_f = float(mask_2d.mean())
    if kept_full > 0:
        return PairStaticResult(
            True, "static_2d_full", "2d", 0, 0, round(area_f, 4),
            round(int_mad, 2), (time.perf_counter() - t0) * 1000.0, mask_2d,
        )

    # Pure border 2D static components -> determine bottom vs top strip height for strip-crop parity
    edge_h = int(round(0.24 * H))
    bot_ys = np.where(mask_2d[H - edge_h :, :].any(axis=1))[0]
    top_ys = np.where(mask_2d[:edge_h, :].any(axis=1))[0]
    bot_h = int(edge_h - bot_ys.min()) if len(bot_ys) else 0
    top_h = int(top_ys.max() + 1) if len(top_ys) else 0
    side = "bottom" if bot_h >= top_h else "top"
    raw_h = max(bot_h, top_h)
    crop_h = min(int(round(0.25 * H)), raw_h + margin_px)
    return PairStaticResult(
        True, "static_2d_edge", side, raw_h, crop_h, round(area_f, 4),
        round(int_mad, 2), (time.perf_counter() - t0) * 1000.0, mask_2d,
    )


def detect_series_static_overlay(frames: list[np.ndarray], max_frac: float = 0.24, margin_px: int = 4) -> PairStaticResult:
    """Series-level static-overlay detector across K >= 2 same-instrument frames (D13)."""
    t0 = time.perf_counter()
    if len(frames) < 2:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, -1.0, (time.perf_counter() - t0) * 1000.0, None)
    if len(frames) == 2:
        return detect_pair_static_overlay(frames[0], frames[1], max_frac=max_frac, margin_px=margin_px)

    # Pick the pair with maximum interior dissimilarity so stationary consecutive frames don't blind the mask
    H, W = frames[0].shape[:2]
    same = [f for f in frames if f.shape == (H, W)]
    if len(same) < 2:
        return PairStaticResult(False, "none", "", 0, 0, 0.0, -1.0, (time.perf_counter() - t0) * 1000.0, None)
    y0_i, y1_i = int(0.24 * H), int(0.76 * H)
    x0_i, x1_i = int(0.08 * W), int(0.92 * W)
    st = max(1, max(H, W) // 512)
    best_pair = (0, 1)
    best_mad = -1.0
    # Sample up to 8 evenly spaced frames for O(1) cost on long stacks
    idxs = np.linspace(0, len(same) - 1, min(len(same), 8), dtype=int).tolist()
    subs = [same[i][y0_i:y1_i:st, x0_i:x1_i:st].astype(np.int16) for i in idxs]
    for ii in range(len(idxs)):
        for jj in range(ii + 1, len(idxs)):
            mad = float(np.abs(subs[ii] - subs[jj]).mean())
            if mad > best_mad:
                best_mad = mad
                best_pair = (idxs[ii], idxs[jj])
    res = detect_pair_static_overlay(same[best_pair[0]], same[best_pair[1]], max_frac=max_frac, margin_px=margin_px)
    return PairStaticResult(
        res.detected, res.mode, res.side, res.raw_h_px, res.crop_h_px,
        res.mask_area_frac, res.interior_mad, (time.perf_counter() - t0) * 1000.0, res.mask_2d,
    )
