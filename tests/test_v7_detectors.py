"""Unit tests for v7 detectors (D13 pair/series static overlay, D14 multi-scale OCR, D28 provenance metadata)."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from v7_detectors import detect_pair_static_overlay, detect_series_static_overlay  # noqa: E402


def _make_textured_pair(H: int = 768, W: int = 1024, shift: tuple[int, int] = (45, 25)) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    base = rng.integers(30, 220, size=(H + 80, W + 80), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 1.2)
    s = base[:H, :W].copy()
    t = base[shift[1] : shift[1] + H, shift[0] : shift[0] + W].copy()
    return s, t


def test_pair_static_bar_free_zero_fp():
    s, t = _make_textured_pair()
    res = detect_pair_static_overlay(s, t)
    assert not res.detected, f"False positive on bar-free pair: {res}"


def test_pair_static_dark_resin_border_zero_fp():
    s, t = _make_textured_pair()
    # Add uniform dark mounting resin strip at bottom of both images (no text strokes!)
    s[-90:, :] = 18
    t[-90:, :] = 19
    res = detect_pair_static_overlay(s, t)
    assert not res.detected, f"False positive on uniform dark resin border: {res}"


def test_pair_static_shape_mismatch_abstains():
    s, t = _make_textured_pair()
    res = detect_pair_static_overlay(s, t[:600, :800])
    assert not res.detected


def test_pair_static_opaque_banner_exact():
    s, t = _make_textured_pair()
    # Draw identical 80-px vendor banner at bottom with differing filename text on right
    for img, fname in ((s, "IMG_001.tif"), (t, "IMG_002.tif")):
        img[-80:, :] = 20
        cv2.line(img, (0, 768 - 80), (1023, 768 - 80), 220, 2)
        cv2.putText(img, "HV 10.0 kV   WD 5.2 mm   mag 2500x   50 um", (20, 768 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 240, 2)
        cv2.putText(img, fname, (820, 768 - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, 240, 2)
    res = detect_pair_static_overlay(s, t)
    assert res.detected and res.mode == "static_band" and res.side == "bottom"
    assert abs(res.raw_h_px - 80) <= 4, f"Expected ~80 px, got {res.raw_h_px}"


def test_pair_static_transparent_overlay():
    s, t = _make_textured_pair()
    # Burn transparent white text directly onto shifting micrograph texture (no opaque band)
    for img in (s, t):
        cv2.putText(img, "15.0kV 8.4mm x5.00k SE(M)  10um", (30, 768 - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 255, 2)
        cv2.line(img, (760, 768 - 25), (960, 768 - 25), 255, 3)
    res = detect_pair_static_overlay(s, t)
    assert res.detected and res.mode == "static_2d_edge" and res.side == "bottom"
    assert res.mask_2d is not None and res.mask_area_frac < 0.12


def test_pair_static_floating_interior_logo():
    s, t = _make_textured_pair()
    # Burn a detached graphic logo + floating interior scale bar (no OCR text!)
    for img in (s, t):
        cv2.rectangle(img, (40, 40), (130, 120), 255, 3)
        cv2.circle(img, (85, 80), 25, 255, 3)
        cv2.line(img, (400, 420), (540, 420), 255, 4)
        cv2.line(img, (400, 410), (400, 430), 255, 3)
        cv2.line(img, (540, 410), (540, 430), 255, 3)
    res = detect_pair_static_overlay(s, t)
    assert res.detected and res.mode == "static_2d_full"
    assert res.mask_2d is not None and res.mask_2d[420, 470] and res.mask_2d[80, 60]


def test_series_static_handles_stationary_neighbor():
    s, t = _make_textured_pair()
    for img in (s, t):
        img[-72:, :] = 240
        cv2.putText(img, "EHT=5.00 kV  WD=4.5 mm  20 um", (30, 768 - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75, 10, 2)
    # Frame 0 and 1 identical, frame 2 shifted -> series detector still finds the static banner!
    res = detect_series_static_overlay([s, s.copy(), t])
    assert res.detected and abs(res.raw_h_px - 72) <= 4
