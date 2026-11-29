"""Burned-in overlay (metadata banner / scale-bar caption) detection and cropping. FROZEN for Arm 1.

The detector is a faithful port of the A6 audit (scripts/phaseA_a6_overlay_audit.py, results/phaseA/a6_log.md,
variant v4). Do not retune: Arm 1 is pre-registered on these exact constants. Thresholds:

  Working image: long side downsampled to WORK_MAX = 3072 (INTER_AREA); 16-bit / colour input is reduced to uint8
  grey by ``read_gray_u8`` exactly as A6 did (0.5-99.5 percentile stretch).
  BAND (tested on all four edges; only top/bottom are cropped): a line is band-like when >= FLAT_FRAC = 0.50 of its
  pixels lie in the modal +-1 bin of 32 grey bins, an anchor line when >= ANCHOR_FRAC = 0.90. Band = contiguous
  band-like run from the edge (gap <= GAP = 3 lines), trimmed to end on an anchor line, depth MIN_DEPTH_PX = 6 px
  .. MAX_DEPTH = 12 % of the dimension. Glyphs = 8-connected components of |pixel - band median| > GLYPH_CONTRAST = 50,
  area >= 6 px and <= 2 % of the band, height MIN_GLYPH_H = 5 px .. band height. Accepted iff >= MIN_GLYPHS = 20
  glyphs, >= MIN_UNIFORM = 0.70 of glyph heights within +-UNIFORM_H = 40 % of the median, and >= MIN_LINE_FRAC = 0.75
  of glyph centres inside the best two text lines (+-0.6 median height).
  LABEL (scale-bar caption in a corner, 30 % corner windows, LABEL_WHITE = 250): (a) boxed: saturated rectangular
  component, width 2-20 % / height 1-15 % of the image, aspect 1.5-8, fill >= 0.4, >= LABEL_MIN_HOLES = 2 interior
  dark holes, within LABEL_MARGIN = 8 % of both nearest edges; (b) free text: >= FREE_MIN_GLYPHS = 3 saturated
  glyph components of uniform height, on one line, spread <= 15 % of image width, within 8 % of both edges.

``detect_overlay(gray) -> (side, rows)``: side in {"bottom", "top"}, rows = band height in NATIVE pixels, or None.
  * a text band on the top/bottom edge gives rows = ceil(h_band_px / work_scale);
  * a corner caption (label) gives the side of its corner and rows = ceil(distance from that edge to the caption's
    far side / work_scale) (JUDGEMENT: the crop rule for the C103 caption-only pair is 'crop the band of rows that
    contains the caption');
  * if several candidates exist the one with the most rows wins; left/right bands are detected by ``analyze`` (for
    A6 parity) but never cropped (none occur in AmalgaMatch).

Crop rule (fixed): for a pair where both images carry an overlay on the same side, the UNION height is
  frac = max_i(rows_i / H_i) + SAFETY_MARGIN (2 % of height); each image loses ceil(frac * H_i) rows from that side.
  For equal-sized pairs (all 66 TEM pairs) this is exactly max(rows) + 2 % of H, rounded up, on both images. For the
  one C103 pair the two images differ in size, so the union is taken as a height FRACTION (JUDGEMENT).
  Sham: the fixed fraction SHAM_FRAC is removed from the bottom of both images of an overlay-free pair.
Coordinates: a bottom crop leaves retained pixel coordinates unchanged; a top crop of k rows shifts them by -k.
  ``uncrop_homography`` maps a transform fitted on the cropped pair (target_crop -> source_crop) back to original
  coordinates so GT points are evaluated in original coordinates and none are dropped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WORK_MAX = 3072
MAX_DEPTH = 0.12
MIN_DEPTH_PX = 6
FLAT_FRAC = 0.50
ANCHOR_FRAC = 0.90
MIN_GLYPH_H = 5
UNIFORM_H = 0.40
MIN_UNIFORM = 0.70
MIN_LINE_FRAC = 0.75
GAP = 3
MIN_GLYPHS = 20
GLYPH_CONTRAST = 50
LABEL_WHITE = 250
LABEL_CORNER = 0.30
LABEL_MIN_HOLES = 2
FREE_MIN_GLYPHS = 3
LABEL_MARGIN = 0.08

SAFETY_MARGIN = 0.02
# Median over the 67 overlay pairs of (band fraction + margin) is ~0.0857 (STEM banners 0.0654-0.0657 + 0.02);
# frozen at 0.086 so the sham removes the same fractional band the real crop removes.
SHAM_FRAC = 0.086


def read_gray_u8(path) -> np.ndarray:
    """A6 image reader: cv2.imdecode of the raw bytes, colour -> grey, 16-bit -> 0.5-99.5 percentile stretch."""
    from cma.data.amalgamatch import _long_path  # long-path safe open, as in A6

    buf = np.fromfile(_long_path(Path(path)), dtype=np.uint8)
    im = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if im.ndim == 3:
        im = cv2.cvtColor(im[..., :3], cv2.COLOR_BGR2GRAY)
    if im.dtype != np.uint8:
        a = im.astype(np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        im = np.clip((a - lo) / (hi - lo + 1e-9) * 255, 0, 255).astype(np.uint8)
    return im


def work_image(im: np.ndarray):
    f = min(1.0, WORK_MAX / max(im.shape))
    if f < 1.0:
        im = cv2.resize(im, (int(round(im.shape[1] * f)), int(round(im.shape[0] * f))), interpolation=cv2.INTER_AREA)
    return im, f


def _edge_view(g, edge):
    """Array whose row 0 is the image edge line and rows increase inwards."""
    return {"bottom": g[::-1], "top": g, "left": g.T, "right": g.T[::-1]}[edge]


def band_on_edge(g, edge):
    a = _edge_view(g, edge)
    H = a.shape[0]
    depth = int(MAX_DEPTH * H)
    q = (a[:depth] // 8).astype(np.int32)  # 32 bins
    flat = np.zeros(depth, bool)
    anchor = np.zeros(depth, bool)
    for r in range(depth):
        hst = np.bincount(q[r], minlength=32)
        m = int(hst.argmax())
        s = hst[m] + max(hst[m - 1] if m > 0 else 0, hst[m + 1] if m < 31 else 0)
        flat[r] = s >= FLAT_FRAC * q.shape[1]
        anchor[r] = s >= ANCHOR_FRAC * q.shape[1]
    end, gap, r = -1, 0, 0
    while r < depth:
        if flat[r]:
            end, gap = r, 0
        else:
            gap += 1
            if gap > GAP:
                break
        r += 1
    if end >= 0:
        idx = np.flatnonzero(anchor[:end + 1])
        end = int(idx[-1]) if len(idx) else -1
    h_band = end + 1
    res = dict(edge=edge, h_band_px=int(h_band), yes=False, n_glyphs=0, reason="")
    if h_band < MIN_DEPTH_PX:
        res["reason"] = "too_thin"
        return res
    reg = a[:h_band].astype(np.int16)
    bg = np.median(reg)
    fg = (np.abs(reg - bg) > GLYPH_CONTRAST).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    area_max = 0.02 * reg.size
    gl = [(st[k, cv2.CC_STAT_HEIGHT], st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] / 2.0) for k in range(1, n)
          if st[k, cv2.CC_STAT_AREA] >= 6 and st[k, cv2.CC_STAT_AREA] <= area_max
          and MIN_GLYPH_H <= st[k, cv2.CC_STAT_HEIGHT] <= h_band]
    res["n_glyphs"] = len(gl)
    res["fg_frac"] = float(fg.mean())
    if len(gl) < MIN_GLYPHS:
        res["reason"] = "few_glyphs"
        return res
    hh = np.array([g_[0] for g_ in gl], float)
    cy = np.array([g_[1] for g_ in gl], float)
    med = float(np.median(hh))
    uni = float((np.abs(hh - med) <= UNIFORM_H * med).mean())
    rem = np.ones(len(cy), bool)
    covered = 0
    for _ in range(2):
        best, bm = 0, None
        for c in cy[rem]:
            m_ = rem & (np.abs(cy - c) <= 0.6 * med)
            if m_.sum() > best:
                best, bm = int(m_.sum()), m_
        if bm is None:
            break
        covered += best
        rem &= ~bm
    lines = covered / len(cy)
    res["uniform_h"], res["line_frac"] = uni, lines
    if uni >= MIN_UNIFORM and lines >= MIN_LINE_FRAC:
        res["yes"] = True
    else:
        res["reason"] = "not_text_like"
    return res


def label_in_corners(g):
    """Near-white rectangular boxes with dark holes (text), or free saturated text, in a corner window."""
    h, w = g.shape
    out = []
    wh, ww = int(LABEL_CORNER * h), int(LABEL_CORNER * w)
    wins = {"bottom_left": (h - wh, h, 0, ww), "bottom_right": (h - wh, h, w - ww, w),
            "top_left": (0, wh, 0, ww), "top_right": (0, wh, w - ww, w)}
    for name, (y0, y1, x0, x1) in wins.items():
        sub = (g[y0:y1, x0:x1] >= LABEL_WHITE).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(sub, connectivity=8)
        for k in range(1, n):
            x, y, bw, bh, ar = st[k]
            if bw < 0.02 * w or bw > 0.20 * w or bh < 0.01 * h or bh > 0.15 * h:
                continue
            if not (1.5 <= bw / bh <= 8) or ar / (bw * bh) < 0.4:
                continue
            gx, gy = x0 + x, y0 + y
            if min(gx, w - gx - bw) > LABEL_MARGIN * w or min(gy, h - gy - bh) > LABEL_MARGIN * h:
                continue
            box = sub[y:y + bh, x:x + bw]
            inv = (box == 0).astype(np.uint8)
            m, _, sti, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
            holes = sum(1 for j in range(1, m) if sti[j, 0] > 0 and sti[j, 1] > 0 and sti[j, 0] + sti[j, 2] < bw
                        and sti[j, 1] + sti[j, 3] < bh and sti[j, 4] >= 3)
            if holes >= LABEL_MIN_HOLES:
                out.append(dict(corner=name, bbox=[int(x0 + x), int(y0 + y), int(bw), int(bh)], holes=int(holes)))
        if any(o["corner"] == name for o in out):
            continue
        gl = []
        for k in range(1, n):
            x, y, bw, bh, ar = st[k]
            gx, gy = x0 + x, y0 + y
            if not (0.008 * h <= bh <= 0.06 * h) or bw > 0.06 * w or ar < 6:
                continue
            if min(gx, w - gx - bw) > LABEL_MARGIN * w or min(gy, h - gy - bh) > LABEL_MARGIN * h:
                continue
            gl.append((gx, gy, bw, bh))
        if len(gl) >= FREE_MIN_GLYPHS:
            hs = np.array([g_[3] for g_ in gl], float)
            cyv = np.array([g_[1] + g_[3] / 2 for g_ in gl], float)
            cxv = np.array([g_[0] for g_ in gl], float)
            med = np.median(hs)
            keep = (np.abs(hs - med) <= UNIFORM_H * med) & (np.abs(cyv - np.median(cyv)) <= 0.6 * med)
            if keep.sum() >= FREE_MIN_GLYPHS and np.ptp(cxv[keep]) <= 0.15 * w:
                gk = [g_ for g_, kk in zip(gl, keep) if kk]
                x_ = min(g_[0] for g_ in gk)
                y_ = min(g_[1] for g_ in gk)
                out.append(dict(corner=name, bbox=[int(x_), int(y_), int(max(g_[0] + g_[2] for g_ in gk) - x_),
                                                   int(max(g_[1] + g_[3] for g_ in gk) - y_)], holes=-int(keep.sum())))
    return out


def analyze(gray: np.ndarray) -> dict:
    """Full A6 record for a uint8 grey image: band_edges, band_frac, label_corners, labels (working px), work_scale."""
    g, f = work_image(gray)
    bands = {e: band_on_edge(g, e) for e in ("bottom", "top", "left", "right")}
    labels = label_in_corners(g)
    H, W = g.shape
    yes_edges = [e for e, b in bands.items() if b["yes"]]
    dim = {"bottom": H, "top": H, "left": W, "right": W}
    return dict(h=int(gray.shape[0]), w=int(gray.shape[1]), overlay=bool(yes_edges or labels), band_edges=yes_edges,
                label_corners=[lb["corner"] for lb in labels],
                band_frac={e: round(bands[e]["h_band_px"] / dim[e], 4) for e in yes_edges},
                band_px={e: bands[e]["h_band_px"] for e in yes_edges}, labels=labels, work_scale=f, work_hw=(H, W))


def _candidates(a: dict) -> list[tuple[int, str, str]]:
    """(native rows, side, tag) for every top/bottom band and corner caption of an analyze() record.
    tag is 'band:<edge>' or 'label:<corner>' (the A6 pair-level 'same edge / same corner' identity)."""
    f, (Hw, _) = a["work_scale"], a["work_hw"]
    cands = []
    for e in ("bottom", "top"):
        if e in a["band_px"]:
            cands.append((math.ceil(a["band_px"][e] / f), e, f"band:{e}"))
    for lb in a["labels"]:
        _, y, _, bh = lb["bbox"]
        if lb["corner"].startswith("bottom"):
            cands.append((math.ceil((Hw - y) / f), "bottom", f"label:{lb['corner']}"))
        else:
            cands.append((math.ceil((y + bh) / f), "top", f"label:{lb['corner']}"))
    return cands


def detect_overlay(gray: np.ndarray):
    """Return (side, rows) with side in {"bottom","top"} and rows the native-pixel band height, or None."""
    a = analyze(gray)
    cands = _candidates(a)
    if not cands:
        return None
    rows, side, _ = max(cands)
    return side, int(min(rows, gray.shape[0] - 1))


# ------------------------------------------------------------------------------------------------ crop rule


@dataclass(frozen=True)
class CropRule:
    """Rows removed from `side` of the source and of the target (native pixels); kind = 'overlay' | 'sham'."""
    kind: str
    side: str
    rows_src: int
    rows_tgt: int

    @property
    def offset_src(self) -> tuple[int, int]:  # (dx, dy) added to original coords to get cropped coords is -offset
        return (0, self.rows_src if self.side == "top" else 0)

    @property
    def offset_tgt(self) -> tuple[int, int]:
        return (0, self.rows_tgt if self.side == "top" else 0)


def overlay_rule(a_src: dict, a_tgt: dict) -> CropRule | None:
    """Overlay crop rule from the two images' analyze() records; None unless A6 flags a SHARED overlay
    (same top/bottom band edge, or the same label corner; left/right bands are never cropped).

    Per image, rows = the largest overlay candidate on the shared side (so a data bar that is not itself shared
    is still removed). frac = max_i(rows_i / H_i) + SAFETY_MARGIN; each image loses ceil(frac * H_i) rows."""
    ca, cb = _candidates(a_src), _candidates(a_tgt)
    shared_tags = {t for _, _, t in ca} & {t for _, _, t in cb}
    if not shared_tags:
        return None
    sides = {s for _, s, t in ca if t in shared_tags}
    best = None
    for side in sorted(sides):
        rs = max(r for r, s, _ in ca if s == side)
        rt = max(r for r, s, _ in cb if s == side)
        fr = max(rs / a_src["h"], rt / a_tgt["h"])
        if best is None or fr > best[0]:
            best = (fr, side)
    frac, side = best[0] + SAFETY_MARGIN, best[1]
    return CropRule("overlay", side, math.ceil(frac * a_src["h"]), math.ceil(frac * a_tgt["h"]))


def sham_rule(shape_src, shape_tgt, frac: float = SHAM_FRAC) -> CropRule:
    return CropRule("sham", "bottom", math.ceil(frac * shape_src[0]), math.ceil(frac * shape_tgt[0]))


def _crop(img: np.ndarray, side: str, k: int) -> np.ndarray:
    if k <= 0:
        return img
    return img[k:] if side == "top" else img[: img.shape[0] - k]


def crop_overlay(src: np.ndarray, tgt: np.ndarray, rule: CropRule | None):
    """Crop both images by the rule. Returns (src_c, tgt_c); rule None returns the inputs."""
    if rule is None:
        return src, tgt
    return _crop(src, rule.side, rule.rows_src), _crop(tgt, rule.side, rule.rows_tgt)


def _translate(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def uncrop_homography(H_crop: np.ndarray, rule: CropRule | None) -> np.ndarray:
    """H fitted on the cropped pair (target_crop -> source_crop) expressed in ORIGINAL coordinates.

    p_crop = p_orig - offset  =>  H_orig = T(+off_src) @ H_crop @ T(-off_tgt). Bottom crops have zero offset."""
    H = np.asarray(H_crop, dtype=np.float64)
    if rule is None:
        return H
    (sx, sy), (tx, ty) = rule.offset_src, rule.offset_tgt
    return _translate(sx, sy) @ H @ _translate(-tx, -ty)


# -------------------------------------------------------------------------------- Arm-3 inpaint & synthetic bar


def _inpaint_band(img: np.ndarray, side: str, k: int, seed: int) -> np.ndarray:
    """Replace `k` rows on `side` ('bottom' | 'top') with interior-matched stochastic texture.

    Preserves exact (H, W[, C]) dimensions and dtype while removing burned-in text without
    introducing vertical extrapolation streaks or a sharp shared horizontal edge.
    """
    arr = np.asarray(img)
    if k <= 0:
        return arr.copy()
    is_u8 = arr.dtype == np.uint8
    f = arr.astype(np.float32) / 255.0 if is_u8 else arr.astype(np.float32).copy()
    h, w = f.shape[:2]
    k = min(int(k), h - 1)
    if k <= 0:
        return arr.copy()

    adj = f[max(0, h - 2 * k) : h - k] if side == "bottom" else f[k : min(h, 2 * k)]
    rng = np.random.default_rng(int(seed))
    z = rng.standard_normal((k, w)).astype(np.float32)
    z = cv2.GaussianBlur(z, (3, 3), 0.8)
    z = (z - float(z.mean())) / (float(z.std()) + 1e-6)

    if f.ndim == 2:
        mu = float(adj.mean())
        sd = max(float(adj.std()), 0.015)
        band = np.clip(mu + sd * z, 0.0, 1.0)
        edge_row = adj[-1:] if side == "bottom" else adj[:1]
        edge_smooth = cv2.GaussianBlur(edge_row, (31, 1), 0.0)
    else:
        c = f.shape[2]
        mu = adj.reshape(-1, c).mean(axis=0)
        sd = np.maximum(adj.reshape(-1, c).std(axis=0), 0.015)
        band = np.clip(mu[None, None, :] + sd[None, None, :] * z[..., None], 0.0, 1.0)
        edge_row = adj[-1:] if side == "bottom" else adj[:1]
        edge_smooth = cv2.GaussianBlur(edge_row, (31, 1), 0.0)

    # Smooth cosine feather at the interior boundary (<= 6 px) to remove any sharp step edge.
    feather = min(6, max(2, k // 12))
    t = np.linspace(0.0, 1.0, feather, dtype=np.float32)
    alpha = 0.5 * (1.0 - np.cos(np.pi * t))  # 0 at seam -> 1 into band
    if f.ndim == 3:
        alpha = alpha[:, None, None]
    else:
        alpha = alpha[:, None]

    out = f.copy()
    if side == "bottom":
        band[:feather] = (1.0 - alpha) * edge_smooth + alpha * band[:feather]
        out[h - k :] = band
    else:
        rev_a = alpha[::-1]
        band[-feather:] = (1.0 - rev_a) * edge_smooth + rev_a * band[-feather:]
        out[:k] = band

    if is_u8:
        return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
    return out.astype(arr.dtype)


def inpaint_overlay(
    src: np.ndarray, tgt: np.ndarray, rule: CropRule | None, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Inpaint the detected overlay band on both images with independent stochastic texture.

    Unlike `crop_overlay`, image shapes (and pixel coordinate frames) are strictly unchanged,
    controlling for aspect-ratio or resize effects. Independent RNG seeds guarantee zero
    cross-image correlation inside the filled strip.
    """
    if rule is None:
        return src, tgt
    seed_s = (int(seed) * 2654435761 + 104729) & 0xFFFFFFFF
    seed_t = (int(seed) * 2654435761 + 224737) & 0xFFFFFFFF
    return (
        _inpaint_band(src, rule.side, rule.rows_src, seed_s),
        _inpaint_band(tgt, rule.side, rule.rows_tgt, seed_t),
    )


def _render_velox_bar_canvas(canvas_h: int = 144, canvas_w: int = 2048) -> np.ndarray:
    """Render a realistic two-line Thermo Fisher / Velox-style instrument metadata bar (uint8)."""
    bar = np.full((canvas_h, canvas_w), 86, dtype=np.uint8)
    # Subtle top hairline divider + vertical cell dividers matching real STEM exports
    bar[0:2, :] = 140
    cols = [
        (0, 210, "Size", "2048"),
        (210, 460, "Dwell", "10.0 us"),
        (460, 690, "HV", "200 kV"),
        (690, 1020, "WD", "10.2 mm"),
        (1020, 1340, "Det", "ETD-SE"),
        (1340, 1520, "Spot", "5.0"),
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    for x0, x1, top_txt, bot_txt in cols:
        if x0 > 0:
            cv2.line(bar, (x0, 8), (x0, canvas_h - 8), 175, 2)
        cv2.putText(bar, top_txt, (x0 + 18, 56), font, 1.35, 245, 3, cv2.LINE_AA)
        cv2.putText(bar, bot_txt, (x0 + 18, 118), font, 1.35, 245, 4, cv2.LINE_AA)
    # Rightmost scale-bar cell
    sx0 = 1520
    cv2.line(bar, (sx0, 8), (sx0, canvas_h - 8), 175, 2)
    cv2.putText(bar, "500 nm", (sx0 + 48, 54), font, 1.35, 245, 3, cv2.LINE_AA)
    cv2.rectangle(bar, (sx0 + 48, 70), (canvas_w - 40, 80), 248, -1)
    cv2.putText(bar, "DF4  2500x", (sx0 + 48, 124), font, 1.25, 245, 3, cv2.LINE_AA)
    return bar


_VELOX_CANVAS: np.ndarray | None = None


def inject_synthetic_bar(
    img: np.ndarray, bar_frac: float = 0.066, style: str = "velox"
) -> tuple[np.ndarray, int]:
    """Append a realistic burned-in microscopy metadata bar below `img`.

    Appending (rather than overwriting) matches Thermo Fisher / Velox TIFF exports (e.g.
    2192 x 2048 = 2048 micrograph + 144 bar) and leaves every micrograph pixel and GT
    keypoint coordinate strictly untouched.

    Returns (img_with_bar, bar_h) preserving input dtype and channel layout.
    """
    global _VELOX_CANVAS
    if style != "velox":
        raise ValueError(f"unsupported synthetic bar style: {style!r}")
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    # Choose bar height so bar_h / (h + bar_h) ~= bar_frac, with a minimum readable height
    bar_h = max(32, int(round(bar_frac / (1.0 - bar_frac) * h)))
    if _VELOX_CANVAS is None:
        _VELOX_CANVAS = _render_velox_bar_canvas()
    interp = cv2.INTER_AREA if (bar_h < _VELOX_CANVAS.shape[0] or w < _VELOX_CANVAS.shape[1]) else cv2.INTER_LINEAR
    bar_u8 = cv2.resize(_VELOX_CANVAS, (w, bar_h), interpolation=interp)
    # Keep glyph contrast crisp after downsampling so text remains sharp at small image sizes
    if bar_h < 60:
        fg = bar_u8 > 125
        bar_u8 = np.where(fg, np.maximum(bar_u8, 220), np.minimum(bar_u8, 88)).astype(np.uint8)

    if arr.dtype == np.uint8:
        bar_typed = bar_u8
    else:
        bar_typed = (bar_u8.astype(np.float32) / 255.0).astype(arr.dtype)

    if arr.ndim == 3:
        bar_typed = np.repeat(bar_typed[..., None], arr.shape[2], axis=2)

    return np.concatenate([arr, bar_typed], axis=0), int(bar_h)


# ----------------------------------------------------------------------- Arm-4 multi-vendor detector & generators

V2_MAX_DEPTH = 0.14
V2_MIN_GLYPHS = 10
V2_GLYPH_CONTRAST = 45
V2_MAX_LINES = 4
V2_EXACT_MARGIN_PX = 4


def band_on_edge_v2(g: np.ndarray, edge: str) -> dict:
    """Generalized multi-vendor text-band detector (1-4 lines, dark/light polarity, edge-background locked)."""
    a = _edge_view(g, edge)
    H, W = a.shape
    depth = int(V2_MAX_DEPTH * H)
    if depth < MIN_DEPTH_PX:
        return dict(edge=edge, h_band_px=0, yes=False, n_glyphs=0, reason="too_thin")
    q = (a[:depth] // 8).astype(np.int32)
    # Lock to the outer edge's modal background bin so adjacent dark/light micrograph margins cannot merge in.
    edge_hst = np.bincount(q[: min(6, depth)].ravel(), minlength=32)
    bg_bin = int(edge_hst.argmax())
    flat = np.zeros(depth, bool)
    anchor = np.zeros(depth, bool)
    for r in range(depth):
        hst = np.bincount(q[r], minlength=32)
        s = hst[bg_bin] + max(hst[bg_bin - 1] if bg_bin > 0 else 0, hst[bg_bin + 1] if bg_bin < 31 else 0)
        flat[r] = s >= FLAT_FRAC * W
        anchor[r] = s >= ANCHOR_FRAC * W
    end, gap, r = -1, 0, 0
    while r < depth:
        if flat[r]:
            end, gap = r, 0
        else:
            gap += 1
            if gap > GAP:
                break
        r += 1
    if end >= 0:
        idx = np.flatnonzero(anchor[: end + 1])
        end = int(idx[-1]) if len(idx) else -1
    h_band = end + 1
    res = dict(edge=edge, h_band_px=int(h_band), yes=False, n_glyphs=0, reason="")
    if h_band < MIN_DEPTH_PX:
        res["reason"] = "too_thin"
        return res
    reg = a[:h_band].astype(np.int16)
    bg = float(np.median(reg))
    fg = (np.abs(reg - bg) > V2_GLYPH_CONTRAST).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    area_max = 0.025 * reg.size
    gl = [
        (
            st[k, cv2.CC_STAT_HEIGHT],
            st[k, cv2.CC_STAT_TOP] + st[k, cv2.CC_STAT_HEIGHT] / 2.0,
            st[k, cv2.CC_STAT_WIDTH],
        )
        for k in range(1, n)
        if 5 <= st[k, cv2.CC_STAT_AREA] <= area_max
        and MIN_GLYPH_H <= st[k, cv2.CC_STAT_HEIGHT] <= h_band
        and st[k, cv2.CC_STAT_WIDTH] <= 0.12 * W
    ]
    res["n_glyphs"] = len(gl)
    res["fg_frac"] = float(fg.mean())
    if len(gl) < V2_MIN_GLYPHS:
        res["reason"] = "few_glyphs"
        return res
    hh = np.array([g_[0] for g_ in gl], float)
    cy = np.array([g_[1] for g_ in gl], float)
    med = float(np.median(hh))
    uni = float((np.abs(hh - med) <= UNIFORM_H * med).mean())
    rem = np.ones(len(cy), bool)
    covered = 0
    for _ in range(V2_MAX_LINES):
        best, bm = 0, None
        for c in cy[rem]:
            m_ = rem & (np.abs(cy - c) <= 0.6 * med)
            if m_.sum() > best:
                best, bm = int(m_.sum()), m_
        if bm is None:
            break
        covered += best
        rem &= ~bm
    lines = covered / len(cy)
    res["uniform_h"], res["line_frac"] = uni, lines
    if uni >= MIN_UNIFORM and lines >= MIN_LINE_FRAC and 0.005 <= res["fg_frac"] <= 0.45:
        res["yes"] = True
    else:
        res["reason"] = "not_text_like"
    return res


def analyze_v2(gray: np.ndarray) -> dict:
    """Generalized multi-vendor top/bottom band detector (ignores left/right stitched padding margins)."""
    g, f = work_image(gray)
    bands = {e: band_on_edge_v2(g, e) for e in ("bottom", "top")}
    labels = label_in_corners(g)
    H, W = g.shape
    yes_edges = [e for e, b in bands.items() if b["yes"]]
    return dict(
        h=int(gray.shape[0]),
        w=int(gray.shape[1]),
        overlay=bool(yes_edges),
        any_overlay=bool(yes_edges or labels),
        band_edges=yes_edges,
        label_corners=[lb["corner"] for lb in labels],
        band_frac={e: round(bands[e]["h_band_px"] / H, 4) for e in yes_edges},
        band_px={e: bands[e]["h_band_px"] for e in yes_edges},
        labels=labels,
        work_scale=f,
        work_hw=(H, W),
    )


def exact_crop_rule(
    a_src: dict,
    a_tgt: dict,
    margin_px: int = V2_EXACT_MARGIN_PX,
    require_shared: bool = True,
) -> CropRule | None:
    """Per-image exact-depth crop rule (no paired max-fraction union, no 2% fractional padding).

    Removes each image's own detected edge-band height plus a small fixed pixel margin (`margin_px`),
    preventing unnecessary interior microstructure loss on unequal-size pairs.
    """
    ca = _candidates(a_src)
    cb = _candidates(a_tgt)
    # Prefer top/bottom text bands; fall back to shared corner labels only when both match
    bands_s = {s: r for r, s, t in ca if t.startswith("band:")}
    bands_t = {s: r for r, s, t in cb if t.startswith("band:")}
    shared_band_sides = sorted(set(bands_s) & set(bands_t))
    if shared_band_sides:
        side = max(shared_band_sides, key=lambda s: max(bands_s[s] / a_src["h"], bands_t[s] / a_tgt["h"]))
        rs = min(a_src["h"] - 1, int(bands_s[side]) + int(margin_px))
        rt = min(a_tgt["h"] - 1, int(bands_t[side]) + int(margin_px))
        return CropRule("overlay_exact", side, rs, rt)
    if not require_shared and (bands_s or bands_t):
        all_sides = sorted(set(bands_s) | set(bands_t))
        side = all_sides[0]
        rs = min(a_src["h"] - 1, int(bands_s.get(side, 0)) + (int(margin_px) if side in bands_s else 0))
        rt = min(a_tgt["h"] - 1, int(bands_t.get(side, 0)) + (int(margin_px) if side in bands_t else 0))
        return CropRule("overlay_exact", side, rs, rt)
    # Fallback to shared corner labels (e.g., C103)
    shared_tags = {t for _, _, t in ca if t.startswith("label:")} & {t for _, _, t in cb if t.startswith("label:")}
    if not shared_tags:
        return None
    side = sorted({s for _, s, t in ca if t in shared_tags})[0]
    rs = max(r for r, s, t in ca if s == side and t in shared_tags) + int(margin_px)
    rt = max(r for r, s, t in cb if s == side and t in shared_tags) + int(margin_px)
    return CropRule("overlay_exact", side, min(a_src["h"] - 1, rs), min(a_tgt["h"] - 1, rt))


def _render_zeiss_canvas(variant: str = "src", canvas_h: int = 160, canvas_w: int = 2048) -> np.ndarray:
    """Render a realistic Zeiss SmartSEM black 2-line bottom data bar (same template, optional diff text)."""
    bar = np.full((canvas_h, canvas_w), 14, dtype=np.uint8)
    bar[0:3, :] = 230
    font = cv2.FONT_HERSHEY_SIMPLEX
    if variant == "tgt":
        scale_lbl = "5 um"
        r1 = [(380, "EHT = 20.00 kV"), (900, "WD = 12.1 mm"), (1380, "Signal A = AsB")]
        r2 = [(380, "Mag = 2.50 KX"), (900, "Date :18 Apr 2024"), (1440, "Time :14:38:05")]
    else:
        scale_lbl = "10 um"
        r1 = [(380, "EHT = 5.00 kV"), (900, "WD =  8.4 mm"), (1380, "Signal A = SE2")]
        r2 = [(380, "Mag = 1.50 KX"), (900, "Date :14 Mar 2024"), (1440, "Time :10:14:22")]
    # Left scale-bar bracket
    cv2.putText(bar, scale_lbl, (65, 58), font, 1.35, 245, 3, cv2.LINE_AA)
    cv2.line(bar, (36, 98), (300, 98), 245, 5)
    cv2.line(bar, (36, 80), (36, 116), 245, 5)
    cv2.line(bar, (300, 80), (300, 116), 245, 5)
    cv2.putText(bar, "ZEISS", (1845, 118), font, 1.35, 235, 3, cv2.LINE_AA)
    for x, txt in r1:
        cv2.putText(bar, txt, (x, 58), font, 1.25, 242, 3, cv2.LINE_AA)
    for x, txt in r2:
        cv2.putText(bar, txt, (x, 124), font, 1.25, 242, 3, cv2.LINE_AA)
    return bar


def _render_jeol_canvas(canvas_h: int = 110, canvas_w: int = 2048) -> np.ndarray:
    """Render a realistic JEOL SEM compact single-line black bar with crisp white text."""
    bar = np.full((canvas_h, canvas_w), 12, dtype=np.uint8)
    bar[0:2, :] = 180
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(bar, "SEI", (36, 74), font, 1.55, 248, 3, cv2.LINE_AA)
    cv2.putText(bar, "15.0kV", (220, 74), font, 1.55, 248, 3, cv2.LINE_AA)
    cv2.putText(bar, "X1,000", (540, 74), font, 1.55, 248, 3, cv2.LINE_AA)
    cv2.rectangle(bar, (880, 48), (1180, 62), 248, -1)
    cv2.putText(bar, "10um", (1210, 74), font, 1.55, 248, 3, cv2.LINE_AA)
    cv2.putText(bar, "WD 10.0mm", (1520, 74), font, 1.55, 248, 3, cv2.LINE_AA)
    return bar


def _render_tescan_3line_canvas(canvas_h: int = 210, canvas_w: int = 2048) -> np.ndarray:
    """Render a realistic TESCAN / Oxford AZtec inverted-polarity (dark text on light gray) 3-line banner."""
    bar = np.full((canvas_h, canvas_w), 236, dtype=np.uint8)
    bar[0:3, :] = 40
    font = cv2.FONT_HERSHEY_SIMPLEX
    rows = [
        [(30, "SEM HV: 20.0 kV"), (560, "WD: 15.00 mm"), (1100, "MIRA3 TESCAN"), (1660, "50 um")],
        [(30, "View field: 208 um"), (560, "Det: BSE"), (1100, "BI: 12.00"), (1620, "Date: 03/14/24")],
        [(30, "SEM MAG: 1.00 kx"), (560, "Vac: HiVac"), (1100, "Oxford AZtec"), (1620, "Scan: 10 us")],
    ]
    ys = (56, 122, 188)
    for y, items in zip(ys, rows):
        for x, txt in items:
            cv2.putText(bar, txt, (x, y), font, 1.15, 20, 3, cv2.LINE_AA)
    # Dark scale bar in top-right cell
    cv2.rectangle(bar, (1620, 68), (1990, 80), 20, -1)
    return bar


MULTI_VENDOR_STYLES = (
    "ctrl_blank",
    "ctrl_texture",
    "ctrl_shared_tex",
    "velox_same",
    "zeiss_same",
    "zeiss_diff",
    "jeol_same",
    "tescan_3line",
    "interior_overlay",
)


def inject_overlay(
    img: np.ndarray,
    style: str,
    variant: str = "src",
    seed: int = 0,
) -> tuple[np.ndarray, int]:
    """Apply a multi-vendor banner, equal-height non-text control, or floating interior overlay.

    For bottom-appended banners/controls, appends below `img` (strictly preserving all original
    micrograph pixels and GT coordinates) and returns `(out_img, bar_h)`.
    For `interior_overlay`, draws a floating scale bar at y = 0.78*H (strictly outside the outer
    12% edge strip) + top-right corner logo in-place and returns `(out_img, 0)`.
    """
    arr = np.asarray(img)
    is_u8 = arr.dtype == np.uint8
    h, w = arr.shape[:2]

    if style == "interior_overlay":
        out = arr.copy()
        f = out.astype(np.float32) / 255.0 if is_u8 else out.astype(np.float32).copy()
        u8 = np.clip(np.round((f[..., 0] if f.ndim == 3 else f) * 255.0), 0, 255).astype(np.uint8)
        # Floating scale bar box at y in [0.74*h, 0.83*h], x in [0.52*w, 0.86*w] (outside outer 12% band!)
        y0, y1 = int(round(0.74 * h)), int(round(0.83 * h))
        x0, x1 = int(round(0.52 * w)), int(round(0.86 * w))
        bh, bw = max(24, y1 - y0), max(80, x1 - x0)
        box = np.full((bh, bw), 24, dtype=np.uint8)
        box[0:2, :] = 235
        box[-2:, :] = 235
        box[:, 0:2] = 235
        box[:, -2:] = 235
        fs = max(0.45, min(2.2, bh / 52.0))
        th = max(1, int(round(fs * 2.0)))
        cv2.putText(box, "20 um", (int(0.10 * bw), int(0.48 * bh)), cv2.FONT_HERSHEY_SIMPLEX, fs, 248, th, cv2.LINE_AA)
        cv2.rectangle(box, (int(0.10 * bw), int(0.64 * bh)), (int(0.88 * bw), int(0.78 * bh)), 248, -1)
        # Top-right corner logo box (strictly inside [0.02*h..0.08*h, 0.82*w..0.98*w])
        ly0, ly1 = int(round(0.02 * h)), int(round(0.085 * h))
        lx0, lx1 = int(round(0.80 * w)), int(round(0.98 * w))
        lbh, lbw = max(18, ly1 - ly0), max(50, lx1 - lx0)
        lbox = np.full((lbh, lbw), 20, dtype=np.uint8)
        lfs = max(0.38, min(1.8, lbh / 42.0))
        lth = max(1, int(round(lfs * 2.0)))
        cv2.putText(lbox, "ZEISS", (int(0.12 * lbw), int(0.74 * lbh)), cv2.FONT_HERSHEY_SIMPLEX, lfs, 245, lth, cv2.LINE_AA)
        u8_copy = u8.copy()
        u8_copy[y0 : y0 + bh, x0 : x0 + bw] = box[: min(bh, h - y0), : min(bw, w - x0)]
        u8_copy[ly0 : ly0 + lbh, lx0 : lx0 + lbw] = lbox[: min(lbh, h - ly0), : min(lbw, w - lx0)]
        # Write patches into output preserving dtype/channels
        if is_u8:
            if out.ndim == 3:
                out[y0 : y0 + bh, x0 : x0 + bw] = box[: min(bh, h - y0), : min(bw, w - x0), None]
                out[ly0 : ly0 + lbh, lx0 : lx0 + lbw] = lbox[: min(lbh, h - ly0), : min(lbw, w - lx0), None]
            else:
                out = u8_copy
            return out, 0
        bf = box[: min(bh, h - y0), : min(bw, w - x0)].astype(np.float32) / 255.0
        lf = lbox[: min(lbh, h - ly0), : min(lbw, w - lx0)].astype(np.float32) / 255.0
        if f.ndim == 3:
            f[y0 : y0 + bh, x0 : x0 + bw] = bf[..., None]
            f[ly0 : ly0 + lbh, lx0 : lx0 + lbw] = lf[..., None]
        else:
            f[y0 : y0 + bh, x0 : x0 + bw] = bf
            f[ly0 : ly0 + lbh, lx0 : lx0 + lbw] = lf
        return f.astype(arr.dtype), 0

    bar_fracs = {
        "ctrl_blank": 0.066,
        "ctrl_texture": 0.066,
        "ctrl_shared_tex": 0.066,
        "velox_same": 0.066,
        "zeiss_same": 0.075,
        "zeiss_diff": 0.075,
        "jeol_same": 0.052,
        "tescan_3line": 0.095,
    }
    if style not in bar_fracs:
        raise ValueError(f"unsupported overlay style: {style!r}")
    bar_frac = bar_fracs[style]
    bar_h = max(32, int(round(bar_frac / (1.0 - bar_frac) * h)))

    if style == "ctrl_blank":
        bar_u8 = np.full((bar_h, w), 86, dtype=np.uint8)
    elif style == "ctrl_texture":
        f_in = arr.astype(np.float32) / 255.0 if is_u8 else arr.astype(np.float32)
        adj = f_in[max(0, h - bar_h) : h]
        mu = float(adj.mean())
        sd = max(float(adj.std()), 0.03)
        s_val = (int(seed) * 2654435761 + (104729 if variant == "src" else 224737)) & 0xFFFFFFFF
        rng = np.random.default_rng(s_val)
        z = cv2.GaussianBlur(rng.standard_normal((bar_h, w)).astype(np.float32), (3, 3), 0.8)
        z = (z - float(z.mean())) / (float(z.std()) + 1e-6)
        bar_u8 = np.clip(np.round((mu + sd * z) * 255.0), 0, 255).astype(np.uint8)
    elif style == "ctrl_shared_tex":
        # Identical high-contrast non-text band-limited noise strip across src and tgt (fixed canvas resized)
        rng = np.random.default_rng(20261129)
        c_raw = rng.standard_normal((144, 2048)).astype(np.float32)
        c_tex = cv2.GaussianBlur(c_raw, (9, 9), 2.2)
        c_tex = (c_tex - float(c_tex.mean())) / (float(c_tex.std()) + 1e-6)
        canvas = np.clip(np.round((0.50 + 0.28 * c_tex) * 255.0), 15, 240).astype(np.uint8)
        bar_u8 = cv2.resize(canvas, (w, bar_h), interpolation=cv2.INTER_AREA if w < 2048 else cv2.INTER_LINEAR)
    else:
        if style == "velox_same":
            canvas = _render_velox_bar_canvas()
        elif style == "zeiss_same":
            canvas = _render_zeiss_canvas(variant="src")
        elif style == "zeiss_diff":
            canvas = _render_zeiss_canvas(variant=variant)
        elif style == "jeol_same":
            canvas = _render_jeol_canvas()
        elif style == "tescan_3line":
            canvas = _render_tescan_3line_canvas()
        else:
            raise ValueError(style)
        interp = cv2.INTER_AREA if (bar_h < canvas.shape[0] or w < canvas.shape[1]) else cv2.INTER_LINEAR
        bar_u8 = cv2.resize(canvas, (w, bar_h), interpolation=interp)
        if bar_h < 60:
            if style == "tescan_3line":
                fg = bar_u8 < 140
                bar_u8 = np.where(fg, np.minimum(bar_u8, 30), np.maximum(bar_u8, 225)).astype(np.uint8)
            else:
                fg = bar_u8 > 125
                bar_u8 = np.where(fg, np.maximum(bar_u8, 220), np.minimum(bar_u8, 88 if style == "velox_same" else 20)).astype(np.uint8)

    bar_typed = bar_u8 if is_u8 else (bar_u8.astype(np.float32) / 255.0).astype(arr.dtype)
    if arr.ndim == 3:
        bar_typed = np.repeat(bar_typed[..., None], arr.shape[2], axis=2)
    return np.concatenate([arr, bar_typed], axis=0), int(bar_h)
