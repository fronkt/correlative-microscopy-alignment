"""Evaluate zero-GPU-cost post-warp appearance baselines (MI & NGF) on all 187 AmalgaMatch pairs x 6 matchers."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from cma.data.amalgamatch import AmalgaMatchLoader
from cma.overlay import analyze, crop_overlay, overlay_rule, read_gray_u8
from cma.pipeline.verify import REJECT, _gray_capped, verification_score
from cma.triage import auroc

ROOT = Path(__file__).resolve().parents[1]
AM_ROOT = Path(r"C:\Users\frank\Documents\correlative-microscopy-alignment\data\AmalgaMatch")
RES_A3 = ROOT / "results" / "arm3"
BACKBONES = ["minima_sp_lg", "matchanything", "minima_loftr", "ma_roma", "romav2", "minima_roma"]


def ngf_score(source: np.ndarray, target: np.ndarray, H_target_to_source: np.ndarray, max_side: int = 512, min_overlap: float = 0.05) -> float:
    """Normalized Gradient Fields (Haber & Modersitzki 2006) alignment score over valid overlap."""
    H = np.asarray(H_target_to_source, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
        return REJECT
    src, f_s = _gray_capped(source, max_side)
    tgt, f_t = _gray_capped(target, max_side)
    H_cap = np.diag([f_s, f_s, 1.0]) @ H @ np.diag([1.0 / f_t, 1.0 / f_t, 1.0])
    h_t, w_t = tgt.shape[:2]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpPerspective(src.astype(np.float32), H_cap, (w_t, h_t), flags=flags)
    mask = cv2.warpPerspective(np.ones(src.shape[:2], np.float32), H_cap, (w_t, h_t), flags=flags)
    valid = mask > 0.99
    if valid.mean() < min_overlap:
        return REJECT
    # Compute image gradients
    gx1 = cv2.Sobel(warped, cv2.CV_32F, 1, 0, ksize=3)
    gy1 = cv2.Sobel(warped, cv2.CV_32F, 0, 1, ksize=3)
    gx2 = cv2.Sobel(tgt.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
    gy2 = cv2.Sobel(tgt.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
    eps1 = max(float(np.mean(np.hypot(gx1[valid], gy1[valid]))), 1e-4) * 0.1
    eps2 = max(float(np.mean(np.hypot(gx2[valid], gy2[valid]))), 1e-4) * 0.1
    n1 = np.sqrt(gx1 * gx1 + gy1 * gy1 + eps1 * eps1)
    n2 = np.sqrt(gx2 * gx2 + gy2 * gy2 + eps2 * eps2)
    dot = (gx1 * gx2 + gy1 * gy2) / (n1 * n2)
    return float(np.mean((dot[valid]) ** 2))


def main() -> None:
    am = AmalgaMatchLoader(AM_ROOT)
    # Pre-cache capped grayscale raw & cropped pairs for fast scoring
    raw_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    crop_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    dfs = {bb: pd.read_csv(RES_A3 / f"arm3_{bb}.csv") for bb in BACKBONES}
    ov_ids = set(dfs["ma_roma"][(dfs["ma_roma"]["dataset"] == "amalgamatch") & (dfs["ma_roma"]["treatment"] == "overlay_crop")]["pair_id"])

    print("Caching 187 AmalgaMatch pairs at max_side=512 and max_side=1024 (raw + CLAHE)...", flush=True)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _cap_bundle(img: np.ndarray, max_s: int):
        g, f = _gray_capped(img, max_s)
        u8 = np.clip(np.round(g * 255.0), 0, 255).astype(np.uint8)
        gc = clahe.apply(u8).astype(np.float32) / 255.0
        return g, gc, f

    raw_cache: dict[tuple[int, str], tuple] = {}
    crop_cache: dict[tuple[int, str], tuple] = {}
    for rec in am.records:
        p = am.load_pair(rec)
        for ms in (512, 1024):
            gs, gsc, f_s = _cap_bundle(p.source, ms)
            gt, gtc, f_t = _cap_bundle(p.target, ms)
            raw_cache[(ms, rec.pair_id)] = (gs, gsc, f_s, gt, gtc, f_t)
        if rec.pair_id in ov_ids:
            rule = overlay_rule(analyze(read_gray_u8(rec.source_path)), analyze(read_gray_u8(rec.target_path)))
            sc, tc = crop_overlay(p.source, p.target, rule)
            for ms in (512, 1024):
                gs, gsc, f_s = _cap_bundle(sc, ms)
                gt, gtc, f_t = _cap_bundle(tc, ms)
                crop_cache[(ms, rec.pair_id)] = (gs, gsc, f_s, gt, gtc, f_t, rule.offset_src, rule.offset_tgt)
    print(f"Cached {len(raw_cache)//2} raw and {len(crop_cache)//2} cropped pairs at 512 & 1024 px.", flush=True)

    from cma.metrics import mutual_information

    def _eval_pair(cache_entry, h_str: str, is_crop: bool = False, use_clahe: bool = False) -> tuple[float, float]:
        if not isinstance(h_str, str) or not h_str.strip():
            return -np.inf, -np.inf
        try:
            H = np.asarray(json.loads(h_str), dtype=np.float64).reshape(3, 3)
            if not np.isfinite(H).all() or abs(np.linalg.det(H)) < 1e-12:
                return -np.inf, -np.inf
        except Exception:
            return -np.inf, -np.inf
        if is_crop:
            gs, gsc, f_s, gt, gtc, f_t, off_s, off_t = cache_entry
            Ts = np.array([[1, 0, -off_s[0]], [0, 1, -off_s[1]], [0, 0, 1]], dtype=np.float64)
            Tt = np.array([[1, 0, off_t[0]], [0, 1, off_t[1]], [0, 0, 1]], dtype=np.float64)
            H = Ts @ H @ Tt
        else:
            gs, gsc, f_s, gt, gtc, f_t = cache_entry
        s_cap = gsc if use_clahe else gs
        t_cap = gtc if use_clahe else gt
        H_cap = np.diag([f_s, f_s, 1.0]) @ H @ np.diag([1.0 / f_t, 1.0 / f_t, 1.0])
        h_t, w_t = t_cap.shape[:2]
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        warped = cv2.warpPerspective(s_cap.astype(np.float32), H_cap, (w_t, h_t), flags=flags)
        mask = cv2.warpPerspective(np.ones(s_cap.shape[:2], np.float32), H_cap, (w_t, h_t), flags=flags)
        valid = mask > 0.99
        if valid.mean() < 0.05:
            return -np.inf, -np.inf
        mi = float(mutual_information(warped[valid], t_cap[valid], bins=32))
        gx1 = cv2.Sobel(warped, cv2.CV_32F, 1, 0, ksize=3)
        gy1 = cv2.Sobel(warped, cv2.CV_32F, 0, 1, ksize=3)
        gx2 = cv2.Sobel(t_cap.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy2 = cv2.Sobel(t_cap.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        e1 = max(float(np.mean(np.hypot(gx1[valid], gy1[valid]))), 1e-4) * 0.1
        e2 = max(float(np.mean(np.hypot(gx2[valid], gy2[valid]))), 1e-4) * 0.1
        dot = (gx1 * gx2 + gy1 * gy2) / (np.sqrt(gx1 * gx1 + gy1 * gy1 + e1 * e1) * np.sqrt(gx2 * gx2 + gy2 * gy2 + e2 * e2))
        ngf = float(np.mean((dot[valid]) ** 2))
        return mi, ngf

    out = {}
    for bb in BACKBONES:
        am_df = dfs[bb][dfs[bb]["dataset"] == "amalgamatch"]
        kept = am_df[am_df["treatment"] == "kept"].set_index("pair_id")
        crop = am_df[am_df["treatment"] == "overlay_crop"].set_index("pair_id")
        mit = kept.copy()
        for pid in crop.index:
            if pid in mit.index:
                mit.loc[pid] = crop.loc[pid]
        out[bb] = {}
        for rname, sub in [("raw", kept), ("crop", mit)]:
            y20 = ((sub["status"] == "ok") & (pd.to_numeric(sub["mu_ed"], errors="coerce") <= 20.0)).to_numpy()
            y1p = ((sub["status"] == "ok") & (pd.to_numeric(sub["mu_ed_pct_diag"], errors="coerce") <= 1.0)).to_numpy()
            entry = {}
            for label, ms, cl in (("", 512, False), ("_1024", 1024, False), ("_1024_clahe", 1024, True)):
                mis, ngfs = [], []
                for pid, r in sub.iterrows():
                    if r["status"] != "ok":
                        mis.append(-np.inf)
                        ngfs.append(-np.inf)
                    else:
                        use_c = (rname == "crop") and ((ms, pid) in crop_cache)
                        ce = crop_cache[(ms, pid)] if use_c else raw_cache[(ms, pid)]
                        mi, ngf = _eval_pair(ce, r["H"], is_crop=use_c, use_clahe=cl)
                        mis.append(mi)
                        ngfs.append(ngf)
                mis_a, ngfs_a = np.asarray(mis), np.asarray(ngfs)
                entry[f"mi_auroc_20{label}"] = float(auroc(mis_a, y20))
                entry[f"ngf_auroc_20{label}"] = float(auroc(ngfs_a, y20))
                entry[f"mi_auroc_1pct{label}"] = float(auroc(mis_a, y1p))
                entry[f"ngf_auroc_1pct{label}"] = float(auroc(ngfs_a, y1p))
            out[bb][rname] = entry
            print(
                f"{bb:14s} {rname:4s} | MI512={entry['mi_auroc_20']:.3f} MI1024={entry['mi_auroc_20_1024']:.3f} "
                f"NGF512={entry['ngf_auroc_20']:.3f} NGF1024={entry['ngf_auroc_20_1024']:.3f} "
                f"NGF1024c={entry['ngf_auroc_20_1024_clahe']:.3f}",
                flush=True,
            )

    out_p = ROOT / "results/immi_postwarp_baselines.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_p}")


if __name__ == "__main__":
    main()
