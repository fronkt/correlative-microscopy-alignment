"""Build compact, reproducible `D:\\correlative-microscopy\\arm6_bundle.tar.gz` for Arm 6 GPU run.

Packages:
  1. `real_pairs/` (43 unmodified real microscope pairs across ALL 5 commercial SEM ecosystems):
     - OVERLAPPING real-instrument series (`n = 19`, overlap_status="overlapping"):
         * 8 Zeiss Crossbeam Ni micropillars (pre-/post-deformation, 58-64 px bar)
         * 5 FEI DualBeam cement laser ablation in-situ pairs (raw_a series, 70 px bar, tag 34682)
         * 3 FEI DualBeam C3S beam-damage in-situ pairs (raw1..raw5, 70 px bar, tag 34682)
         * 3 Hitachi S4800 multi-kV same-specimen pairs (5/10/15 kV, transparent overlay)
     - NON-OVERLAPPING negative-pair controls (`n = 24`, overlap_status="non_overlapping"):
         * 6 Zeiss SUPRA distinct fields (81 px bar)
         * 6 TESCAN LYRA3 distinct fields (90 px bar)
         * 3 TESCAN Vega distinct fields (158 px / 17% tall 4-line bar)
         * 3 JEOL Nd-Fe-B transparent distinct fields
         * 3 JEOL JSM-IT500HR battery cathode solid-bar distinct fields (64 px bar)
         * 3 FEI Helios Mg micropillar distinct-grain fields (79 px bar, tag 34682)
  2. `contrast_gt/` (36 exact-GT pairs carrying verbatim real banners across all 5 SEM vendors
     with realistic cross-modal contrast inversion/nonlinear gamma + sensor noise so banners
     genuinely compete against weakened interior contrast with exact ground-truth landmarks):
     - 6 FEI Helios (79 px), 6 Zeiss SUPRA (81 px), 6 TESCAN LYRA3 (90 px),
       6 TESCAN Vega (158 px / 17%), 6 JEOL JSM-IT500HR (64 px), 6 Hitachi S4800 (120 px).
  3. `edge_controls/` (24 bar-free edge-localized microstructure pairs with exact GT landmarks):
     - Real NIST BSE, Manchester EBSD/DIC, and HDPE crack-lip textures localized to a 13% strip
       along one image edge (top/bottom/left/right) with smooth featureless resin/vacuum across
       the remaining 87% of the field, warped by exact non-identity homographies to directly
       measure false-rejection rates of `f_border > 0.50` on coatings/cross-sections/free edges.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cma.overlay import read_gray_u8  # noqa: E402

HOLD_V4 = Path(r"C:\Users\frank\Documents\materials-bench\vendor_holdout")
HOLD_V5 = Path(r"C:\Users\frank\Documents\materials-bench\vendor_holdout_v5")
MATBENCH = Path(r"C:\Users\frank\Documents\materials-bench")
STAGE = Path(r"D:\correlative-microscopy\arm6_stage")
TAR_OUT = Path(r"D:\correlative-microscopy\arm6_bundle.tar.gz")
SHA_OUT = Path(r"D:\correlative-microscopy\arm6_bundle.tar.sha256")


def _save_png(arr: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    assert ok, f"imencode failed for {dest}"
    dest.write_bytes(buf.tobytes())


def _warp_crossmodal_with_banner(
    img_interior: np.ndarray,
    banner_src: np.ndarray,
    banner_tgt: np.ndarray,
    dx: float,
    dy: float,
    scale: float,
    rot_deg: float,
    contrast_mode: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate exact-GT pair with realistic cross-modal contrast shift + verbatim real vendor banners."""
    H, W = img_interior.shape[:2]
    cx, cy = W / 2.0, H / 2.0
    th = np.deg2rad(rot_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64) * scale
    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = R
    A[:2, 2] = np.array([cx + dx, cy + dy]) - R @ np.array([cx, cy])
    A_inv = np.linalg.inv(A)

    tgt_int = cv2.warpPerspective(
        img_interior, A_inv, (W, H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    )
    tf = np.clip(tgt_int.astype(np.float32) / 255.0, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    if contrast_mode == "invert_gamma":
        # Simulates SE <-> BSE or bright-field <-> dark-field contrast reversal + sensor noise
        tf = 1.0 - np.power(tf, 0.85)
        tf = np.clip(tf * 0.78 + 0.12 + rng.normal(0.0, 0.055, size=tf.shape), 0.0, 1.0)
    elif contrast_mode == "blur_gamma":
        # Simulates lower-resolution EBSD BC / optical contrast + nonlinear gamma + noise
        tf = cv2.GaussianBlur(tf, (0, 0), sigmaX=1.8)
        tf = np.power(np.clip(tf, 0.0, 1.0), 1.65)
        tf = np.clip(tf * 0.72 + 0.15 + rng.normal(0.0, 0.06, size=tf.shape), 0.0, 1.0)
    else:
        # Local edge-attenuated contrast shift
        tf = np.abs(tf - 0.5) * 1.6
        tf = np.clip(tf + rng.normal(0.0, 0.05, size=tf.shape), 0.0, 1.0)
    tgt_u8 = np.round(tf * 255.0).astype(np.uint8)

    def _fit_bar(b: np.ndarray, width: int) -> np.ndarray:
        if b.shape[1] == width:
            return b.copy()
        return cv2.resize(b, (width, b.shape[0]), interpolation=cv2.INTER_AREA if width < b.shape[1] else cv2.INTER_LINEAR)

    bs = _fit_bar(banner_src, W)
    bt = _fit_bar(banner_tgt, W)
    src_full = np.vstack([img_interior, bs])
    tgt_full = np.vstack([tgt_u8, bt])

    xs = np.linspace(0.20 * W, 0.80 * W, 5)
    ys = np.linspace(0.20 * H, 0.80 * H, 5)
    gx, gy = np.meshgrid(xs, ys)
    tgt_xy = np.column_stack([gx.ravel(), gy.ravel()])
    ones = np.ones((len(tgt_xy), 1))
    src_xy = (np.hstack([tgt_xy, ones]) @ A.T)[:, :2]
    return src_full, tgt_full, src_xy, tgt_xy


def _make_edge_feature_pair(
    base_u8: np.ndarray,
    edge_side: str,
    band_frac: float,
    dx: float,
    dy: float,
    rot_deg: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a realistic bar-free coating/free-edge/cross-section micrograph pair.

    Informative specimen microstructure resides in a `band_frac` strip along `edge_side`;
    the remainder represents smooth uniform mounting resin / vacuum (flat intensity + mild sensor noise).
    """
    H, W = base_u8.shape[:2]
    # Resize to 1024-wide standard SEM aspect
    if max(H, W) > 1024:
        sc = 1024.0 / max(H, W)
        base_u8 = cv2.resize(base_u8, (int(round(W * sc)), int(round(H * sc))), interpolation=cv2.INTER_AREA)
        H, W = base_u8.shape[:2]
    rng = np.random.default_rng(seed)

    # Smooth resin/vacuum mask = 1 inside edge microstructure band, 0 inside mounting resin/vacuum
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    bw = band_frac * (H if edge_side in ("top", "bottom") else W)
    feather = 12.0
    if edge_side == "bottom":
        dist = (H - 1) - yy
    elif edge_side == "top":
        dist = yy
    elif edge_side == "left":
        dist = xx
    else:
        dist = (W - 1) - xx
    # Slight wavy specimen interface (realistic coating/cross-section boundary!)
    coord = xx if edge_side in ("top", "bottom") else yy
    wave = 0.015 * min(H, W) * np.sin(2.0 * np.pi * coord / max(W, H) * 3.0 + seed)
    mask = np.clip((bw + wave - dist) / feather + 0.5, 0.0, 1.0)

    resin_val = float(np.clip(np.median(base_u8) * 0.35, 25, 70))
    resin_s = np.clip(resin_val + rng.normal(0.0, 2.5, size=(H, W)), 0, 255)
    src_f = mask * base_u8.astype(np.float32) + (1.0 - mask) * resin_s
    src_u8 = np.clip(np.round(src_f), 0, 255).astype(np.uint8)

    # Known non-identity shift along the edge + small transverse shift & rotation (keeps edge band visible!)
    cx, cy = W / 2.0, H / 2.0
    th = np.deg2rad(rot_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = R
    A[:2, 2] = np.array([cx + dx, cy + dy]) - R @ np.array([cx, cy])
    A_inv = np.linalg.inv(A)

    tgt_base = cv2.warpPerspective(base_u8, A_inv, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    tgt_mask = cv2.warpPerspective(mask, A_inv, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    resin_t = np.clip(resin_val + rng.normal(0.0, 2.5, size=(H, W)), 0, 255)
    # Mild detector brightness/noise change on target
    tgt_f = tgt_mask * np.clip(tgt_base.astype(np.float32) * 0.92 + 8.0, 0, 255) + (1.0 - tgt_mask) * resin_t
    tgt_u8 = np.clip(np.round(tgt_f), 0, 255).astype(np.uint8)

    # Landmarks strictly inside the overlapping textured edge band!
    if edge_side == "bottom":
        xs = np.linspace(0.20 * W, 0.80 * W, 6)
        ys = np.linspace(H - 0.85 * bw, H - 0.15 * bw, 3)
    elif edge_side == "top":
        xs = np.linspace(0.20 * W, 0.80 * W, 6)
        ys = np.linspace(0.15 * bw, 0.85 * bw, 3)
    elif edge_side == "left":
        xs = np.linspace(0.15 * bw, 0.85 * bw, 3)
        ys = np.linspace(0.20 * H, 0.80 * H, 6)
    else:
        xs = np.linspace(W - 0.85 * bw, W - 0.15 * bw, 3)
        ys = np.linspace(0.20 * H, 0.80 * H, 6)
    gx, gy = np.meshgrid(xs, ys)
    tgt_xy = np.column_stack([gx.ravel(), gy.ravel()])
    ones = np.ones((len(tgt_xy), 1))
    src_xy = (np.hstack([tgt_xy, ones]) @ A.T)[:, :2]
    return src_u8, tgt_u8, src_xy, tgt_xy


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    root_dir = STAGE / "arm6_data"
    root_dir.mkdir(parents=True)

    # Load source archives
    z_supra = sorted((HOLD_V4 / "zeiss_10214401").rglob("*.tif"))
    t_lyra = sorted((HOLD_V4 / "tescan_zeiss_7953246").rglob("*.png"))
    t_vega = [p for p in sorted((HOLD_V4 / "tescan_22704383").rglob("*.tif")) if p.name.lower().startswith("fig 1 ") and p.name.lower()[6] in "abcde"]
    j_ndfeb = [p for p in sorted((HOLD_V4 / "jeol_3753084").rglob("*.tif")) if "NdFeB etched" in p.name]
    j_cath = sorted(p for p in (HOLD_V5 / "fei_cathode_16934234").glob("*.tif*") if not p.name.startswith("._"))
    h_multi = HOLD_V4 / "hitachi_4952210"
    h_solid = HOLD_V4 / "hitachi_21722972" / "NiP_asdeposit_pillar_q012.tif"
    fei_mg = sorted((HOLD_V5 / "fei_helios_mg_20342808").glob("*.tif*"))
    fei_cem = sorted((HOLD_V5 / "fei_insitu_cement_5679545").glob("*.tif*"))
    fei_c3s = sorted((HOLD_V5 / "fei_insitu_c3s_5215574").glob("*_raw*.tif*"))

    # =========================================================================
    # 1. Real Unmodified Pairs (19 overlapping + 24 non-overlapping = 43 pairs)
    # =========================================================================
    rp_meta = []

    def add_rp(pid: str, vendor: str, overlap: str, pair_kind: str, p_s: Path, p_t: Path, gt_bh_s: int, gt_bh_t: int):
        s_u8 = read_gray_u8(p_s)
        t_u8 = read_gray_u8(p_t)
        sp, tp = f"real_pairs/{pid}_src.png", f"real_pairs/{pid}_tgt.png"
        _save_png(s_u8, root_dir / sp)
        _save_png(t_u8, root_dir / tp)
        rp_meta.append(dict(
            pair_id=pid, vendor=vendor, overlap_status=overlap, pair_kind=pair_kind,
            src_rel=sp, tgt_rel=tp, h_s=int(s_u8.shape[0]), w_s=int(s_u8.shape[1]),
            h_t=int(t_u8.shape[0]), w_t=int(t_u8.shape[1]),
            gt_bar_h_src=gt_bh_s, gt_bar_h_tgt=gt_bh_t,
            orig_src=p_s.name, orig_tgt=p_t.name,
        ))

    # --- OVERLAPPING (19 pairs) ---
    ni_dir = HOLD_V4 / "paired_ni_17725223"
    for k in range(1, 9):
        add_rp(f"ov_zeiss_ni_P{k}", "Zeiss_Crossbeam", "overlapping", "same_pillar_deformed",
               ni_dir / f"1µm-300C-P{k}-undeformed.tif", ni_dir / f"1µm-300C-P{k}-deformed.tif", 64, 58)
    for k, (ia, ib) in enumerate([(0, 2), (1, 3), (3, 5), (5, 7), (7, 9)], 1):
        add_rp(f"ov_fei_cement_{k}", "FEI_DualBeam_Cement", "overlapping", "insitu_laser_ablation",
               fei_cem[ia], fei_cem[ib], 70, 70)
    for k, (ia, ib) in enumerate([(0, 2), (1, 3), (2, 4)], 1):
        add_rp(f"ov_fei_c3s_{k}", "FEI_DualBeam_C3S", "overlapping", "insitu_beam_damage",
               fei_c3s[ia], fei_c3s[ib], 70, 70)
    for pid, fa, fb in [("ov_hitachi_5_10kV", "5kV.JPG", "10kV.JPG"), ("ov_hitachi_10_15kV", "10kV.JPG", "15kV.JPG"), ("ov_hitachi_5_15kV", "5kV.JPG", "15kV.JPG")]:
        add_rp(pid, "Hitachi_S4800_Transp", "overlapping", "same_specimen_multi_kV", h_multi / fa, h_multi / fb, 52, 52)

    # --- NON-OVERLAPPING NEGATIVE-PAIR CONTROLS (24 pairs) ---
    for k, (ia, ib) in enumerate([(0, 3), (1, 4), (6, 9), (12, 15), (18, 21), (24, 27)], 1):
        add_rp(f"neg_zeiss_supra_{k}", "Zeiss_SUPRA", "non_overlapping", "distinct_fields", z_supra[ia], z_supra[ib], 81, 81)
    albro = sorted([p for p in t_lyra if "albro" in str(p)])
    ampco = sorted([p for p in t_lyra if "ampco" in str(p)])
    for k, (ia, ib) in enumerate([(0, 1), (2, 3), (4, 5)], 1):
        add_rp(f"neg_tescan_lyra_albro_{k}", "TESCAN_LYRA3", "non_overlapping", "distinct_fields", albro[ia], albro[ib], 90, 90)
        add_rp(f"neg_tescan_lyra_ampco_{k}", "TESCAN_LYRA3", "non_overlapping", "distinct_fields", ampco[ia], ampco[ib], 90, 90)
    for k, (ia, ib) in enumerate([(0, 1), (1, 2), (3, 4)], 1):
        add_rp(f"neg_tescan_vega_{k}", "TESCAN_Vega_17pct", "non_overlapping", "distinct_fields", t_vega[ia], t_vega[ib], 158, 158)
    for k, (ia, ib) in enumerate([(0, 3), (4, 7), (8, 11)], 1):
        add_rp(f"neg_jeol_transp_{k}", "JEOL_Transparent", "non_overlapping", "distinct_fields", j_ndfeb[ia], j_ndfeb[ib], 48, 48)
    for k, (ia, ib) in enumerate([(0, 2), (1, 3), (4, 6)], 1):
        add_rp(f"neg_jeol_cathode_{k}", "JEOL_JSM_Solid", "non_overlapping", "distinct_fields", j_cath[ia], j_cath[ib], 64, 64)
    for k, (ia, ib) in enumerate([(0, 5), (1, 6), (2, 7)], 1):
        add_rp(f"neg_fei_helios_mg_{k}", "FEI_Helios_Mg", "non_overlapping", "distinct_fields", fei_mg[ia], fei_mg[ib], 79, 79)

    (root_dir / "real_pairs.json").write_text(json.dumps(rp_meta, indent=2), encoding="utf-8")
    print(f"Packed {len(rp_meta)} real pairs (19 overlapping + 24 non-overlapping).", flush=True)

    # =========================================================================
    # 2. Cross-Modal Contrast-Perturbed Real-Banner GT Pairs (36 pairs, 6 styles)
    # =========================================================================
    gt_meta = []
    perturbs = [
        (100.0, 60.0, 0.86, 3.5, "invert_gamma"),
        (-115.0, 70.0, 0.84, -4.5, "blur_gamma"),
        (85.0, -75.0, 1.16, 3.0, "invert_gamma"),
        (-90.0, -65.0, 0.88, -3.5, "edge_abs"),
        (120.0, 50.0, 0.82, 5.0, "invert_gamma"),
        (-105.0, 80.0, 1.18, -3.0, "blur_gamma"),
    ]

    def add_cgt(pid: str, vendor: str, interior: np.ndarray, bs: np.ndarray, bt: np.ndarray, idx: int):
        dx, dy, sc, rot, cmode = perturbs[idx % len(perturbs)]
        s_full, t_full, s_xy, t_xy = _warp_crossmodal_with_banner(interior, bs, bt, dx, dy, sc, rot, cmode, seed=1000 + idx * 37 + len(pid))
        sp, tp, gp = f"contrast_gt/{pid}_src.png", f"contrast_gt/{pid}_tgt.png", f"contrast_gt/{pid}_gt.csv"
        _save_png(s_full, root_dir / sp)
        _save_png(t_full, root_dir / tp)
        pd.DataFrame({"src_x": s_xy[:, 0], "src_y": s_xy[:, 1], "tgt_x": t_xy[:, 0], "tgt_y": t_xy[:, 1]}).to_csv(root_dir / gp, index=False)
        gt_meta.append(dict(
            pair_id=pid, vendor=vendor, contrast_mode=cmode,
            src_rel=sp, tgt_rel=tp, gt_rel=gp,
            h_s=int(s_full.shape[0]), w_s=int(s_full.shape[1]),
            h_t=int(t_full.shape[0]), w_t=int(t_full.shape[1]),
            bar_h_src=int(bs.shape[0]), bar_h_tgt=int(bt.shape[0]),
        ))

    # 6 per vendor ecosystem across all 5 SEM vendors (including 17% TESCAN Vega!)
    for k in range(6):
        ia, ib = read_gray_u8(fei_mg[k * 2]), read_gray_u8(fei_mg[k * 2 + 1])
        add_cgt(f"cgt_fei_helios_{k+1}", "FEI_Helios", ia[:-79, :], ia[-79:, :], ib[-79:, :], k)

        ia, ib = read_gray_u8(z_supra[k * 4]), read_gray_u8(z_supra[k * 4 + 2])
        add_cgt(f"cgt_zeiss_supra_{k+1}", "Zeiss_SUPRA", ia[:-81, :], ia[-81:, :], ib[-81:, :], k)

        ia, ib = read_gray_u8(t_lyra[k]), read_gray_u8(t_lyra[(k + 5) % len(t_lyra)])
        add_cgt(f"cgt_tescan_lyra3_{k+1}", "TESCAN_LYRA3", ia[:-90, :], ia[-90:, :], ib[-90:, :], k)

        ia, ib = read_gray_u8(t_vega[k % len(t_vega)]), read_gray_u8(t_vega[(k + 1) % len(t_vega)])
        add_cgt(f"cgt_tescan_vega_{k+1}", "TESCAN_Vega_17pct", ia[:-158, :], ia[-158:, :], ib[-158:, :], k)

        ia, ib = read_gray_u8(j_cath[k * 2]), read_gray_u8(j_cath[(k * 2 + 1) % len(j_cath)])
        add_cgt(f"cgt_jeol_solid_{k+1}", "JEOL_JSM_Solid", ia[:-64, :], ia[-64:, :], ib[-64:, :], k)

    # 6 Hitachi S4800 solid 120px bar paired with 6 clean real SEM/BSE micrographs
    b_hita = read_gray_u8(h_solid)[-120:, :]
    clean_jeol_dir = HOLD_V4 / "jeol_19290357"
    clean_j = sorted(clean_jeol_dir.glob("LA12_electron_image_*.png"))[:6]
    for k, cp in enumerate(clean_j):
        ia = read_gray_u8(cp)
        add_cgt(f"cgt_hitachi_solid_{k+1}", "Hitachi_Solid", ia, b_hita, b_hita, k)

    (root_dir / "contrast_gt.json").write_text(json.dumps(gt_meta, indent=2), encoding="utf-8")
    print(f"Packed {len(gt_meta)} cross-modal contrast-perturbed real-banner GT pairs.", flush=True)

    # =========================================================================
    # 3. Edge-Localized Microstructure Controls (24 bar-free pairs, S16)
    # =========================================================================
    edge_meta = []
    # Draw clean high-texture materials images from NIST BSE, Manchester, and HDPE crack surfaces
    man = pd.read_csv(MATBENCH / "manifest.csv")
    clean_pool = []
    for sp in man["source_path"].drop_duplicates():
        p = Path(sp)
        if p.exists() and len(clean_pool) < 18:
            clean_pool.append(p)
    # Add 6 HDPE crack micrographs (cropped free of bottom Zeiss bar!)
    hdpe_tifs = sorted((HOLD_V5 / "fei_hdpe_10624669").glob("*.tif*"))[:6]
    sides = ("bottom", "top", "left", "right")
    for k, src_p in enumerate(clean_pool + hdpe_tifs):
        im = read_gray_u8(src_p)
        if "fei_hdpe_10624669" in str(src_p):
            im = im[:-76, :]  # strip bottom Zeiss bar cleanly so pair is 100% bar-free!
        side = sides[k % 4]
        dx = 35.0 if side in ("top", "bottom") else 6.0
        dy = 6.0 if side in ("top", "bottom") else 35.0
        if k % 2 == 1:
            dx, dy = -dx, -dy
        rot = 1.5 if (k % 3 == 0) else (-1.5 if k % 3 == 1 else 0.0)
        s_u8, t_u8, s_xy, t_xy = _make_edge_feature_pair(im, side, band_frac=0.11, dx=dx, dy=dy, rot_deg=rot, seed=5000 + k)
        pid = f"edge_{side}_{k+1:02d}"
        sp, tp, gp = f"edge_controls/{pid}_src.png", f"edge_controls/{pid}_tgt.png", f"edge_controls/{pid}_gt.csv"
        _save_png(s_u8, root_dir / sp)
        _save_png(t_u8, root_dir / tp)
        pd.DataFrame({"src_x": s_xy[:, 0], "src_y": s_xy[:, 1], "tgt_x": t_xy[:, 0], "tgt_y": t_xy[:, 1]}).to_csv(root_dir / gp, index=False)
        edge_meta.append(dict(
            pair_id=pid, edge_side=side, band_frac=0.11, src_orig=src_p.name,
            src_rel=sp, tgt_rel=tp, gt_rel=gp,
            h_s=int(s_u8.shape[0]), w_s=int(s_u8.shape[1]),
            h_t=int(t_u8.shape[0]), w_t=int(t_u8.shape[1]),
        ))

    (root_dir / "edge_controls.json").write_text(json.dumps(edge_meta, indent=2), encoding="utf-8")
    print(f"Packed {len(edge_meta)} bar-free edge-localized microstructure control pairs.", flush=True)

    # Archive & sha256
    TAR_OUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_OUT, "w:gz") as tf:
        tf.add(root_dir, arcname="arm6_data")
    h = hashlib.sha256(TAR_OUT.read_bytes()).hexdigest()
    SHA_OUT.write_text(h + "\n", encoding="utf-8")
    print(f"Wrote {TAR_OUT} ({TAR_OUT.stat().st_size / 1e6:.1f} MB) sha256={h}")


if __name__ == "__main__":
    main()
