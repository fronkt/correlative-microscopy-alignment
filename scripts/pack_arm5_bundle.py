"""Build compact, reproducible `D:\\correlative-microscopy\\arm5_bundle.tar.gz` for Arm 5 GPU run.

Packages:
  1. `real_pairs/`: 29 genuine unmodified real non-Velox microscope pairs across 4 vendors
     (Zeiss Crossbeam Ni pillars, Zeiss SUPRA, TESCAN LYRA3, TESCAN Vega, Hitachi S4800, JEOL).
  2. `real_bar_gt/`: 32 exact-GT pairs using genuine microstructure + exact unmodified real
     vendor banner bytes across 4 non-Velox vendors (Zeiss SUPRA, Zeiss Gemini360, TESCAN LYRA3,
     JEOL solid-black, Hitachi S4800 solid-black).
  3. `real_banners/`: 4 verbatim real vendor banner strips (Zeiss SUPRA 81px src/tgt, TESCAN
     LYRA3 90px src/tgt) for Arm 5C fixed-pixel-height, single-sided, and mismatched-vendor tests.
  4. `nist_om/`: All 40 NIST optical-to-BSE pairs (20 IN718-BSE1-vs-OM + 20 IN718-BSE2-vs-OM)
     plus `handcheck_clicks.csv` for independent manual-landmark scoring.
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

HOLD = Path(r"C:\Users\frank\Documents\materials-bench\vendor_holdout")
MATBENCH = Path(r"C:\Users\frank\Documents\materials-bench")
STAGE = Path(r"D:\correlative-microscopy\arm5_stage")
TAR_OUT = Path(r"D:\correlative-microscopy\arm5_bundle.tar.gz")


def _save_png(arr: np.ndarray, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", arr)
    assert ok, f"imencode failed for {dest}"
    dest.write_bytes(buf.tobytes())


def _read_u8_raw(path: Path) -> np.ndarray:
    return read_gray_u8(path)


def _crop_and_warp_with_banner(
    img_interior: np.ndarray,
    banner_src: np.ndarray,
    banner_tgt: np.ndarray,
    dx: float,
    dy: float,
    scale: float,
    rot_deg: float,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate (src_with_bar, tgt_with_bar, src_gt_xy, tgt_gt_xy) with exact known GT homography.

    Both src and tgt interiors have exact same (hi, wi) before appending their real vendor banners,
    so the true transform is strictly non-identity (shift dx, dy + zoom + slight rotation) and
    mild gamma/contrast shift simulates multi-detector / cross-condition acquisition.
    """
    H, W = img_interior.shape[:2]
    # Keep full interior as source; extract transformed target view of identical interior size (H, W)
    # Mapping M: tgt_xy -> src_xy:
    #   src = center + scale * R(rot) * (tgt - center) + (dx, dy)
    cx, cy = W / 2.0, H / 2.0
    th = np.deg2rad(rot_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, -s], [s, c]], dtype=np.float64) * scale
    A = np.eye(3, dtype=np.float64)
    A[:2, :2] = R
    t = np.array([cx + dx, cy + dy]) - R @ np.array([cx, cy])
    A[:2, 2] = t  # tgt -> src
    A_inv = np.linalg.inv(A)  # src -> tgt

    tgt_int = cv2.warpPerspective(
        img_interior, A_inv, (W, H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101,
    )
    # Apply mild nonlinear detector contrast/gamma change + tiny Gaussian sensor noise to target
    tf = np.clip(tgt_int.astype(np.float32) / 255.0, 0.0, 1.0)
    tf = np.power(tf, gamma)
    rng = np.random.default_rng(int(abs(dx * 100 + dy * 10 + rot_deg * 3)))
    tf = np.clip(tf + rng.normal(0.0, 0.015, size=tf.shape), 0.0, 1.0)
    tgt_int_u8 = np.round(tf * 255.0).astype(np.uint8)

    # Resize banners horizontally ONLY if width differs (preserves exact native banner height!)
    def _fit_bar(b: np.ndarray, width: int) -> np.ndarray:
        if b.shape[1] == width:
            return b.copy()
        return cv2.resize(b, (width, b.shape[0]), interpolation=cv2.INTER_AREA if width < b.shape[1] else cv2.INTER_LINEAR)

    bs = _fit_bar(banner_src, W)
    bt = _fit_bar(banner_tgt, W)
    src_full = np.vstack([img_interior, bs])
    tgt_full = np.vstack([tgt_int_u8, bt])

    # 5x5 GT grid strictly inside the valid overlap interior (20%..80% of target interior)
    xs = np.linspace(0.20 * W, 0.80 * W, 5)
    ys = np.linspace(0.20 * H, 0.80 * H, 5)
    gx, gy = np.meshgrid(xs, ys)
    tgt_xy = np.column_stack([gx.ravel(), gy.ravel()])
    ones = np.ones((len(tgt_xy), 1))
    src_xy = (np.hstack([tgt_xy, ones]) @ A.T)[:, :2]
    return src_full, tgt_full, src_xy, tgt_xy


def main() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    root_dir = STAGE / "arm5_data"
    root_dir.mkdir(parents=True)

    # =========================================================================
    # 1. Verbatim real vendor banners (Arm 5C)
    # =========================================================================
    z_tifs = sorted((HOLD / "zeiss_10214401").rglob("*.tif"))
    z_g_tifs = sorted((HOLD / "databar_24064689").rglob("*.tif"))
    t_pngs = sorted((HOLD / "tescan_zeiss_7953246").rglob("*.png"))
    v_tifs = [p for p in sorted((HOLD / "tescan_22704383").rglob("*.tif")) if p.name.lower().startswith("fig 1 ") and p.name.lower()[6] in "abcde"]
    j_solid = HOLD / "jeol_3753084" / "01 SEM images" / "01 SEM images" / ". NdFeB unetched.bmp"
    h_solid = HOLD / "hitachi_21722972" / "NiP_asdeposit_pillar_q012.tif"

    b_zeiss_src = _read_u8_raw(z_tifs[0])[-81:, :]     # 250x
    b_zeiss_tgt = _read_u8_raw(z_tifs[3])[-81:, :]     # 5.00 KX (differing mag/scale/filename!)
    b_tesc_src = _read_u8_raw(t_pngs[0])[-90:, :]      # WD 9.00 mm
    b_tesc_tgt = _read_u8_raw(t_pngs[1])[-90:, :]      # WD 8.98 mm
    b_jeol = _read_u8_raw(j_solid)[-64:, :]
    b_hita = _read_u8_raw(h_solid)[-120:, :]

    bdir = root_dir / "real_banners"
    _save_png(b_zeiss_src, bdir / "zeiss_supra_src.png")
    _save_png(b_zeiss_tgt, bdir / "zeiss_supra_tgt.png")
    _save_png(b_tesc_src, bdir / "tescan_lyra3_src.png")
    _save_png(b_tesc_tgt, bdir / "tescan_lyra3_tgt.png")
    _save_png(b_jeol, bdir / "jeol_solid_64.png")
    _save_png(b_hita, bdir / "hitachi_solid_120.png")

    # =========================================================================
    # 2. Cohort 5B-RealPairs: 29 genuine unmodified real non-Velox pairs
    # =========================================================================
    rp_meta = []
    rp_dir = root_dir / "real_pairs"

    def add_real_pair(pid: str, vendor: str, pair_kind: str, p_src: Path, p_tgt: Path, bar_type: str):
        s_img = _read_u8_raw(p_src)
        t_img = _read_u8_raw(p_tgt)
        sp = f"real_pairs/{pid}_src.png"
        tp = f"real_pairs/{pid}_tgt.png"
        _save_png(s_img, root_dir / sp)
        _save_png(t_img, root_dir / tp)
        rp_meta.append(dict(
            pair_id=pid, vendor=vendor, pair_kind=pair_kind, bar_type=bar_type,
            src_rel=sp, tgt_rel=tp, h_s=int(s_img.shape[0]), w_s=int(s_img.shape[1]),
            h_t=int(t_img.shape[0]), w_t=int(t_img.shape[1]),
            orig_src=p_src.name, orig_tgt=p_tgt.name,
        ))

    # 8 real Zeiss Crossbeam/SESI pre-/post-deformation Ni micropillars (P1..P8)
    ni_dir = HOLD / "paired_ni_17725223"
    for k in range(1, 9):
        ps = ni_dir / f"1µm-300C-P{k}-undeformed.tif"
        pt = ni_dir / f"1µm-300C-P{k}-deformed.tif"
        add_real_pair(f"real_zeiss_ni_P{k}", "Zeiss_Crossbeam", "same_pillar_deformed", ps, pt, "opaque_diff_height")

    # 6 real Zeiss SUPRA distinct-field pairs (differing mag/scale/filename)
    for k, (ia, ib) in enumerate([(0, 3), (1, 4), (6, 9), (12, 15), (18, 21), (24, 27)], 1):
        add_real_pair(f"real_zeiss_supra_{k}", "Zeiss_SUPRA", "distinct_fields", z_tifs[ia], z_tifs[ib], "opaque_diff_text")

    # 6 real TESCAN LYRA3 distinct-field BSE pairs (3 albro + 3 ampco)
    albro = sorted([p for p in t_pngs if "albro" in str(p)])
    ampco = sorted([p for p in t_pngs if "ampco" in str(p)])
    for k, (ia, ib) in enumerate([(0, 1), (2, 3), (4, 5)], 1):
        add_real_pair(f"real_tescan_lyra3_albro_{k}", "TESCAN_LYRA3", "distinct_fields", albro[ia], albro[ib], "opaque_3line")
    for k, (ia, ib) in enumerate([(0, 1), (2, 3), (4, 5)], 1):
        add_real_pair(f"real_tescan_lyra3_ampco_{k}", "TESCAN_LYRA3", "distinct_fields", ampco[ia], ampco[ib], "opaque_3line")

    # 3 real TESCAN Vega distinct-field pairs (4-line 158px bar)
    for k, (ia, ib) in enumerate([(0, 1), (1, 2), (3, 4)], 1):
        add_real_pair(f"real_tescan_vega_{k}", "TESCAN_Vega", "distinct_fields", v_tifs[ia], v_tifs[ib], "opaque_4line_tall")

    # 3 real Hitachi S4800 multi-kV same-specimen pairs (5/10/15 kV, transparent text)
    hdir = HOLD / "hitachi_4952210"
    for pid, fa, fb in [("real_hitachi_5_10kV", "5kV.JPG", "10kV.JPG"), ("real_hitachi_10_15kV", "10kV.JPG", "15kV.JPG"), ("real_hitachi_5_15kV", "5kV.JPG", "15kV.JPG")]:
        add_real_pair(pid, "Hitachi_S4800", "same_specimen_multi_kV", hdir / fa, hdir / fb, "transparent_text")

    # 3 real JEOL distinct-field etched Nd-Fe-B BSE pairs (transparent white 20kV 10um x2,000)
    j_tifs = [p for p in sorted((HOLD / "jeol_3753084").rglob("*.tif")) if "NdFeB etched" in p.name]
    for k, (ia, ib) in enumerate([(0, 3), (4, 7), (8, 11)], 1):
        add_real_pair(f"real_jeol_ndfeb_{k}", "JEOL_Transparent", "distinct_fields", j_tifs[ia], j_tifs[ib], "transparent_text")

    (root_dir / "real_pairs.json").write_text(json.dumps(rp_meta, indent=2), encoding="utf-8")
    print(f"Packed {len(rp_meta)} genuine real non-Velox pairs.", flush=True)

    # =========================================================================
    # 3. Cohort 5B-RealBarGT: 32 exact-GT pairs with verbatim real vendor banners
    # =========================================================================
    gt_meta = []
    # Pre-specified non-identity geometric perturbations (displacements 75..150 px, scale 0.85..1.18, small rot, gamma)
    perturbs = [
        (95.0, 55.0, 0.88, 3.0, 1.35),
        (-110.0, 65.0, 0.85, -4.0, 0.72),
        (80.0, -70.0, 1.15, 2.5, 1.40),
        (-85.0, -60.0, 0.90, -3.5, 0.70),
        (120.0, 45.0, 0.84, 5.0, 1.30),
        (-95.0, 80.0, 1.18, -2.5, 0.75),
        (105.0, -50.0, 0.86, 4.0, 1.45),
        (-125.0, -40.0, 0.88, -5.0, 0.68),
    ]

    def add_gt_pair(pid: str, vendor: str, interior: np.ndarray, b_src: np.ndarray, b_tgt: np.ndarray, pt_idx: int):
        dx, dy, sc, rot, gam = perturbs[pt_idx % len(perturbs)]
        s_full, t_full, s_xy, t_xy = _crop_and_warp_with_banner(interior, b_src, b_tgt, dx, dy, sc, rot, gam)
        sp = f"real_bar_gt/{pid}_src.png"
        tp = f"real_bar_gt/{pid}_tgt.png"
        gp = f"real_bar_gt/{pid}_gt.csv"
        _save_png(s_full, root_dir / sp)
        _save_png(t_full, root_dir / tp)
        pd.DataFrame({"src_x": s_xy[:, 0], "src_y": s_xy[:, 1], "tgt_x": t_xy[:, 0], "tgt_y": t_xy[:, 1]}).to_csv(root_dir / gp, index=False)
        gt_meta.append(dict(
            pair_id=pid, vendor=vendor, src_rel=sp, tgt_rel=tp, gt_rel=gp,
            h_s=int(s_full.shape[0]), w_s=int(s_full.shape[1]),
            h_t=int(t_full.shape[0]), w_t=int(t_full.shape[1]),
            bar_h_src=int(b_src.shape[0]), bar_h_tgt=int(b_tgt.shape[0]),
        ))

    # 8 Zeiss SUPRA (real differing banners from pairs of Zeiss SUPRA micrographs)
    for k in range(8):
        im_a = _read_u8_raw(z_tifs[k * 3])
        im_b = _read_u8_raw(z_tifs[k * 3 + 2])
        add_gt_pair(f"gt_zeiss_supra_{k+1}", "Zeiss_SUPRA", im_a[:-81, :], im_a[-81:, :], im_b[-81:, :], k)

    # 8 Zeiss GeminiSEM 360 (real differing banners)
    for k in range(8):
        im_a = _read_u8_raw(z_g_tifs[k * 4])
        im_b = _read_u8_raw(z_g_tifs[k * 4 + 2])
        add_gt_pair(f"gt_zeiss_gemini_{k+1}", "Zeiss_Gemini360", im_a[:-76, :], im_a[-76:, :], im_b[-76:, :], k)

    # 8 TESCAN LYRA3 (real differing banners from distinct micrographs)
    for k in range(8):
        im_a = _read_u8_raw(t_pngs[k])
        im_b = _read_u8_raw(t_pngs[(k + 5) % len(t_pngs)])
        add_gt_pair(f"gt_tescan_lyra3_{k+1}", "TESCAN_LYRA3", im_a[:-90, :], im_a[-90:, :], im_b[-90:, :], k)

    # 4 JEOL solid black bar (using 4 clean real JEOL BSE micrographs + real 64px JEOL solid bar)
    clean_jeol_names = [
        "20170324 NdFeB unetched BEI fig1.tif",
        "20170324 NdFeB unetched BEI fig5.tif",
        "20170330 etched 180s BEI fig10.tif",
        "20170330 etched 180s BEI fig11.tif",
    ]
    clean_jeols = [next((HOLD / "jeol_3753084").rglob(nm)) for nm in clean_jeol_names]
    for k, jp in enumerate(clean_jeols):
        im_j = _read_u8_raw(jp)
        add_gt_pair(f"gt_jeol_solid_{k+1}", "JEOL_SolidBar", im_j, b_jeol, b_jeol, k)

    # 4 Hitachi S4800 solid black bar (using 4 distinct clean real JEOL/Hitachi SEM interiors + real 120px Hitachi bar)
    h_int = _read_u8_raw(h_solid)[:-120, :]
    # Crop 4 distinct 1280x960 regions (or full + 3 Hitachi/JEOL interiors)
    h_interiors = [
        cv2.resize(h_int, (1280, 900), interpolation=cv2.INTER_AREA),
        _read_u8_raw(HOLD / "jeol_19290357" / "LA12_electron_image_1.png"),
        _read_u8_raw(HOLD / "jeol_19290357" / "LA12_electron_image_2.png"),
        _read_u8_raw(HOLD / "jeol_19290357" / "LA12_electron_image_3.png"),
    ]
    for k, hi_im in enumerate(h_interiors):
        add_gt_pair(f"gt_hitachi_solid_{k+1}", "Hitachi_SolidBar", hi_im, b_hita, b_hita, k + 4)

    (root_dir / "real_bar_gt.json").write_text(json.dumps(gt_meta, indent=2), encoding="utf-8")
    print(f"Packed {len(gt_meta)} exact-GT real-vendor-banner pairs.", flush=True)

    # =========================================================================
    # 4. Cohort 5D: 40 NIST optical-to-BSE pairs + handcheck_clicks.csv
    # =========================================================================
    man = pd.read_csv(MATBENCH / "manifest.csv")
    om_rows = man[man["subclass"].isin(["IN718-BSE1-vs-OM", "IN718-BSE2-vs-OM"])].copy()
    om_dir = root_dir / "nist_om"
    om_dir.mkdir(parents=True, exist_ok=True)
    new_rows = []
    for _, mr in om_rows.iterrows():
        slug = mr["pair_id"].replace("#", "_")
        dst_p = om_dir / "pairs" / slug
        dst_p.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mr["source_path"], dst_p / "source.png")
        shutil.copy2(mr["target_path"], dst_p / "target.png")
        gt_dst = om_dir / "gt_points" / f"{slug}.csv"
        gt_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mr["gt_path"], gt_dst)
        d = mr.to_dict()
        d["source_path"] = f"nist_om/pairs/{slug}/source.png"
        d["target_path"] = f"nist_om/pairs/{slug}/target.png"
        d["gt_path"] = f"nist_om/gt_points/{slug}.csv"
        new_rows.append(d)
    pd.DataFrame(new_rows).to_csv(om_dir / "manifest_nist_om.csv", index=False)
    shutil.copy2(ROOT / "results" / "arm2" / "handcheck_clicks.csv", om_dir / "handcheck_clicks.csv")
    print(f"Packed {len(new_rows)} NIST optical-to-BSE pairs + handcheck_clicks.csv.", flush=True)

    # Compress to tar.gz
    TAR_OUT.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(TAR_OUT, "w:gz", compresslevel=4) as tf:
        tf.add(root_dir, arcname="arm5_data")
    sha = hashlib.sha256(TAR_OUT.read_bytes()).hexdigest()
    print(f"Wrote {TAR_OUT} ({TAR_OUT.stat().st_size/1e6:.1f} MB) sha256={sha}", flush=True)
    (TAR_OUT.with_suffix(".sha256")).write_text(sha + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
