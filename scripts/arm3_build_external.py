"""Build the Arm-3 external materials validation pool on D:\\correlative-microscopy\\arm3_external.

Combines:
  1. The frozen Arm-2 primary gate-passing set (55 pairs: 11 DefDAP HR-DIC/EBSD [A],
     3 Weimar refodat.86 BSE/EBSD [D], 41 NIST AM Bench BSE2/BSE1 [NIST]).
  2. Three independent NTNU Al-Mn AA3103 EBSD-BSE pairs (Component B_anes: ROIs 1-3,
     Aanes et al., Mater. Charact. 2022, DOI 10.1016/j.matchar.2022.111991; raw data
     Zenodo 6470217 CC BY 4.0, workflow control points GPL-3.0, evaluated locally
     only and NOT redistributed in this repository).

Outputs (all under --out-dir, default D:/correlative-microscopy/arm3_external):
  - manifest.csv          (relative paths, compatible with cma.materials_pool.MaterialsPoolLoader)
  - pairs/<slug>/{source,target}.png
  - gt_points/<slug>.csv  (src_x,src_y,tgt_x,tgt_y)
  - summary.json          (counts, GT homography residuals, overlay checks, sha256)
  - ../arm3_external.tar.gz (if --pack is passed)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

from cma.overlay import analyze, read_gray_u8

EXCLUDED_SUBCLASSES = {"IN718-BSE1-vs-OM", "IN718-BSE2-vs-OM"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def homography_fit_err(src_xy: np.ndarray, tgt_xy: np.ndarray) -> tuple[float, float]:
    H, _ = cv2.findHomography(tgt_xy.astype(np.float64), src_xy.astype(np.float64), method=0)
    if H is None:
        return float("inf"), float("inf")
    hom = np.hstack([tgt_xy, np.ones((len(tgt_xy), 1))]) @ H.T
    pred = hom[:, :2] / hom[:, 2:3]
    err = np.linalg.norm(pred - src_xy, axis=1)
    return float(err.mean()), float(np.median(err))


def overlay_tag(img_path: Path) -> str:
    a = analyze(read_gray_u8(img_path))
    parts = [f"{e}:{a['band_px'][e]}" for e in a["band_edges"]]
    parts += [f"label:{c}" for c in a["label_corners"]]
    return ";".join(parts) if parts else "none"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm2-root", default=r"C:\Users\frank\Documents\materials-bench")
    ap.add_argument("--anes-root", default=r"D:\correlative-microscopy\anes_workflow")
    ap.add_argument("--out-dir", default=r"D:\correlative-microscopy\arm3_external")
    ap.add_argument("--pack", action="store_true", help="write ../arm3_external.tar.gz")
    args = ap.parse_args()

    arm2_root = Path(args.arm2_root)
    anes_root = Path(args.anes_root)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "pairs").mkdir(parents=True, exist_ok=True)
    (out_dir / "gt_points").mkdir(parents=True, exist_ok=True)

    with (arm2_root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        arm2_rows = list(reader)

    out_rows: list[dict] = []
    gt_checks: list[dict] = []

    # 1. Copy the 55 gate-passing Arm-2 pairs with clean relative paths
    for r in arm2_rows:
        if r["subclass"] in EXCLUDED_SUBCLASSES:
            continue
        slug = r["pair_id"].replace("#", "_")
        dst_pair = out_dir / "pairs" / slug
        dst_pair.mkdir(parents=True, exist_ok=True)
        src_p = Path(r["source_path"])
        tgt_p = Path(r["target_path"])
        gt_p = Path(r["gt_path"])
        shutil.copy2(src_p, dst_pair / "source.png")
        shutil.copy2(tgt_p, dst_pair / "target.png")
        shutil.copy2(gt_p, out_dir / "gt_points" / f"{slug}.csv")

        nr = dict(r)
        nr["source_path"] = f"pairs/{slug}/source.png"
        nr["target_path"] = f"pairs/{slug}/target.png"
        nr["gt_path"] = f"gt_points/{slug}.csv"
        out_rows.append(nr)

        gt = np.loadtxt(out_dir / nr["gt_path"], delimiter=",", skiprows=1, ndmin=2)
        h_mean, h_med = homography_fit_err(gt[:, :2], gt[:, 2:4])
        diag = float(np.hypot(int(r["h_s"]), int(r["w_s"])))
        gt_checks.append(dict(
            pair_id=r["pair_id"], component=r["component"], subclass=r["subclass"],
            h_s=int(r["h_s"]), w_s=int(r["w_s"]), n_gt=len(gt),
            gt_h_mean_px=round(h_mean, 3), gt_h_pct_diag=round(100.0 * h_mean / diag, 3),
            pass_20px=bool(h_mean <= 20.0), pass_1pct=bool(h_mean <= 0.01 * diag),
        ))

    # 2. Add the 3 visually verified Aanes et al. (2022) NTNU EBSD-BSE pairs
    # Convention: source = larger physical FOV (BSE, ~114-135% of EBSD FOV), target = EBSD
    for roi in (1, 2, 3):
        d = anes_root / str(roi)
        bse_p = [p for p in d.iterdir() if "4500x" in p.name and p.suffix == ".png"][0]
        ebsd_p = [p for p in d.iterdir() if "maps_" in p.name and p.suffix == ".png"][0]
        csv_p = [p for p in d.iterdir() if p.suffix == ".csv"][0]

        pair_id = f"anes_6470217_AA3103_roi{roi}#0"
        slug = pair_id.replace("#", "_")
        dst_pair = out_dir / "pairs" / slug
        dst_pair.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bse_p, dst_pair / "source.png")
        shutil.copy2(ebsd_p, dst_pair / "target.png")

        bse = cv2.imread(str(dst_pair / "source.png"), cv2.IMREAD_UNCHANGED)
        ebsd = cv2.imread(str(dst_pair / "target.png"), cv2.IMREAD_UNCHANGED)
        h_s, w_s = bse.shape[:2]
        h_t, w_t = ebsd.shape[:2]

        # Workflow CSV columns are src_x,src_y (EBSD), dst_x,dst_y (BSE).
        # Our convention: src = BSE (larger FOV), tgt = EBSD.
        arr = np.loadtxt(csv_p, delimiter=",", skiprows=1, ndmin=2)
        ebsd_xy = arr[:, :2]
        bse_xy = arr[:, 2:4]
        gt_out = out_dir / "gt_points" / f"{slug}.csv"
        with gt_out.open("w", newline="", encoding="utf-8") as gf:
            gw = csv.writer(gf)
            gw.writerow(["src_x", "src_y", "tgt_x", "tgt_y"])
            for (sx, sy), (tx, ty) in zip(bse_xy, ebsd_xy):
                gw.writerow([f"{sx:.4f}", f"{sy:.4f}", f"{tx:.4f}", f"{ty:.4f}"])

        ov_s = overlay_tag(dst_pair / "source.png")
        ov_t = overlay_tag(dst_pair / "target.png")
        nr = {k: "" for k in fieldnames}
        nr.update(
            pair_id=pair_id,
            component="B_anes",
            cluster=f"6470217:AA3103-roi{roi}",
            group="ParticleEBSD",
            subclass="AA3103-BSE-vs-EBSD",
            source_path=f"pairs/{slug}/source.png",
            target_path=f"pairs/{slug}/target.png",
            gt_path=f"gt_points/{slug}.csv",
            source_modality="BSE fused mosaic (8-bit)",
            target_modality="EBSD mean intensity map (8-bit)",
            h_s=h_s, w_s=w_s, h_t=h_t, w_t=w_t,
            source_pixel_nm="", target_pixel_nm="",
            flipped="True",
            n_gt=len(arr),
            licence="Raw data Zenodo 6470217 CC BY 4.0; workflow PNGs/CSVs GPL-3.0 (local eval only, not redistributed)",
            source_url="https://doi.org/10.5281/zenodo.6470217",
            sha256_source=sha256_file(dst_pair / "source.png"),
            sha256_target=sha256_file(dst_pair / "target.png"),
            archive_members=f"data/{roi}/{bse_p.name}; data/{roi}/{ebsd_p.name}; data/{roi}/{csv_p.name}",
            raw_sha256="{}",
            overlay_src=ov_s,
            overlay_tgt=ov_t,
            notes="Aanes et al. Mater. Charact. 2022 (DOI 10.1016/j.matchar.2022.111991); visually checked GT thumbnails",
        )
        out_rows.append(nr)

        h_mean, _ = homography_fit_err(bse_xy, ebsd_xy)
        diag = float(np.hypot(h_s, w_s))
        gt_checks.append(dict(
            pair_id=pair_id, component="B_anes", subclass="AA3103-BSE-vs-EBSD",
            h_s=h_s, w_s=w_s, n_gt=len(arr),
            gt_h_mean_px=round(h_mean, 3), gt_h_pct_diag=round(100.0 * h_mean / diag, 3),
            pass_20px=bool(h_mean <= 20.0), pass_1pct=bool(h_mean <= 0.01 * diag),
        ))

    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(out_rows)

    comp_counts: dict[str, int] = {}
    for r in out_rows:
        comp_counts[r["component"]] = comp_counts.get(r["component"], 0) + 1
    n_pass_1pct = sum(c["pass_1pct"] for c in gt_checks)
    n_pass_20px = sum(c["pass_20px"] for c in gt_checks)
    summary = dict(
        n_total=len(out_rows),
        by_component=comp_counts,
        n_cross_modal=sum(1 for r in out_rows if r["component"] != "NIST"),
        n_nist_bse=comp_counts.get("NIST", 0),
        gt_homography_pass_1pct=f"{n_pass_1pct}/{len(out_rows)}",
        gt_homography_pass_20px=f"{n_pass_20px}/{len(out_rows)}",
        gt_checks=gt_checks,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Built {len(out_rows)} external pairs: {comp_counts}")
    print(f"  GT homography pass: 1%-diag = {n_pass_1pct}/{len(out_rows)}, 20px = {n_pass_20px}/{len(out_rows)}")

    if args.pack:
        tar_path = out_dir.parent / f"{out_dir.name}.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(out_dir, arcname=out_dir.name)
        sz_mb = tar_path.stat().st_size / 1e6
        sha = sha256_file(tar_path)
        print(f"Packed {tar_path} ({sz_mb:.1f} MB, sha256={sha})")


if __name__ == "__main__":
    main()
