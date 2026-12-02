"""Generate all 5 main figures and 2 supplementary figures for the IMMI Technical Article (v6).

All plotted quantities are loaded programmatically from:
  - results/immi_v6_reanalysis.json (or v6_local_diagnostics.json + immi_v5_reanalysis.json for pre-Arm7 figures)
  - results/immi_numbers.json
  - results/arm7/v6_detector_498_benchmark.csv
  - saved NPZ inlier coordinates (D:\\correlative-microscopy\\arm3_raw\\arm3-out\\npz)

Outputs for each figure (in paper/immi/figures/):
  - <stem>.pdf  (vector, TrueType fonttype=42, zero Type-3 fonts)
  - <stem>.png  (600 DPI preview & inspection)
  - <stem>.tif  (600 DPI LZW-compressed TIFF for Springer IMMI submission)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from cma.data.amalgamatch import AmalgaMatchLoader
from cma.overlay import analyze, crop_overlay, inject_synthetic_bar, inpaint_overlay, overlay_rule, read_gray_u8

ROOT = Path(__file__).resolve().parents[2]
AM_ROOT = Path(r"C:\Users\frank\Documents\correlative-microscopy-alignment\data\AmalgaMatch")
NPZ_ROOT = Path(r"D:\correlative-microscopy\arm3_raw\arm3-out\npz")
OUT_DIR = ROOT / "paper" / "immi" / "figures"

OI = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "orange": "#E69F00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "black": "#222222",
    "gray": "#6E6E6E",
    "lightgray": "#E6E6E6",
    "slate": "#3D5A80",
    "slate_lt": "#98C1D9",
    "crimson": "#B83A2D",
    "teal": "#1B7837",
    "plum": "#7B3294",
    "navy": "#1D3557",
}

ALL6 = ["minima_sp_lg", "matchanything", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
ACTIVE5 = ["minima_sp_lg", "minima_loftr", "ma_roma", "romav2", "minima_roma"]
BB_SHORT = {
    "minima_sp_lg": "MINIMA-SP+LG",
    "matchanything": "MA-ELoFTR",
    "minima_loftr": "MINIMA-LoFTR",
    "ma_roma": "MA-RoMa",
    "romav2": "RoMa v2",
    "minima_roma": "MINIMA-RoMa",
}


def setup_rc() -> None:
    plt.rcParams.update({
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 8.2,
        "axes.titlesize": 8.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.9,
        "xtick.labelsize": 7.1,
        "ytick.labelsize": 7.1,
        "legend.fontsize": 6.5,
        "legend.fancybox": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def save_fig(fig: plt.Figure, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    tif_p = OUT_DIR / f"{stem}.tif"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=600, bbox_inches="tight", pad_inches=0.06)
    with Image.open(png_p) as im:
        im.convert("RGB").save(tif_p, compression="tiff_lzw", dpi=(600, 600))
    plt.close(fig)
    print(f"Saved {stem} (.pdf, .png, .tif)", flush=True)


def _to_disp_gray(im: np.ndarray) -> np.ndarray:
    a = np.asarray(im, dtype=np.float32)
    if a.ndim == 3:
        a = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2GRAY)
    if a.max() <= 1.05:
        a = a * 255.0
    a = np.clip(a, 0, 255)
    p1, p99 = np.percentile(a, [1.0, 99.5])
    return np.clip((a - p1) / (p99 - p1), 0.0, 1.0) if p99 > p1 else a / 255.0


def _subsample_pts(xy: np.ndarray, max_n: int = 280, seed: int = 0) -> np.ndarray:
    if len(xy) <= max_n:
        return xy
    idx = np.random.default_rng(seed).choice(len(xy), max_n, replace=False)
    return xy[idx]


def _draw_scalebar(ax: plt.Axes, w: int, h: int, bar_px: float, label: str) -> None:
    """High-contrast dark backing box sized generously for both square and wide-aspect micrographs (A24)."""
    pad_x = 0.036 * w
    pad_y = 0.055 * h
    x1 = w - pad_x
    x0 = max(pad_x, x1 - bar_px)
    cx = 0.5 * (x0 + x1)
    box_w = max((x1 - x0) + 0.050 * w, 0.27 * w)
    bx0 = min(x0 - 0.025 * w, cx - 0.5 * box_w)
    bx0 = max(0.015 * w, min(bx0, w - box_w - 0.015 * w))
    box_h = 0.148 * h
    by0 = pad_y - 0.024 * h
    bg = mpatches.Rectangle(
        (bx0, by0),
        box_w,
        box_h,
        facecolor="black",
        alpha=0.84,
        edgecolor="none",
        zorder=7,
    )
    ax.add_patch(bg)
    ax.plot([x0, x1], [by0 + 0.034 * h, by0 + 0.034 * h], color="white", lw=2.2, solid_capstyle="butt", zorder=8)
    ax.text(
        0.5 * (x0 + x1),
        by0 + 0.102 * h,
        label,
        color="white",
        fontsize=6.8,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=8,
    )


# =============================================================================
# FIGURE 1: Representative Inlier Examples (Real STEM & Synthetic Bar) — v6 (A1, A24)
# =============================================================================
def make_fig1(ledger: dict) -> None:
    am = AmalgaMatchLoader(AM_ROOT)
    ex = ledger["exploratory"]["fig1_examples"]

    pid_3a = ex["stem_3a_pair_id"]
    rec_3a = [r for r in am.records if r.pair_id == pid_3a][0]
    pair_3a = am.load_pair(rec_3a)
    a_src_3a = analyze(read_gray_u8(rec_3a.source_path))
    a_tgt_3a = analyze(read_gray_u8(rec_3a.target_path))
    actual_velox_h = int(round(a_tgt_3a["band_px"]["bottom"] / a_tgt_3a["work_scale"]))  # 144 px
    rule_3a = overlay_rule(a_src_3a, a_tgt_3a)
    _, tgt_crop_3a = crop_overlay(pair_3a.source, pair_3a.target, rule_3a)
    _, tgt_inp_3a = inpaint_overlay(pair_3a.source, pair_3a.target, rule_3a, seed=42)

    pid_3b = ex["synth_3b_minima_sp_lg_pair_id"]
    rec_3b = [r for r in am.records if r.pair_id == pid_3b][0]
    pair_3b = am.load_pair(rec_3b)
    tgt_syn_3b, bh_t = inject_synthetic_bar(pair_3b.target)
    tgt_syn_u8 = np.clip(np.round(tgt_syn_3b * 255.0), 0, 255).astype(np.uint8)
    if tgt_syn_u8.ndim == 3:
        tgt_syn_u8 = cv2.cvtColor(tgt_syn_u8[..., :3], cv2.COLOR_RGB2GRAY)
    src_syn_3b, _ = inject_synthetic_bar(pair_3b.source)
    src_syn_u8 = np.clip(np.round(src_syn_3b * 255.0), 0, 255).astype(np.uint8)
    if src_syn_u8.ndim == 3:
        src_syn_u8 = cv2.cvtColor(src_syn_u8[..., :3], cv2.COLOR_RGB2GRAY)
    rule_3b = overlay_rule(analyze(src_syn_u8), analyze(tgt_syn_u8))
    _, tgt_syn_crop_3b = crop_overlay(src_syn_3b, tgt_syn_3b, rule_3b)

    def _csv_metrics(bb: str, pid: str, trt: str) -> dict:
        df = pd.read_csv(ROOT / "results" / "arm3" / f"arm3_{bb}.csv")
        r = df[(df["dataset"] == "amalgamatch") & (df["pair_id"] == pid) & (df["treatment"] == trt)].iloc[0]
        return dict(mu=float(r["mu_ed"]), fb=float(r["border_inlier_frac"]), n_inl=int(r["n_inliers"]))

    fig = plt.figure(figsize=(7.7, 6.85))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.20, 1.00], hspace=0.26)
    gs_r1 = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[0], height_ratios=[1.15, 0.27], hspace=0.17, wspace=0.10)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[1], height_ratios=[0.88, 0.29], hspace=0.19, wspace=0.10)

    slug_3a = pid_3a.replace("#", "_").replace("/", "_")
    row1_specs = [
        ("kept", "(a) Raw STEM + Velox bar", pair_3a.target, True, actual_velox_h, "locked"),
        ("overlay_crop", "(b) Automated bar crop", tgt_crop_3a, False, 0, "ok"),
        ("overlay_inpaint", "(c) Matched-noise fill (same W×H)", tgt_inp_3a, True, rule_3a.rows_tgt, "ok"),
    ]
    bar_px_stem = 500.0 / float(rec_3a.target_pixel_nm)

    for col, (trt, hdr, im, draw_line, band_h, status) in enumerate(row1_specs):
        ax = fig.add_subplot(gs_r1[0, col])
        disp = _to_disp_gray(im)
        h, w = disp.shape
        ax.imshow(disp, cmap="gray", vmin=0, vmax=1, aspect="equal")
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_anchor("N")
        pts_all = np.load(NPZ_ROOT / "ma_roma" / f"amalgamatch__{slug_3a}__{trt}.npz")["tgt_xy"]
        pts = _subsample_pts(pts_all, max_n=280, seed=col)
        pt_col = OI["vermilion"] if status == "locked" else OI["sky"]
        ax.scatter(pts[:, 0], pts[:, 1], s=4.6, c=pt_col, alpha=0.68, linewidths=0.15, edgecolors="black", zorder=4)
        if draw_line and band_h > 0:
            y_cut = h - band_h
            ax.axhline(y_cut, color=OI["orange"], ls="--", lw=1.15, zorder=5)
            if status == "locked":
                ax.add_patch(mpatches.Rectangle((0, y_cut), w, band_h, facecolor=OI["vermilion"], alpha=0.13, zorder=3))
        _draw_scalebar(ax, w, h, bar_px_stem, "500 nm")
        m = _csv_metrics("ma_roma", pid_3a, trt)
        stat_col = "#A02000" if status == "locked" else "#005A40"
        ax.set_title(
            f"{hdr}\n\u03b5 = {m['mu']:.1f} px | $n_{{\\mathrm{{inl}}}}$ = {m['n_inl']:,} | $f_{{\\mathrm{{border}},12}}$ = {m['fb']:.2f}",
            fontsize=6.25, pad=4, color=OI["black"], fontweight="bold",
        )
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(stat_col)
            sp.set_linewidth(1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Real STEM target\n(MoTaTiZrHf, MA-RoMa)", fontsize=7.2, fontweight="bold", labelpad=5)
            ax_z = fig.add_subplot(gs_r1[1, 0:3])
            y0_z = max(0, h - int(actual_velox_h * 1.06))
            crop_z = disp[y0_z:h, :]
            ax_z.imshow(crop_z, cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax_z.set_xlim(0, crop_z.shape[1])
            ax_z.set_ylim(crop_z.shape[0], 0)
            in_z = pts_all[:, 1] >= y0_z
            pts_z = _subsample_pts(pts_all[in_z], max_n=200, seed=11)
            ax_z.scatter(pts_z[:, 0], pts_z[:, 1] - y0_z, s=4.5, c=OI["vermilion"], alpha=0.56, linewidths=0.0, zorder=4)
            ax_z.set_xticks([])
            ax_z.set_yticks([])
            for sp in ax_z.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(OI["vermilion"])
                sp.set_linewidth(0.9)
            bar_pct = 100.0 * actual_velox_h / float(h)
            ax_z.set_title(
                f"Magnified Velox banner of (a) ({w:,} × {actual_velox_h} px; {bar_pct:.1f}% of height): all {m['n_inl']:,} MAGSAC++ inliers lie on banner (200 subsampled)",
                fontsize=6.1, loc="left", pad=2, fontweight="normal", color="#5E1600",
            )

    slug_3b = pid_3b.replace("#", "_").replace("/", "_")
    row2_specs = [
        ("kept", "(d) Bar-free SEM target", pair_3b.target, False, 0, "ok"),
        ("synth_bar", "(e) +6.6% synthetic Velox template", tgt_syn_3b, True, bh_t, "locked"),
        ("synth_bar_crop", "(f) Auto-detected & cropped", tgt_syn_crop_3b, False, 0, "ok"),
    ]
    bar_px_sem = 300_000.0 / float(rec_3b.target_pixel_nm)

    for col, (trt, hdr, im, draw_line, band_h, status) in enumerate(row2_specs):
        ax = fig.add_subplot(gs_r2[0, col])
        disp = _to_disp_gray(im)
        h, w = disp.shape
        ax.imshow(disp, cmap="gray", vmin=0, vmax=1, aspect="equal")
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.set_anchor("N")
        pts_all = np.load(NPZ_ROOT / "minima_sp_lg" / f"amalgamatch__{slug_3b}__{trt}.npz")["tgt_xy"]
        pt_col = OI["vermilion"] if status == "locked" else OI["sky"]
        ax.scatter(pts_all[:, 0], pts_all[:, 1], s=5.5, c=pt_col, alpha=0.72, linewidths=0.15, edgecolors="black", zorder=4)
        if draw_line and band_h > 0:
            y_cut = h - band_h
            ax.axhline(y_cut, color=OI["orange"], ls="--", lw=1.15, zorder=5)
            ax.add_patch(mpatches.Rectangle((0, y_cut), w, band_h, facecolor=OI["vermilion"], alpha=0.14, zorder=3))
        _draw_scalebar(ax, w, h, bar_px_sem, "300 \u00b5m")
        m = _csv_metrics("minima_sp_lg", pid_3b, trt)
        stat_col = "#A02000" if status == "locked" else "#005A40"
        ax.set_title(
            f"{hdr}\n\u03b5 = {m['mu']:.1f} px | $n_{{\\mathrm{{inl}}}}$ = {m['n_inl']} | $f_{{\\mathrm{{border}},12}}$ = {m['fb']:.2f}",
            fontsize=6.25, pad=4, color=OI["black"], fontweight="bold",
        )
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(stat_col)
            sp.set_linewidth(1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Synthetic bar target\n(CoNi SEM, MINIMA-SP+LG)", fontsize=7.2, fontweight="bold", labelpad=5)
        if col == 1:
            ax_z2 = fig.add_subplot(gs_r2[1, 0:2])
            y0_z = max(0, h - int(band_h * 1.06))
            crop_z = disp[y0_z:h, :]
            ax_z2.imshow(crop_z, cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax_z2.set_xlim(0, crop_z.shape[1])
            ax_z2.set_ylim(crop_z.shape[0], 0)
            in_z = pts_all[:, 1] >= y0_z
            ax_z2.scatter(pts_all[in_z, 0], pts_all[in_z, 1] - y0_z, s=4.8, c=OI["vermilion"], alpha=0.56, linewidths=0.0, zorder=4)
            ax_z2.set_xticks([])
            ax_z2.set_yticks([])
            for sp in ax_z2.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(OI["vermilion"])
                sp.set_linewidth(0.9)
            ax_z2.set_title(
                f"Magnified synthetic Velox template of (e) ({w:,} × {band_h} px; synthetic text): all {int(in_z.sum())} inliers on glyphs",
                fontsize=6.0, loc="left", pad=2, fontweight="normal", color="#5E1600",
            )

    ax_leg = fig.add_subplot(gs_r2[1, 2])
    ax_leg.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermilion"], markeredgecolor="black", markeredgewidth=0.4, markersize=5.2, label="Locked inliers (banner)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["sky"], markeredgecolor="black", markeredgewidth=0.4, markersize=5.2, label="Microstructure inliers"),
        plt.Line2D([0], [0], color=OI["orange"], ls="--", lw=1.2, label="Banner / fill boundary"),
    ]
    ax_leg.legend(
        handles=handles, loc="center left", frameon=True, framealpha=0.96, fontsize=6.0,
        edgecolor="#CCCCCC", fancybox=False,
        title="Row 1: 280-pt subsample; Row 2: all", title_fontsize=5.6,
    )

    save_fig(fig, "Fig1_shortcut_mechanism")


# =============================================================================
# FIGURE 2: Real Velox + Synthetic Multi-Vendor (Exact GT BML) & 5-Seed Paired Remediation — v6 (A9, A33)
# =============================================================================
def make_fig2(v6: dict) -> None:
    v5 = v6["v5"]
    fig = plt.figure(figsize=(8.2, 6.95))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.06, 0.96], width_ratios=[1.06, 1.0], hspace=0.52, wspace=0.38)

    # (a) Real 67-pair overlay remediation across ALL 6 matchers — ZERO y=67 collision & uniform 0/0/0 labels (A33)
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(ALL6))
    w = 0.20
    r5 = v5["addons"]["real_velox_5seed"]
    lk_raw = [r5[b]["raw"]["locks_mean"] for b in ALL6]
    sd_raw = [float(np.std(r5[b]["raw"]["locks_per_seed"], ddof=1)) if len(r5[b]["raw"]["locks_per_seed"]) > 1 else 0.0 for b in ALL6]
    lk_msk = [r5[b]["corr_mask"]["locks_mean"] for b in ALL6]
    lk_crp = [r5[b]["exact_crop"]["locks_mean"] for b in ALL6]
    lk_inp = [r5[b]["exact_inpaint"]["locks_mean"] for b in ALL6]

    ax_a.bar(x - 1.5 * w, lk_raw, w, yerr=sd_raw, capsize=1.8, error_kw=dict(lw=0.85, ecolor=OI["black"]), color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Raw (burned-in bar)")
    ax_a.bar(x - 0.5 * w, lk_msk, w, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Masking (0 img edit)")
    ax_a.bar(x + 0.5 * w, lk_crp, w, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Edge crop (+4 px)")
    ax_a.bar(x + 1.5 * w, lk_inp, w, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Matched-noise fill")

    # Place n = 67 dashed reference cleanly in the upper-right open area (never colliding with 65 on left!)
    ax_a.axhline(67, color=OI["gray"], ls=":", lw=0.85, zorder=1, label="Pair ceiling (n = 67)")
    ax_a.text(5.42, 68.5, "n = 67", ha="right", va="bottom", fontsize=6.4, color=OI["gray"], fontweight="bold")

    for i in range(len(ALL6)):
        top_y = lk_raw[i] + sd_raw[i]
        raw_lbl = f"{lk_raw[i]:.0f}" if sd_raw[i] == 0 else f"{lk_raw[i]:.1f}"
        # Put '65' slightly higher above 67 line with opaque white pill OR inside top of bar if near 67!
        if lk_raw[i] >= 60:
            ax_a.text(x[i] - 1.5 * w, lk_raw[i] - 3.5, raw_lbl, ha="center", va="top", fontsize=6.4, fontweight="bold", color="white", zorder=6)
        else:
            ax_a.text(x[i] - 1.5 * w, top_y + 1.8, raw_lbl, ha="center", va="bottom", fontsize=6.4, fontweight="bold", color=OI["vermilion"], zorder=6)
        # Explicit 3-value label mapping unambiguously to Mask / Crop / Fill (A33)
        if lk_msk[i] == 0 and lk_crp[i] == 0 and lk_inp[i] == 0:
            ax_a.text(x[i] + 0.5 * w, 1.8, "0/0/0", ha="center", va="bottom", fontsize=6.0, color=OI["green"], fontweight="bold")
        else:
            ax_a.text(x[i] - 0.5 * w, lk_msk[i] + 1.8, f"{lk_msk[i]:.0f}", ha="center", va="bottom", fontsize=6.1, color="#8A5200", fontweight="bold")
            ax_a.text(x[i] + 1.0 * w, max(lk_crp[i], lk_inp[i]) + 1.8, f"{lk_crp[i]:.0f}/{lk_inp[i]:.0f}", ha="center", va="bottom", fontsize=6.0, color=OI["blue"], fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([BB_SHORT[b] for b in ALL6], rotation=24, ha="right", fontsize=6.5)
    ax_a.set_ylabel("Matching locks (of 67 pairs)")
    ax_a.set_ylim(0, 88)
    ax_a.set_title("(a) Real Velox/C103 pairs (n = 67; 5-seed dense ±SD)", loc="left", fontsize=7.9)
    ax_a.legend(frameon=True, framealpha=0.95, fontsize=5.8, loc="upper right", ncol=1)
    ax_a.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_a.set_axisbelow(True)

    # (b) Synthetic 40-pair styles — exact GT banner-mask BML on 5 vendor styles from Arm 7 (A9!)
    ax_b = fig.add_subplot(gs[0, 1])
    d7c_raw = pd.concat([pd.read_csv(ROOT / "results" / "arm7" / f"arm7_{bb}_7c_synth40x5.csv") for bb in ALL6], ignore_index=True)
    d7c_raw = d7c_raw[d7c_raw["treatment"].str.endswith("__raw")].copy()
    raw4b = v5["arm6_6c_synth_e2e"]["raw_4b_by_style"]

    def _exact_vendor_counts(vkey: str) -> tuple[int, int]:
        g = d7c_raw[d7c_raw["vendor"] == vkey]
        vf = (pd.to_numeric(g["valid_fit"], errors="coerce") == 1) & (g["status"] == "ok")
        inacc = vf & (pd.to_numeric(g["mu_ed"], errors="coerce").fillna(np.inf) > 20.0)
        fr = inacc & (pd.to_numeric(g["frame_lock_err_px"], errors="coerce").fillna(np.inf) <= 20.0)
        bml = inacc & (pd.to_numeric(g["f_inl_gtbar_both"], errors="coerce").fillna(0.0) >= 0.50)
        return int(fr.sum()), int((fr | bml).sum())

    st_order = [
        ("ctrl_blank", "Blank strip (ctrl)", False),
        ("ctrl_texture", "Indep. texture (ctrl)", False),
        ("ctrl_shared_tex", "Shared texture", False),
        ("jeol_same", "JEOL 1-line (dark)", True),
        ("zeiss_diff", "Zeiss 2-line (diff.)", True),
        ("velox_same", "Velox 2-line (gray)", True),
        ("zeiss_same", "Zeiss 2-line (same)", True),
        ("tescan_3line", "TESCAN 3-line", True),
        ("interior_overlay", "Interior + logo", False),
    ]
    y_pos = np.arange(len(st_order))
    fr_lks, un_lks = [], []
    for sk, _, use_a7 in st_order:
        if use_a7:
            f_v, u_v = _exact_vendor_counts(sk)
        else:
            f_v = raw4b[sk]["all6"]["frame"]
            u_v = raw4b[sk]["all6"]["union"]
        fr_lks.append(f_v)
        un_lks.append(u_v)
    extra_b = [u - f for u, f in zip(un_lks, fr_lks)]

    ax_b.barh(y_pos, fr_lks, height=0.62, color=OI["slate"], edgecolor=OI["black"], lw=0.45, label="Frame lock ($\\leq 20$ px to $H_{\\mathrm{frame}}$)")
    ax_b.barh(y_pos, extra_b, left=fr_lks, height=0.62, color=OI["slate_lt"], edgecolor=OI["black"], lw=0.45, label="Additional exact-mask BML")
    for i, (f_v, u_v) in enumerate(zip(fr_lks, un_lks)):
        ax_b.text(u_v + 2.5, y_pos[i], f"{u_v} ({f_v} fr.)", va="center", ha="left", fontsize=6.3,
                  fontweight="bold" if u_v > 0 else "normal", color=OI["black"] if u_v > 0 else OI["gray"])

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl, _ in st_order], fontsize=6.5)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Union locks (of 240 runs / style)")
    ax_b.set_xlim(0, max(un_lks) * 1.40 + 12)
    ax_b.set_title("(b) Synthetic 40-pair styles (exact GT mask; n = 240/style)", loc="left", fontsize=7.9)
    ax_b.legend(frameon=True, framealpha=0.95, fontsize=5.8, loc="lower right")
    ax_b.grid(axis="x", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) Full-width bottom: 5-seed paired dense remediation (tightened ylim, external legend, >=7 pt labels! A33)
    ax_c = fig.add_subplot(gs[1, 0:2])
    r5s = v5["arm6_6e_remedy5s"]["by_backbone"]
    dense_bbs = ["ma_roma", "romav2", "minima_roma"]
    xc = np.arange(len(dense_bbs)) * 1.38
    wc = 0.27
    modes = [
        ("raw", "Raw banners", OI["vermilion"]),
        ("ocr_hybrid_mask", "OCR-hybrid mask", OI["orange"]),
        ("ocr_hybrid_crop", "OCR-hybrid crop (+4 px)", OI["blue"]),
        ("ocr_hybrid_fill", "Matched-noise fill", OI["green"]),
    ]
    for mi, (mk, mlbl, mcol) in enumerate(modes):
        offs = (mi - 1.5) * wc
        means = [r5s[b][mk]["sr_mean"] for b in dense_bbs]
        sds = [r5s[b][mk]["sr_sd"] for b in dense_bbs]
        lks = [r5s[b][mk]["locks_union_mean"] if "locks_union_mean" in r5s[b][mk] else r5s[b][mk]["locks_union_total"] / 5.0 for b in dense_bbs]
        ax_c.bar(xc + offs, means, wc * 0.88, yerr=sds, capsize=2.4, error_kw=dict(lw=0.9, ecolor=OI["black"]),
                 color=mcol, edgecolor=OI["black"], lw=0.45, label=mlbl)
        for bi in range(len(dense_bbs)):
            # >= 7.0 pt crisp stacked labels with plenty of horizontal spacing (xc step = 1.38, wc = 0.27!)
            ax_c.text(xc[bi] + offs, means[bi] + sds[bi] + 0.9, f"{means[bi]:.1f}\n({lks[bi]:.1f})",
                      ha="center", va="bottom", fontsize=7.0, color=OI["black"], fontweight="bold" if mk != "raw" else "normal")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([f"{BB_SHORT[b]} (5 seeds × 96 runs)" for b in dense_bbs], fontsize=7.2)
    ax_c.set_ylabel("Accurate runs / 96 (±SD)")
    ax_c.set_ylim(0, 44.5)
    ax_c.set_yticks([0, 10, 20, 30, 40])
    ax_c.set_title("(c) Five-seed paired dense remediation on 24 pairs × 4 vendors (mean accurate; mean locks in parentheses)", loc="left", fontsize=7.9, pad=22)
    ax_c.legend(frameon=True, framealpha=0.95, fontsize=6.4, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4)
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    save_fig(fig, "Fig2_multivendor_remediation")


# =============================================================================
# FIGURE 3: 498-Image Detector Benchmark (True Band Recall!) & Arm 7 Remediation — v6 (A2, A6, A8, A34)
# =============================================================================
def make_fig3(v6: dict) -> None:
    fig = plt.figure(figsize=(8.2, 7.65))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.02], width_ratios=[1.06, 1.04], hspace=0.48, wspace=0.35)

    # (a) 4 unmodified commercial banner strips (clean labels, zero "v2"/"Deployed"!)
    gs_a = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[0, 0], hspace=0.46)
    df_det = pd.read_csv(ROOT / "results" / "arm7" / "v6_detector_498_benchmark.csv")
    strip_specs = [
        ("FEI_Helios_Mg", "FEI Helios Mg (79 px; hdr: yes, cap14: 78, tiled: 84)", 125),
        ("Zeiss_SUPRA", "Zeiss SUPRA (81 px; hdr: 0, cap14: 81, tiled: 81)", 125),
        ("TESCAN_Vega_4line", "TESCAN Vega 17% (158 px; cap14: 129, adap/tiled: 166)", 205),
        ("Hitachi_Transparent", "Hitachi S4800 transp. (hdr: 0, cap14: 0, tiled: 46)", 105),
    ]
    for idx_s, (vname, ttl, show_h) in enumerate(strip_specs):
        ax = fig.add_subplot(gs_a[idx_s, 0])
        row = df_det[df_det.vendor == vname].iloc[0]
        im = read_gray_u8(Path(row["path"]))
        h, w = im.shape[:2]
        y0 = max(0, h - show_h)
        crop = _to_disp_gray(im[y0:h, :])
        ax.imshow(crop, cmap="gray", vmin=0, vmax=1, aspect="auto")
        v2h = int(row["v2_h"])
        hybh = int(row["tiled_raw_h"])
        if v2h > 0:
            ax.axhline(crop.shape[0] - v2h, color=OI["orange"], ls="--", lw=1.35)
        if hybh > 0:
            ax.axhline(crop.shape[0] - hybh, color=OI["sky"], ls="-", lw=1.25)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
        prefix = "(a) " if idx_s == 0 else ""
        ax.set_title(f"{prefix}{ttl}", loc="left", fontsize=6.15, pad=2, fontweight="bold" if idx_s == 0 else "normal")
        if idx_s == 3:
            h_leg = [
                plt.Line2D([0], [0], color=OI["orange"], ls="--", lw=1.4, label="Capped pixel-band (14%)"),
                plt.Line2D([0], [0], color=OI["sky"], ls="-", lw=1.3, label="Tiled OCR-hybrid cut"),
            ]
            ax.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.5, -0.11), fontsize=5.8, framealpha=0.95, ncol=2, handlelength=1.6, borderpad=0.25)

    # (b) 498-Image Detector Benchmark — TRUE Band Recall (NO Any inflation! A8) + Adaptive Band (24%) + Tiled OCR-Hybrid
    ax_b = fig.add_subplot(gs[0, 1])
    t5 = {r["label"]: r for r in v6["table5_498"]["rows"]}
    # Aggregate opaque TIFFs (171), opaque PNG/BMP (15), corner boxes (14), transparent (38), bar-free (259)
    ot_rows = [v for k, v in t5.items() if k.startswith(("FEI/", "JEOL JSM", "Zeiss", "TESCAN Vega", "Hitachi solid"))]
    def _sum_rows(rlist):
        return {k: sum(r[k] for r in rlist) for k in ("n", "hdr", "v2_band", "adap", "tiled")}
    d_ot = _sum_rows(ot_rows)
    d_on = t5["Non-TIFF opaque banners (PNG/BMP)"]
    d_cb = t5["Overlaid corner scale-bar boxes (Holdout + C103)"]
    d_tr = t5["Transparent overlays (JEOL/Hitachi)"]
    d_bf = t5["Bar-free controls (AM + Ext-58 + Holdout + 1 clean C103)"]

    cat_specs = [
        (d_ot, f"Opaque\nTIFFs\n(n={d_ot['n']})"),
        (d_on, f"Opaque\nPNG/BMP\n(n={d_on['n']})"),
        (d_cb, f"Corner\nboxes\n(n={d_cb['n']})"),
        (d_tr, f"Transp.\noverlays\n(n={d_tr['n']})"),
        (d_bf, f"Bar-free\ncontrols\n(n={d_bf['n']})"),
    ]
    xb = np.arange(len(cat_specs)) * 1.15
    wb = 0.22
    r_hdr = [100.0 * d["hdr"] / max(1, d["n"]) for d, _ in cat_specs]
    r_v2b = [100.0 * d["v2_band"] / max(1, d["n"]) for d, _ in cat_specs]
    r_adp = [100.0 * d["adap"] / max(1, d["n"]) for d, _ in cat_specs]
    r_tld = [100.0 * d["tiled"] / max(1, d["n"]) for d, _ in cat_specs]

    ax_b.bar(xb - 1.5 * wb, r_hdr, wb * 0.92, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="Vendor headers")
    ax_b.bar(xb - 0.5 * wb, r_v2b, wb * 0.92, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Capped band (14%, band)")
    ax_b.bar(xb + 0.5 * wb, r_adp, wb * 0.92, color=OI["sky"], edgecolor=OI["black"], lw=0.45, label="Adaptive band (24%)")
    ax_b.bar(xb + 1.5 * wb, r_tld, wb * 0.92, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Tiled OCR-hybrid")
    ax_b.axvline(3.5 * 1.15, color=OI["black"], ls=":", lw=0.85)
    ax_b.text(1.5 * 1.15, 111, "Recall (% ↑)", ha="center", fontsize=6.6, fontweight="bold", color=OI["blue"])
    ax_b.text(4.0 * 1.15, 111, "FPR ↓", ha="center", fontsize=6.6, fontweight="bold", color=OI["crimson"])

    for i in range(len(cat_specs)):
        ax_b.text(xb[i] + 1.5 * wb, r_tld[i] + 2.0, f"{r_tld[i]:.0f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold", color=OI["green"])
        if i == 0:
            ax_b.text(xb[i] - 1.65 * wb, r_hdr[i] + 2.0, f"{r_hdr[i]:.0f}", ha="center", va="bottom", fontsize=6.0, color=OI["gray"])
        if i == 2:
            ax_b.text(xb[i] - 0.65 * wb, r_v2b[i] + 2.2, f"{r_v2b[i]:.0f}", ha="center", va="bottom", fontsize=5.6, color="#8A5200")
            ax_b.text(xb[i] + 0.55 * wb, r_adp[i] + 8.5, f"{r_adp[i]:.0f}", ha="center", va="bottom", fontsize=5.6, color=OI["blue"])
        if i == 3:
            ax_b.text(xb[i] + 0.0 * wb, 2.0, "0/0", ha="center", va="bottom", fontsize=5.8, color=OI["gray"])
        if i == 4:
            ax_b.text(xb[i] - 0.70 * wb, r_v2b[i] + 2.2, f"{r_v2b[i]:.1f}", ha="center", va="bottom", fontsize=5.6, color="#8A5200")
            ax_b.text(xb[i] + 0.55 * wb, r_adp[i] + 2.2, f"{r_adp[i]:.1f}", ha="center", va="bottom", fontsize=5.7, color=OI["blue"], fontweight="bold")

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in cat_specs], fontsize=6.2)
    ax_b.set_ylabel("Detection / false-positive rate (%)")
    ax_b.set_ylim(0, 145)
    ax_b.set_yticks([0, 20, 40, 60, 80, 100])
    ax_b.set_title("(b) 498-micrograph detector benchmark (band recall)", loc="left", fontsize=7.9)
    ax_b.legend(frameon=True, framealpha=0.95, fontsize=5.5, loc="upper center", ncol=2)
    ax_b.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) End-to-end lock removal across all 4 multi-vendor cohorts — uniform k/n (%) labels (A34!)
    ax_c = fig.add_subplot(gs[1, 0])
    rem = v6["arm7_remediation"]
    ov6 = v6["v5"]["arm6_6a_real"]["by_split_treatment"]["all6"]["overlapping"]
    c_groups = [
        ("Real 19 ov.\n(3 vend., BML)", ov6["raw"]["bml"], ov6["ocr_hybrid_crop"]["bml"], ov6["blind_crop15"]["bml"], None, ov6["raw"]["n"]),
        ("Real 24\nnon-ov. (4 vend.)", rem["non_overlapping_24"]["raw"]["union"], rem["non_overlapping_24"]["ocr_hybrid_tiled"]["union"], rem["non_overlapping_24"]["blind_crop15"]["union"], rem["non_overlapping_24"]["blind_bot18"]["union"], 144),
        ("Contrast-GT\n35 (5 vend.)", rem["contrast_gt_35"]["raw"]["union"], rem["contrast_gt_35"]["ocr_hybrid_tiled"]["union"], rem["contrast_gt_35"]["blind_crop15"]["union"], rem["contrast_gt_35"]["blind_bot18"]["union"], 210),
        ("Synth. 40×5\n(5 vend., GT)", rem["synth_40x5"]["raw"]["union"], rem["synth_40x5"]["ocr_hybrid_tiled"]["union"], rem["synth_40x5"]["blind_crop15"]["union"], rem["synth_40x5"]["blind_bot18"]["union"], 1200),
    ]
    xc = np.arange(len(c_groups)) * 1.25
    wc = 0.24
    for i, (lbl, k_raw, k_tld, k_b15, k_b18, n_tot) in enumerate(c_groups):
        p_raw, p_tld, p_b15 = 100.0 * k_raw / n_tot, 100.0 * k_tld / n_tot, 100.0 * k_b15 / n_tot
        ax_c.bar(xc[i] - 1.5 * wc, p_raw, wc * 0.9, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Raw" if i == 0 else None)
        ax_c.bar(xc[i] - 0.5 * wc, p_tld, wc * 0.9, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Tiled OCR-hybrid" if i == 0 else None)
        ax_c.bar(xc[i] + 0.5 * wc, p_b15, wc * 0.9, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="Blind bottom-15%" if i == 0 else None)
        if k_b18 is not None:
            p_b18 = 100.0 * k_b18 / n_tot
            ax_c.bar(xc[i] + 1.5 * wc, p_b18, wc * 0.9, color=OI["navy"], edgecolor=OI["black"], lw=0.45, label="Blind bottom-18%" if i == 1 else None)
            if k_b18 > 0:
                ax_c.text(xc[i] + 1.5 * wc, p_b18 + 2.0, f"{k_b18}/{n_tot} ({p_b18:.1f}%)", ha="center", va="bottom", fontsize=5.5, rotation=90, color=OI["navy"])
            else:
                ax_c.text(xc[i] + 1.5 * wc, 1.8, "0", ha="center", va="bottom", fontsize=5.8, color=OI["navy"])
        ax_c.text(xc[i] - 1.5 * wc, p_raw + 1.8, f"{k_raw}/{n_tot}\n({p_raw:.0f}%)", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=OI["vermilion"])
        if k_tld > 0:
            ax_c.text(xc[i] - 0.5 * wc, p_tld + 2.0, f"{k_tld}/{n_tot} ({p_tld:.1f}%)", ha="center", va="bottom", fontsize=5.5, rotation=90, fontweight="bold", color=OI["green"])
        else:
            ax_c.text(xc[i] - 0.5 * wc, 1.8, "0", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI["green"])
        if k_b15 > 0:
            ax_c.text(xc[i] + 0.5 * wc, p_b15 + 2.0, f"{k_b15}/{n_tot} ({p_b15:.1f}%)", ha="center", va="bottom", fontsize=5.5, rotation=90, color=OI["black"])
        else:
            ax_c.text(xc[i] + 0.5 * wc, 1.8, "0", ha="center", va="bottom", fontsize=5.8, color=OI["black"])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([g[0] for g in c_groups], fontsize=6.2)
    ax_c.set_ylabel("Lock rate (% of runs)")
    ax_c.set_ylim(0, 96)
    ax_c.set_title("(c) End-to-end lock removal (all 6 matchers)", loc="left", fontsize=7.9)
    ax_c.legend(frameon=True, framealpha=0.95, fontsize=5.6, loc="upper right", ncol=2)
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    # (d) Accuracy across GT cohorts comparing Raw, Tiled OCR-Hybrid, Adaptive Band, Blind-18%, Blind-20% (A2, A6, A34!)
    ax_d = fig.add_subplot(gs[1, 1])
    d_groups = [
        ("Contrast-GT 35\n(n = 210)", rem["contrast_gt_35"]["raw"]["sr_rate"], rem["contrast_gt_35"]["ocr_hybrid_tiled"]["sr_rate"], rem["contrast_gt_35"]["pixel_band_adaptive"]["sr_rate"], rem["contrast_gt_35"]["blind_bot18"]["sr_rate"], rem["contrast_gt_35"]["blind_bot20"]["sr_rate"]),
        ("Synthetic 40×5\n(n = 1,200)", rem["synth_40x5"]["raw"]["sr_rate"], rem["synth_40x5"]["ocr_hybrid_tiled"]["sr_rate"], rem["synth_40x5"]["pixel_band_adaptive"]["sr_rate"], rem["synth_40x5"]["blind_bot18"]["sr_rate"], rem["synth_40x5"]["blind_bot20"]["sr_rate"]),
        ("AmalgaMatch-187\n(n = 1,122)", None, rem["am187_blind"]["ocr_hybrid_tiled"]["sr_rate"], rem["am187_blind"]["pixel_band_adaptive"]["sr_rate"], rem["am187_blind"]["blind_bot18"]["sr_rate"], rem["am187_blind"]["blind_bot20"]["sr_rate"]),
    ]
    xd = np.arange(len(d_groups)) * 1.48
    wd = 0.24
    bar_meta = [
        ("Raw", OI["vermilion"], -2.0 * wd),
        ("Tiled OCR-hybrid", OI["green"], -1.0 * wd),
        ("Adaptive band (24%)", OI["sky"], 0.0),
        ("Blind bottom-18%", OI["navy"], 1.0 * wd),
        ("Blind bottom-20%", OI["gray"], 2.0 * wd),
    ]
    for i, grp in enumerate(d_groups):
        vals = [100.0 * v if v is not None else None for v in grp[1:]]
        # Plot bars and use rotated vertical crisp labels above each bar so ZERO collision is possible!
        for j, ((blbl, bcol, boff), vv) in enumerate(zip(bar_meta, vals)):
            if vv is None:
                # Explicitly mark Raw on AM-187 as "N/A" (A34!)
                ax_d.text(xd[i] + boff, 3.0, "N/A", ha="center", va="bottom", fontsize=5.8, color=OI["gray"], rotation=90, fontweight="bold")
                continue
            ax_d.bar(xd[i] + boff, vv, wd * 0.88, color=bcol, edgecolor=OI["black"], lw=0.45, label=blbl if i == 0 else None)
            ax_d.text(xd[i] + boff, vv + 2.0, f"{vv:.1f}%", ha="center", va="bottom", fontsize=5.9, rotation=90,
                      fontweight="bold" if j == 1 else "normal", color=bcol if j in (0, 1) else OI["black"])

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([g[0] for g in d_groups], fontsize=6.4)
    ax_d.set_ylabel("Accurate registrations ≤ 20 px (%)")
    ax_d.set_ylim(0, 118)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_title("(d) Accuracy across remediation baselines (all 6 matchers)", loc="left", fontsize=7.9)
    ax_d.legend(frameon=True, framealpha=0.95, fontsize=5.5, loc="upper right", ncol=2)
    ax_d.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)

    save_fig(fig, "Fig3_real_vendor_holdout")


# =============================================================================
# FIGURE 4: Post-Remediation Screening & Per-Matcher Held-Out Operating Points — v6 (A3, A5, A27, A31, A41)
# =============================================================================
def make_fig4(v6: dict) -> None:
    v5 = v6["v5"]
    loc = v6["local_v6"]
    fig = plt.figure(figsize=(8.2, 6.95))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.08], width_ratios=[0.96, 1.08], hspace=0.50, wspace=0.35)

    sc5 = v5["arm6_6e"]["screening_5seed"]
    extras = v5["addons"]["arm3_4_extras"]
    dof = loc["statistical_audits"]["dof_norm_rres"]

    det_specs = [
        ("s_inl", "$S_{\\mathrm{inl}}$", "arm6"),
        ("n_inl", "$n_{\\mathrm{inl}}$", "arm6"),
        ("sum_conf", "$\\Sigma$Conf", "dof"),
        ("r_res_dof", "$R_{\\mathrm{res,DoF}}$", "dof"),
        ("neg_rot7", "$E_{7^\\circ}$ (2×)", "arm4"),
        ("neg_crop90", "$E_{90\\%}$ (2×)", "arm4"),
        ("cyc", "$C_{\\mathrm{cyc}}$ (2×)", "arm3"),
        ("g8_max", "$G_{8\\times 8}$", "arm6"),
        ("two_stage_n", "2-stage", "arm6"),
        ("s_g", "$S_g$", "arm6"),
        ("n_inl_g", "$n_{\\mathrm{inl},g}$", "arm6"),
        ("fb_plus_ninlg", "$f_{\\mathrm{b}}+n_{\\mathrm{inl},g}$", "arm6"),
    ]

    # (a) Full-width top heatmap (ALL 6 matchers x 12 scores incl. SigmaConf & R_res,DoF!)
    ax_a = fig.add_subplot(gs[0, 0:2])
    mat = np.full((len(ALL6), len(det_specs)), np.nan)
    for i, bb in enumerate(ALL6):
        d6 = sc5[bb]["am_187"]["detectors"]
        d4 = extras[bb]["cropped_v4"].get("detectors", {})
        d3c = extras[bb]["cropped_v3_cyc"]
        for j, (dk, _, src) in enumerate(det_specs):
            if src == "arm6":
                mat[i, j] = float(d6[dk]["auroc"])
            elif src == "dof":
                mat[i, j] = float(dof[bb]["sum_conf_auroc"] if dk == "sum_conf" else dof[bb]["r_res_dof_auroc"])
            elif src == "arm4" and dk in d4:
                mat[i, j] = float(d4[dk]["auroc"])
            elif src == "arm3" and "auroc" in d3c:
                mat[i, j] = float(d3c["auroc"])

    im_ref = ax_a.imshow(mat, cmap="YlGnBu", vmin=0.45, vmax=1.00, aspect="auto")
    for i in range(len(ALL6)):
        row_max_s = f"{float(np.nanmax(mat[i])):.3f}"
        for j in range(len(det_specs)):
            val = mat[i, j]
            if not np.isfinite(val):
                ax_a.text(j, i, "—", ha="center", va="center", fontsize=6.0, color=OI["gray"])
                continue
            is_max = f"{val:.3f}" == row_max_s
            txt_col = "white" if val >= 0.76 else OI["black"]
            ax_a.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=6.1,
                      fontweight="bold" if is_max else "normal", color=txt_col)
            if is_max:
                ax_a.add_patch(mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#D55E00", lw=1.05))
    ax_a.set_xticks(np.arange(len(det_specs)))
    ax_a.set_xticklabels([lbl for _, lbl, _ in det_specs], rotation=24, ha="right", fontsize=6.6)
    ax_a.set_yticks(np.arange(len(ALL6)))
    ax_a.set_yticklabels([f"{BB_SHORT[b]} ({sc5[b]['am_187']['detectors']['n_inl']['n_pos_mean']:.1f}, {sc5[b]['am_187']['detectors']['n_inl']['n_seeds']}s)" for b in ALL6], fontsize=6.7)
    ax_a.set_title("(a) Post-remediation AmalgaMatch-187 AUROC across all 6 matchers (n = 187 pairs; 5-seed dense means)", loc="left", fontsize=7.9)
    for sp in ax_a.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.5)
    cbar = fig.colorbar(im_ref, ax=ax_a, fraction=0.022, pad=0.02)
    cbar.set_label("AUROC (≤ 20 px)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.3)

    # (b) 5-seed paired ΔAUROC (2-stage minus comparators) with seed×cluster 95% CIs (n = 187, 5 active matchers)
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.axvspan(-0.02, 0.02, color="#E8F5E9", alpha=0.85, zorder=0, label="±0.02 reference band")
    ax_b.axvline(0.0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    y_base = np.arange(len(ACTIVE5))
    comps = [
        ("s_inl", "vs. $S_{\\mathrm{inl}}$", OI["crimson"], "o"),
        ("n_inl", "vs. $n_{\\mathrm{inl}}$", OI["blue"], "s"),
        ("s_g", "vs. $S_g$", OI["orange"], "^"),
        ("n_inl_g", "vs. $n_{\\mathrm{inl},g}$", OI["plum"], "D"),
        ("fb_plus_ninlg", "vs. $f_{\\mathrm{b}}+n_{\\mathrm{inl},g}$", OI["teal"], "v"),
    ]
    offsets = np.linspace(-0.28, 0.28, len(comps))
    for ci, (ck, lbl, col_c, mk) in enumerate(comps):
        pts, los, his = [], [], []
        for bb in ACTIVE5:
            d = sc5[bb]["am_187"]["deltas"]["two_stage_n"][ck]
            pt = d["delta"]
            lo, hi = d["ci95"]
            pts.append(pt)
            los.append(max(0.0, pt - lo))
            his.append(max(0.0, hi - pt))
        ax_b.errorbar(pts, y_base + offsets[ci], xerr=[los, his], fmt=mk, color=col_c,
                      markersize=3.8, elinewidth=0.9, capsize=1.7, label=lbl, zorder=4)
    ax_b.set_yticks(y_base)
    ax_b.set_yticklabels([BB_SHORT[b] for b in ACTIVE5], fontsize=6.7)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("$\\Delta$AUROC (2-stage $-$ comparator, 95% CI)")
    ax_b.set_xlim(-0.085, 0.28)
    ax_b.set_title("(b) Paired score differences (n = 187, 5 active)", loc="left", fontsize=7.8)
    ax_b.legend(frameon=True, framealpha=0.95, fontsize=5.6, loc="lower right")
    ax_b.grid(axis="x", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) Per-matcher held-out AM test (9 subclasses, 5-seed propagated, cluster CIs! NO pooled 96%! A3, A27, A31)
    #     + Strict subclass-disjoint 40x5 Tiled OCR-Hybrid vs Blind-18% operating points!
    ax_c = fig.add_subplot(gs[1, 1])
    t8 = v6["table8_5seed"]["am_test_5seed_ops"]
    e2e_st = v6["arm7_remediation"]["synth_40x5"]["e2e_strict_subclass_disjoint"]["results"]
    bars_spec = []
    for bb, col_b in [
        ("minima_sp_lg", OI["blue"]),
        ("minima_loftr", OI["sky"]),
        ("ma_roma", OI["orange"]),
        ("romav2", OI["purple"]),
        ("minima_roma", OI["vermilion"]),
    ]:
        o = t8[bb]
        prec = o["prec_mean"] or 0.0
        ci = o["prec_ci95_cluster"] or [prec, prec]
        rec = (o["tp_mean"] / max(o["pos_mean"], 1e-6))
        bars_spec.append((f"{BB_SHORT[bb]}\n(AM, n=66)", prec, ci, rec, col_b))
    # Add strict subclass-disjoint 40x5 tiled OCR-hybrid & blind-18% (5 active matchers, n=1,000)
    for k_t, lbl_t, col_t in [
        ("ocr_hybrid_tiled", "40×5 Tiled\n(5 active, n=1k)", OI["green"]),
        ("blind_bot18", "40×5 Bot-18%\n(5 active, n=1k)", OI["gray"]),
    ]:
        r_e = e2e_st[k_t]["active5"]
        p_e = r_e["prec"] or 0.0
        ci_e = r_e["prec_ci95"] or [p_e, p_e]
        bars_spec.append((lbl_t, p_e, ci_e, r_e["recall"], col_t))

    xc = np.arange(len(bars_spec)) * 1.22
    precs = [100.0 * b[1] for b in bars_spec]
    p_lo = [100.0 * max(0.0, b[1] - b[2][0]) for b in bars_spec]
    p_hi = [100.0 * max(0.0, b[2][1] - b[1]) for b in bars_spec]
    recs = [100.0 * b[3] for b in bars_spec]
    cols = [b[4] for b in bars_spec]

    ax_c.bar(xc - 0.21, precs, 0.37, yerr=[p_lo, p_hi], capsize=2.0, error_kw=dict(lw=0.85, ecolor=OI["black"]),
             color=cols, edgecolor=OI["black"], lw=0.45, label="Precision [cluster 95% CI]")
    ax_c.bar(xc + 0.21, recs, 0.37, color=OI["lightgray"], edgecolor=OI["black"], lw=0.45, hatch="///", label="Retained positives (recall)")
    ax_c.axvline(4.5 * 1.22, color=OI["black"], ls=":", lw=0.8)
    for i in range(len(bars_spec)):
        top_p = precs[i] + p_hi[i]
        ax_c.text(xc[i] - 0.21, top_p + 3.2, f"{precs[i]:.0f}%", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI["black"])
        ax_c.text(xc[i] + 0.21, recs[i] + 2.4, f"{recs[i]:.0f}%", ha="center", va="bottom", fontsize=5.8, color=OI["gray"])

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([b[0] for b in bars_spec], rotation=28, ha="right", fontsize=5.7)
    ax_c.set_ylabel("Rate (%)")
    ax_c.set_ylim(0, 138)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_title("(c) Held-out precision (cluster CI) & yield (5%-FPR cutoff)", loc="left", fontsize=7.8)
    ax_c.legend(frameon=True, framealpha=0.95, fontsize=5.6, loc="upper center", ncol=2)
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    save_fig(fig, "Fig4_detector_benchmark")


# =============================================================================
# FIGURE 5: Normalized EBSD Grain Retention (d50,area), 4-Lab LOO, Classical vs Neural, & Cluster-Disjoint Calibration — v6 (A4, A11)
# =============================================================================
def make_fig5(v5: dict, loc: dict) -> None:
    fig = plt.figure(figsize=(8.2, 7.25))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.05], hspace=0.48, wspace=0.35)

    # (a) Normalized EBSD grain-ID retention vs shift / d50,area (ASTM E2627 >=10 px + symmetry, A11!)
    ax_a = fig.add_subplot(gs[0, 0])
    eb = loc["ebsd_area_weighted"]
    specs_eb = [
        ("Manchester_Zr4", "Zr-4 (6/mmm, $d_{50,\\mathrm{area}}$ = 9.08 µm)", OI["blue"], "o", 3.31 / 9.08),
        ("NIST_IN718_s100", "IN718 (m-3m, $d_{50,\\mathrm{area}}$ = 11.17 µm)", OI["vermilion"], "^", 19.8 / 11.17),
        ("NIST_IN625_s200", "IN625 (m-3m, $d_{50,\\mathrm{area}}$ = 17.98 µm)", OI["green"], "s", 19.8 / 17.98),
    ]
    for k, lbl, col_c, mk, one_pct_ratio in specs_eb:
        c = eb[k]["curve"]
        xs = [r["shift_over_d50_area"] for r in c if r["shift_over_d50_area"] <= 2.35]
        ys = [100.0 * r["same_grain_id_iso"] for r in c if r["shift_over_d50_area"] <= 2.35]
        ax_a.plot(xs, ys, marker=mk, markersize=4.0, lw=1.45, color=col_c, label=lbl)
        # Highlight 1%-diagonal operating point on each alloy's curve
        y_1p = np.interp(one_pct_ratio, xs, ys)
        ax_a.scatter([one_pct_ratio], [y_1p], s=42, facecolors="none", edgecolors=col_c, lw=1.35, zorder=6)

    ax_a.axhline(80.0, color=OI["gray"], ls=":", lw=0.9)
    ax_a.text(2.28, 81.5, "80% grain retention ($\\varepsilon \\leq 0.05$–$0.10\\,d_{50,\\mathrm{area}}$)", ha="right", va="bottom", fontsize=5.6, color=OI["gray"])
    ax_a.annotate("1% diag points\n(circled)", xy=(1.10, 8.4), xytext=(1.12, 34),
                  fontsize=5.6, fontweight="bold", color=OI["black"],
                  arrowprops=dict(arrowstyle="->", color=OI["black"], lw=0.8))
    ax_a.text(0.82, 57, "Local ECC refinement:\n• NIST BSE (1% diag): 12/12 → 0.91 px\n• NIST BSE (150 px lock): 0/12\n• EBSD–DIC (0.5%): 0/8 converged",
              fontsize=5.4, color=OI["black"], va="center",
              bbox=dict(boxstyle="square,pad=0.30", facecolor="#F8F9FA", edgecolor="#BBBBBB", lw=0.6))
    ax_a.set_xlabel("Normalized registration error ($\\varepsilon / d_{50,\\mathrm{area}}$)")
    ax_a.set_ylabel("Same ASTM E2627 grain ID (%)")
    ax_a.set_xlim(0, 2.35)
    ax_a.set_ylim(0, 108)
    ax_a.set_title("(a) Master EBSD grain-ID retention curve (3 alloys)", loc="left", fontsize=7.9)
    ax_a.legend(frameon=True, framealpha=0.95, fontsize=5.5, loc="upper right")
    ax_a.grid(color=OI["lightgray"], lw=0.5, zorder=0)
    ax_a.set_axisbelow(True)

    # (b) 4-Lab Planar Homography vs Quadratic (12-DoF) vs Thin-Plate Spline LOO Distortion Decomposition
    ax_b = fig.add_subplot(gs[0, 1])
    loo = v5["addons"]["loo_4labs"]
    lab_specs = [
        ("NIST_BSE_41", "NIST BSE\n(n = 41)"),
        ("Manchester_11", "Manchester\n(n = 11)"),
        ("NTNU_3", "NTNU EBSD\n(n = 3)"),
        ("Weimar_3", "Weimar\n(n = 3)"),
    ]
    xl = np.arange(len(lab_specs))
    wl = 0.25
    v_hom = [loo[k]["hom_loo_med"] for k, _ in lab_specs]
    v_pol = [loo[k]["poly2_loo_med"] for k, _ in lab_specs]
    v_tps = [loo[k]["tps_loo_med"] for k, _ in lab_specs]
    ax_b.bar(xl - wl, v_hom, wl, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Planar homography (8-DoF)")
    ax_b.bar(xl, v_pol, wl, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Quadratic warp (12-DoF)")
    ax_b.bar(xl + wl, v_tps, wl, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Thin-plate spline (TPS)")
    for i in range(len(lab_specs)):
        ax_b.text(xl[i] - wl, v_hom[i] + 0.5, f"{v_hom[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color=OI["vermilion"], fontweight="bold")
        ax_b.text(xl[i] + wl, v_tps[i] + 0.5, f"{v_tps[i]:.1f}", ha="center", va="bottom", fontsize=6.0, color=OI["blue"], fontweight="bold")
    ax_b.annotate("−72% residual\nunder TPS", xy=(2 + wl, v_tps[2] + 1.8), xytext=(0.40, 15.2),
                  fontsize=5.8, fontweight="bold", color=OI["blue"],
                  arrowprops=dict(arrowstyle="->", color=OI["blue"], lw=0.85))
    ax_b.set_xticks(xl)
    ax_b.set_xticklabels([lbl for _, lbl in lab_specs], fontsize=6.4)
    ax_b.set_ylabel("Median LOO residual (source px)")
    ax_b.set_ylim(0, 26.5)
    ax_b.set_title("(b) Four-lab planar vs. non-planar LOO residuals (n = 58)", loc="left", fontsize=7.9)
    ax_b.legend(frameon=True, framealpha=0.95, fontsize=5.6, loc="upper left")
    ax_b.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) External-58 Accuracy (NIST-41 vs CrossModal-17): Classical SIFT & AKAZE vs ALL 6 Neural Matchers
    ax_c = fig.add_subplot(gs[1, 0])
    cl_sa = v5["addons"]["classical_sift_akaze"]
    sc5 = v5["arm6_6e"]["screening_5seed"]
    ces = v5["arm6_6e"]["continuous_errors"]
    methods_c = [("SIFT", "classical", "sift"), ("AKAZE", "classical", "akaze")] + [(BB_SHORT[b], "neural", b) for b in ALL6]
    xc = np.arange(len(methods_c))
    tot_1p, cm_1p, nist_1p, um_lbls = [], [], [], []
    for lbl, kind, key in methods_c:
        if kind == "classical":
            t58 = cl_sa[f"external58__{key}__raw"]["sr1p"]
            n_nist = min(41, t58)
            n_cm = max(0, t58 - n_nist)
            tot_1p.append(t58); nist_1p.append(n_nist); cm_1p.append(n_cm); um_lbls.append("")
        else:
            t58 = sc5[key]["ext_58"]["detectors"]["n_inl"]["n_pos_mean"]
            n_cm = sc5[key]["crossmodal_17"]["detectors"]["n_inl"]["n_pos_mean"]
            n_nist = max(0.0, t58 - n_cm)
            tot_1p.append(t58); nist_1p.append(n_nist); cm_1p.append(n_cm)
            med_u = ces[key].get("ext_58", {}).get("med_um")
            um_lbls.append(f"{med_u:.2f}µm" if med_u is not None else "")

    ax_c.bar(xc, nist_1p, 0.58, color=OI["slate"], edgecolor=OI["black"], lw=0.45, label="NIST BSE–BSE (of 41)")
    ax_c.bar(xc, cm_1p, 0.58, bottom=nist_1p, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="CrossModal-17 (of 17)")
    for i in range(len(methods_c)):
        lbl_top = f"{tot_1p[i]:.0f}\n{um_lbls[i]}" if um_lbls[i] else f"{tot_1p[i]:.0f}"
        ax_c.text(xc[i], tot_1p[i] + 1.2, lbl_top, ha="center", va="bottom", fontsize=5.6, fontweight="bold")
    ax_c.axvline(1.5, color=OI["black"], ls=":", lw=0.85)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([m[0] for m in methods_c], rotation=28, ha="right", fontsize=6.2)
    ax_c.set_ylabel("Accurate pairs at 1% diag (of 58)")
    ax_c.set_ylim(0, 72)
    ax_c.set_title("(c) External-58 accuracy (n = 58; median µm above bars)", loc="left", fontsize=7.9)
    ax_c.legend(frameon=True, framealpha=0.95, fontsize=5.6, loc="upper left")
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    # (d) Strictly Cluster-Disjoint Calibration: External-58 (high base rate) vs AmalgaMatch-187 (low base rate) — A4!
    ax_d = fig.add_subplot(gs[1, 1])
    cd = loc["cluster_disjoint_calibration"]
    # Plot median + P10 lower tail for representative sparse (MINIMA-SP+LG) and dense (MA-RoMa) across both cohorts!
    ns_ext = [5, 10, 15, 20, 30]
    ns_am = [10, 20, 40, 60, 90]
    for bb, col_b, mk, nm in [("minima_sp_lg", OI["blue"], "o", "MINIMA-SP+LG"), ("ma_roma", OI["vermilion"], "^", "MA-RoMa")]:
        ex_med = [100.0 * cd["external_58"][bb][str(n)]["prec_med"] for n in ns_ext]
        ex_p10 = [100.0 * cd["external_58"][bb][str(n)]["prec_p10"] for n in ns_ext]
        ax_d.plot(ns_ext, ex_med, marker=mk, lw=1.55, markersize=4.2, color=col_b, label=f"Ext-58 (high base): {nm}")
        ax_d.fill_between(ns_ext, ex_p10, ex_med, color=col_b, alpha=0.14)

        am_med = [100.0 * cd["amalgamatch_187"][bb][str(n)]["prec_med"] for n in ns_am]
        am_p10 = [100.0 * cd["amalgamatch_187"][bb][str(n)]["prec_p10"] for n in ns_am]
        ax_d.plot(ns_am, am_med, marker=mk, lw=1.45, ls="--", markersize=4.0, color=col_b, label=f"AM-187 (low base): {nm}")
        ax_d.fill_between(ns_am, am_p10, am_med, color=col_b, alpha=0.09)

    ax_d.axhline(85.0, color=OI["black"], ls=":", lw=0.9, label="85% target precision")
    ax_d.text(62, 92.5, "Ext-58 (base 79–86%):\nN = 15 reaches 94–100% med.", fontsize=5.5, color=OI["blue"], fontweight="bold", ha="center",
              bbox=dict(boxstyle="square,pad=0.25", facecolor="white", edgecolor="#CCE5FF", lw=0.6))
    ax_d.text(56, 29.0, "AM-187 (base 16–31%, 19 clusters): N = 20–60 fails target\n(P10 = 29–60%, 26–47% abstain); shaded = P10 to median",
              fontsize=5.4, color="#7A1C00", ha="center",
              bbox=dict(boxstyle="square,pad=0.26", facecolor="#FFF5F2", edgecolor="#F5C6CB", lw=0.6))
    ax_d.set_xlabel("Labeled target calibration pairs (N, cluster-disjoint)")
    ax_d.set_ylabel("Held-out precision: median & P10 (%)")
    ax_d.set_xticks([10, 20, 40, 60, 90])
    ax_d.set_ylim(18, 106)
    ax_d.set_title("(d) Cluster-disjoint calibration: high- vs. low-yield batches", loc="left", fontsize=7.9)
    ax_d.legend(frameon=True, framealpha=0.95, fontsize=5.2, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    ax_d.grid(color=OI["lightgray"], lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)

    save_fig(fig, "Fig5_external_transfer")


# =============================================================================
# SUPPLEMENTARY FIGURE S1: 5-Seed Stochasticity & Border-Gate False Rejections — v6 (A5, A9)
# =============================================================================
def make_figs1(v5: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.5))

    sh = v5["addons"]["sham_5seed"]
    dense_list = ["ma_roma", "romav2", "minima_roma"]
    xs = np.arange(len(dense_list)) * 1.32
    w = 0.30
    r_id = [100 * sh[b]["sham_identical"]["mean_flip_rate"] for b in dense_list]
    r_cr = [100 * sh[b]["sham_crop"]["mean_flip_rate"] for b in dense_list]
    r_in = [100 * sh[b]["sham_inpaint"]["mean_flip_rate"] for b in dense_list]
    ax1.bar(xs - w, r_id, w * 0.88, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="Identical input (seed-only)")
    ax1.bar(xs, r_cr, w * 0.88, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Sham crop (8.6%)")
    ax1.bar(xs + w, r_in, w * 0.88, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Sham noise fill (8.6%)")
    for i in range(len(dense_list)):
        ax1.text(xs[i] - w, r_id[i] + 0.6, f"{r_id[i]:.1f}%", ha="center", va="bottom", fontsize=6.0)
        ax1.text(xs[i] - 0.01, r_cr[i] + 0.6, f"{r_cr[i]:.1f}%", ha="center", va="bottom", fontsize=6.0, color=OI["blue"])
        ax1.text(xs[i] + w + 0.02, r_in[i] + 0.6, f"{r_in[i]:.1f}%", ha="center", va="bottom", fontsize=6.0, color="#8A5200")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([BB_SHORT[b] for b in dense_list], fontsize=7.0)
    ax1.set_ylabel("Mean outcome change vs. seed 0 (%)")
    ax1.set_ylim(0, 26)
    ax1.set_title("(a) Five-seed variance on bar-free sham pairs (n = 20)", loc="left", fontsize=7.8)
    ax1.legend(frameon=True, fontsize=5.8, loc="upper right")
    ax1.grid(axis="y", color=OI["lightgray"], lw=0.5)
    ax1.set_axisbelow(True)

    # (b) Edge-feature false rejections across border-gate widths & collinearity (n = 118 accurate fits on 24 edge pairs)
    no_raw = v5["arm6_6a_real"]["by_split_treatment"]["all6"]["non_overlapping"]["raw"]
    ec = v5["arm6_6b_cgt_edge"]["edge_controls"]["all6"]
    gates = [
        ("$f_{\\mathrm{b},12}$", 100.0 * no_raw["gate_fb12_on_union"] / max(1, no_raw["union"]), 100.0 * ec["fb12_false_rej_rate"]),
        ("$f_{\\mathrm{b},15}$", 100.0 * no_raw["gate_fb15_on_union"] / max(1, no_raw["union"]), 100.0 * ec["fb15_false_rej_rate"]),
        ("$f_{\\mathrm{b},18}$", 100.0 * no_raw["gate_fb18_on_union"] / max(1, no_raw["union"]), 100.0 * ec["fb18_false_rej_rate"]),
        ("$f_{\\mathrm{b},20}$", 100.0 * no_raw["gate_fb20_on_union"] / max(1, no_raw["union"]), 100.0 * ec["fb20_false_rej_rate"]),
        ("Collin.\n(<0.04)", 100.0 * no_raw["gate_collin04_on_union"] / max(1, no_raw["union"]), 100.0 * ec["collin04_false_rej_rate"]),
    ]
    xg = np.arange(len(gates))
    wg = 0.35
    ax2.bar(xg - wg / 2, [g[1] for g in gates], wg, color=OI["teal"], edgecolor=OI["black"], lw=0.45, label="Trigger rate on raw non-ov. locks (n = 96)")
    ax2.bar(xg + wg / 2, [g[2] for g in gates], wg, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="False rejection on edge controls (n = 118)")
    for i, g in enumerate(gates):
        ax2.text(xg[i] - wg / 2, g[1] + 1.8, f"{g[1]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=OI["teal"], fontweight="bold")
        ax2.text(xg[i] + wg / 2, g[2] + 1.8, f"{g[2]:.0f}%", ha="center", va="bottom", fontsize=6.0, color=OI["vermilion"], fontweight="bold")
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in gates], fontsize=6.6)
    ax2.set_ylabel("Rate (%)")
    ax2.set_ylim(0, 136)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_title("(b) Border-gate triggers vs. edge-control false rejections", loc="left", fontsize=7.8)
    ax2.legend(frameon=True, fontsize=5.6, loc="upper center")
    ax2.grid(axis="y", color=OI["lightgray"], lw=0.5)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    save_fig(fig, "FigS1_seed_and_ablation")


# =============================================================================
# SUPPLEMENTARY FIGURE S2: Pre-Specified LTT Failure & Decoupled Threshold Envelope — v6 (A18, A29, A30)
# =============================================================================
def make_figs2(v5: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.65))

    sc = v5["addons"]["ltt_calibration"]
    labels = ["MA-RoMa\nLOGO 20 px", "MINIMA-RoMa\nLOGO 20 px", "MA-RoMa\nLOGO 1%", "MINIMA-RoMa\nLOGO 1%", "MINIMA-RoMa\nScene 50/50"]
    covs = [
        100 * sc["ma_roma"]["logo_20px_a10"]["cov"],
        100 * sc["minima_roma"]["logo_20px_a10"]["cov"],
        100 * sc["ma_roma"]["logo_1pct_a10"]["cov"],
        100 * sc["minima_roma"]["logo_1pct_a10"]["cov"],
        100 * (sc["minima_roma"]["in_domain_scene_splits_1pct_a10"]["mean_cov"] or 0.0),
    ]
    errs = [
        0.0,
        100 * (sc["minima_roma"]["logo_20px_a10"]["err"] or 0.0),
        100 * (sc["ma_roma"]["logo_1pct_a10"]["err"] or 0.0),
        100 * (sc["minima_roma"]["logo_1pct_a10"]["err"] or 0.0),
        100 * (sc["minima_roma"]["in_domain_scene_splits_1pct_a10"]["mean_err"] or 0.0),
    ]
    x = np.arange(len(labels))
    ax1.bar(x - 0.19, covs, 0.35, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Coverage (%)")
    ax1.bar(x + 0.19, errs, 0.35, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Accepted error (%)")
    ax1.axhline(10.0, color=OI["black"], ls="--", lw=0.9, label="Target \u03b1 = 10%")
    for i in range(len(labels)):
        if covs[i] == 0:
            ax1.text(x[i], 2.5, "Abstained\n(n < 29)", ha="center", va="bottom", fontsize=5.6, color=OI["gray"])
        else:
            ax1.text(x[i] - 0.19, covs[i] + 1.2, f"{covs[i]:.1f}%", ha="center", va="bottom", fontsize=5.7, color=OI["blue"])
            ax1.text(x[i] + 0.19, errs[i] + 1.2, f"{errs[i]:.1f}%", ha="center", va="bottom", fontsize=5.7, color=OI["vermilion"], fontweight="bold",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.25), zorder=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=6.1)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 60)
    ax1.set_title("(a) Pre-specified LTT transfer (n = 187; \u03b1 = 0.10)", loc="left", fontsize=7.6)
    ax1.legend(frameon=True, fontsize=5.6, loc="upper right")
    ax1.grid(axis="y", color=OI["lightgray"], lw=0.5)
    ax1.set_axisbelow(True)

    # (b) Oracle precision-recall envelope for decoupled tau_fit x tau_QC across 5 active matchers (A18, A30!)
    dtau = v5["arm6_6e"]["decoupled_tau_yield"]
    cfg_specs = [
        ("t5p5__coupled", "5.5 px\ncoupled"),
        ("t2mpx__coupled", "2 mat.px\ncoupled"),
        ("t03pct__coupled", "0.3% d.\ncoupled"),
        ("t03pct__qc5p5", "0.3% fit /\n5.5 QC"),
        ("t03pct__qc2mpx", "0.3% fit /\n2 mat.px QC"),
    ]
    xt = np.arange(len(cfg_specs))
    cols_m = [OI["blue"], OI["green"], OI["orange"], OI["purple"], OI["vermilion"]]
    for bb, cc in zip(ACTIVE5, cols_m):
        ys = [dtau[bb]["am_187"][ck]["yield_tp_mean"] for ck, _ in cfg_specs]
        ax2.plot(xt, ys, marker="o", lw=1.45, markersize=4.2, color=cc, label=BB_SHORT[bb])
    ax2.set_xticks(xt)
    ax2.set_xticklabels([lbl for _, lbl in cfg_specs], fontsize=6.0)
    ax2.set_xlabel("Fitting vs. QC threshold ($\\tau_{\\mathrm{fit}}$ / $\\tau_{\\mathrm{QC}}$)")
    ax2.set_ylabel("Oracle-envelope TP at ≥ 85% prec.")
    ax2.set_ylim(2, 38)
    ax2.set_title("(b) Decoupled $\\tau$ envelope (5 active matchers, n = 187)", loc="left", fontsize=7.6)
    ax2.legend(frameon=True, fontsize=5.5, loc="upper left", ncol=2)
    ax2.grid(color=OI["lightgray"], lw=0.5)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    save_fig(fig, "FigS2_ltt_and_tau")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", help="Comma-separated subset: fig1,fig2,fig3,fig4,fig5,figs1,figs2 or all")
    args = ap.parse_args()
    want = set(args.only.lower().split(",")) if args.only.lower() != "all" else {"fig1", "fig2", "fig3", "fig4", "fig5", "figs1", "figs2"}

    setup_rc()
    ledger = json.loads((ROOT / "results" / "immi_numbers.json").read_text(encoding="utf-8"))
    v6_p = ROOT / "results" / "immi_v6_reanalysis.json"
    v6 = json.loads(v6_p.read_text(encoding="utf-8")) if v6_p.is_file() else None
    v5 = v6["v5"] if v6 else json.loads((ROOT / "results" / "immi_v5_reanalysis.json").read_text(encoding="utf-8"))
    loc = v6["local_v6"] if v6 else json.loads((ROOT / "results" / "arm7" / "v6_local_diagnostics.json").read_text(encoding="utf-8"))

    if "fig1" in want:
        make_fig1(ledger)
    if "fig2" in want:
        assert v6 is not None, "Fig 2 requires results/immi_v6_reanalysis.json"
        make_fig2(v6)
    if "fig3" in want:
        assert v6 is not None, "Fig 3 requires results/immi_v6_reanalysis.json"
        make_fig3(v6)
    if "fig4" in want:
        assert v6 is not None, "Fig 4 requires results/immi_v6_reanalysis.json"
        make_fig4(v6)
    if "fig5" in want:
        make_fig5(v5, loc)
    if "figs1" in want:
        make_figs1(v5)
    if "figs2" in want:
        make_figs2(v5)


if __name__ == "__main__":
    main()
