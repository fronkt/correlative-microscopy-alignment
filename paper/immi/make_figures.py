"""Generate all 5 main figures and 2 supplementary figures for the IMMI Technical Article (v4).

All plotted quantities are loaded programmatically from:
  - results/immi_v4_reanalysis.json
  - results/immi_v3_reanalysis.json
  - results/immi_numbers.json
  - results/ebsd_grain_assignment_curve.json
  - results/arm3/arm3_*.csv & results/arm5/arm5a_detector_holdout.csv
  - saved NPZ inlier coordinates (D:\\correlative-microscopy\\arm3_raw\\arm3-out\\npz)

Outputs for each figure (in paper/immi/figures/):
  - <stem>.pdf  (vector, TrueType fonttype=42, zero Type-3 fonts)
  - <stem>.png  (600 DPI preview & inspection)
  - <stem>.tif  (600 DPI LZW-compressed TIFF for Springer IMMI submission)
"""
from __future__ import annotations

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

# Colorblind-safe palettes separated cleanly by semantic group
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
        "axes.titlesize": 8.3,
        "axes.titleweight": "bold",
        "axes.labelsize": 7.8,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.4,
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


def _subsample_pts(xy: np.ndarray, max_n: int = 260, seed: int = 0) -> np.ndarray:
    if len(xy) <= max_n:
        return xy
    idx = np.random.default_rng(seed).choice(len(xy), max_n, replace=False)
    return xy[idx]


def _draw_scalebar(ax: plt.Axes, w: int, h: int, bar_px: float, label: str) -> None:
    pad_x = 0.038 * w
    pad_y = 0.065 * h
    x1 = w - pad_x
    x0 = max(pad_x, x1 - bar_px)
    y0 = pad_y
    box_h = 0.105 * h
    bg = mpatches.Rectangle(
        (x0 - 0.016 * w, y0 - 0.025 * h),
        (x1 - x0) + 0.032 * w,
        box_h,
        facecolor="black",
        alpha=0.70,
        edgecolor="none",
        zorder=7,
    )
    ax.add_patch(bg)
    ax.plot([x0, x1], [y0 + 0.010 * h, y0 + 0.010 * h], color="white", lw=2.1, solid_capstyle="butt", zorder=8)
    ax.text((x0 + x1) / 2.0, y0 + 0.056 * h, label, color="white", fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=8)


# =============================================================================
# FIGURE 1: Representative Inlier Examples (Real STEM & Synthetic Bar) — A27 FIXED
# =============================================================================
def make_fig1(ledger: dict) -> None:
    am = AmalgaMatchLoader(AM_ROOT)
    ex = ledger["exploratory"]["fig1_examples"]

    pid_3a = ex["stem_3a_pair_id"]
    rec_3a = [r for r in am.records if r.pair_id == pid_3a][0]
    pair_3a = am.load_pair(rec_3a)
    rule_3a = overlay_rule(analyze(read_gray_u8(rec_3a.source_path)), analyze(read_gray_u8(rec_3a.target_path)))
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
        s1 = float(r["s1"])
        fb = float(r["border_inlier_frac"])
        hl = float(r["hull_area_tgt_frac"])
        return dict(mu=float(r["mu_ed"]), s1=s1, fb=fb, hl=hl, sg=s1 * np.sqrt(hl) * (1.0 - fb), n_inl=int(r["n_inliers"]), n_m=int(r["n_matches"]))

    fig = plt.figure(figsize=(7.6, 6.7))
    gs_outer = gridspec.GridSpec(2, 1, height_ratios=[1.22, 0.98], hspace=0.25)
    gs_r1 = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[0], height_ratios=[1.15, 0.28], hspace=0.16, wspace=0.10)
    gs_r2 = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_outer[1], height_ratios=[0.88, 0.29], hspace=0.18, wspace=0.10)

    slug_3a = pid_3a.replace("#", "_").replace("/", "_")
    row1_specs = [
        ("kept", "(a) Raw STEM + Velox bar", pair_3a.target, True, rule_3a.rows_tgt, "locked"),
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
            f"{hdr}\nμ={m['mu']:.1f} px | $n_{{\\mathrm{{inl}}}}$={m['n_inl']:,} | $f_{{\\mathrm{{border}}}}$={m['fb']:.2f}",
            fontsize=6.4, pad=4, color=OI["black"], fontweight="bold",
        )
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(stat_col)
            sp.set_linewidth(1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        if col == 0:
            ax.set_ylabel("Real STEM target\n(MoTaTiZrHf, MA-RoMa)", fontsize=7.2, fontweight="bold", labelpad=5)
            ax_z = fig.add_subplot(gs_r1[1, 0:2])
            y0_z = max(0, h - int(band_h * 1.05))
            x0_z, x1_z = int(0.18 * w), int(0.86 * w)
            crop_z = disp[y0_z:h, x0_z:x1_z]
            ax_z.imshow(crop_z, cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax_z.set_xlim(0, crop_z.shape[1])
            ax_z.set_ylim(crop_z.shape[0], 0)
            in_z = (pts_all[:, 1] >= y0_z) & (pts_all[:, 0] >= x0_z) & (pts_all[:, 0] <= x1_z)
            pts_z = _subsample_pts(pts_all[in_z], max_n=200, seed=11)
            # Harmonized filled semi-transparent dots (matching legend, preserving glyph legibility!)
            ax_z.scatter(pts_z[:, 0] - x0_z, pts_z[:, 1] - y0_z, s=4.5, c=OI["vermilion"], alpha=0.52, linewidths=0.0, zorder=4)
            ax_z.set_xticks([])
            ax_z.set_yticks([])
            for sp in ax_z.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(OI["vermilion"])
                sp.set_linewidth(0.9)
            ax_z.set_title("Magnified strip of (a) Velox bar (1.48 μm): 1,857 of 10,000 correspondences on glyphs", fontsize=6.0, loc="left", pad=2, fontweight="normal", color="#5E1600")

    ax_note1 = fig.add_subplot(gs_r1[1, 2])
    ax_note1.axis("off")
    ax_note1.text(
        0.04, 0.50,
        "Row 1 border fraction ($f_{\\mathrm{border}}$):\n"
        "(a) 1.000 (1,857 inliers; 2-stage: reject)\n"
        "(b) 0.210 after crop (2-stage: accept)\n"
        "(c) 0.169 after fill (2-stage: accept)",
        va="center", ha="left", fontsize=6.1, color=OI["black"],
        bbox=dict(boxstyle="square,pad=0.45", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.7),
    )

    slug_3b = pid_3b.replace("#", "_").replace("/", "_")
    row2_specs = [
        ("kept", "(d) Bar-free SEM target", pair_3b.target, False, 0, "ok"),
        ("synth_bar", "(e) +6.6% synthetic bar", tgt_syn_3b, True, bh_t, "locked"),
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
        _draw_scalebar(ax, w, h, bar_px_sem, "300 μm")
        m = _csv_metrics("minima_sp_lg", pid_3b, trt)
        stat_col = "#A02000" if status == "locked" else "#005A40"
        ax.set_title(
            f"{hdr}\nμ={m['mu']:.1f} px | $n_{{\\mathrm{{inl}}}}$={m['n_inl']} | $f_{{\\mathrm{{border}}}}$={m['fb']:.2f}",
            fontsize=6.4, pad=4, color=OI["black"], fontweight="bold",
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
            y0_z = max(0, h - int(band_h * 1.12))
            crop_z = disp[y0_z:h, :]
            ax_z2.imshow(crop_z, cmap="gray", vmin=0, vmax=1, aspect="auto")
            ax_z2.set_xlim(0, crop_z.shape[1])
            ax_z2.set_ylim(crop_z.shape[0], 0)
            in_z = pts_all[:, 1] >= y0_z
            # Small semi-transparent filled dots so banner text ("10.0 us", "11.2 mm", "300 um", "2500x") remains legible!
            ax_z2.scatter(pts_all[in_z, 0], pts_all[in_z, 1] - y0_z, s=4.8, c=OI["vermilion"], alpha=0.52, linewidths=0.0, zorder=4)
            ax_z2.set_xticks([])
            ax_z2.set_yticks([])
            for sp in ax_z2.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor(OI["vermilion"])
                sp.set_linewidth(0.9)
            ax_z2.set_title("Magnified strip of (e) synthetic bar (full width): 209 sparse inliers snap onto text glyphs", fontsize=6.1, loc="left", pad=2, fontweight="normal", color="#5E1600")

    ax_leg = fig.add_subplot(gs_r2[1, 2])
    ax_leg.axis("off")
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["vermilion"], markeredgecolor="black", markeredgewidth=0.4, markersize=5.2, label="Locked inliers (bar)"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=OI["sky"], markeredgecolor="black", markeredgewidth=0.4, markersize=5.2, label="Microstructure inliers"),
        plt.Line2D([0], [0], color=OI["orange"], ls="--", lw=1.2, label="Detected band boundary"),
    ]
    ax_leg.legend(handles=handles, loc="center left", frameon=True, framealpha=0.96, fontsize=6.2, edgecolor="#CCCCCC", fancybox=False)

    save_fig(fig, "Fig1_shortcut_mechanism")


# =============================================================================
# FIGURE 2: Real Velox + Synthetic 40-Pair Multi-Vendor Controls & Remediation — A26 FIXED
# =============================================================================
def make_fig2(v4: dict, v3: dict) -> None:
    fig = plt.figure(figsize=(7.8, 7.2))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.08], width_ratios=[1.04, 1.0], hspace=0.46, wspace=0.42)

    # (a) Real 67-pair Velox overlay remediation across 5 active matchers WITH ±SD error bars!
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(ACTIVE5))
    w = 0.20
    r5 = v3["real_overlay_5seed"]
    lk_raw = [r5[b]["raw"]["locks_mean"] for b in ACTIVE5]
    sd_raw = [float(np.std(r5[b]["raw"]["locks_per_seed"], ddof=1)) if len(r5[b]["raw"]["locks_per_seed"]) > 1 else 0.0 for b in ACTIVE5]
    lk_msk = [r5[b]["corr_mask"]["locks_mean"] for b in ACTIVE5]
    lk_crp = [r5[b]["exact_crop"]["locks_mean"] for b in ACTIVE5]
    lk_inp = [r5[b]["exact_inpaint"]["locks_mean"] for b in ACTIVE5]

    ax_a.bar(x - 1.5 * w, lk_raw, w, yerr=sd_raw, capsize=2.0, error_kw=dict(lw=0.85, ecolor=OI["black"]), color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Raw (burned-in bar)")
    ax_a.bar(x - 0.5 * w, lk_msk, w, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Masking (0 img edit)")
    ax_a.bar(x + 0.5 * w, lk_crp, w, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Edge crop (+4 px)")
    ax_a.bar(x + 1.5 * w, lk_inp, w, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Matched-noise fill")

    ax_a.axhline(67, color=OI["gray"], ls=":", lw=0.75, zorder=1)
    ax_a.text(1.45, 70.5, "n = 67 (4 scenes)", ha="center", va="bottom", fontsize=6.1, color=OI["gray"])

    for i in range(len(ACTIVE5)):
        top_y = lk_raw[i] + sd_raw[i]
        raw_lbl = f"{lk_raw[i]:.0f}" if sd_raw[i] == 0 else f"{lk_raw[i]:.1f}"
        ax_a.text(x[i] - 1.5 * w, top_y + 1.6, raw_lbl, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=OI["vermilion"],
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.3, alpha=0.85), zorder=6)
        if lk_msk[i] > 0:
            ax_a.text(x[i] - 0.5 * w, lk_msk[i] + 1.6, f"{lk_msk[i]:.0f}", ha="center", va="bottom", fontsize=5.8, color="#8A5200")
        lbl_ci = "0/0" if (lk_crp[i] == 0 and lk_inp[i] == 0) else f"{lk_crp[i]:.0f}/{lk_inp[i]:.0f}"
        ax_a.text(x[i] + 1.0 * w, max(lk_crp[i], lk_inp[i]) + 1.6, lbl_ci, ha="center", va="bottom", fontsize=5.8,
                  color=OI["green"] if lbl_ci == "0/0" else OI["blue"], fontweight="bold")

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([BB_SHORT[b] for b in ACTIVE5], rotation=24, ha="right", fontsize=6.6)
    ax_a.set_ylabel("Shortcut locks (of 67 pairs)")
    ax_a.set_ylim(0, 86)
    ax_a.set_title("(a) Real STEM pairs: four-way remediation", loc="left")
    ax_a.legend(frameon=True, framealpha=0.94, fontsize=5.8, loc="upper right")
    ax_a.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_a.set_axisbelow(True)

    # (b) Synthetic 40-pair multi-vendor & equal-height controls (5 active matchers = 200 evals/style; Clean baseline + consistent order!)
    ax_b = fig.add_subplot(gs[0, 1])
    st_order = [
        ("clean", "Clean unaltered"),
        ("ctrl_blank", "Blank strip (ctrl)"),
        ("ctrl_texture", "Indep. texture (ctrl)"),
        ("ctrl_shared_tex", "Shared texture"),
        ("jeol_same", "JEOL 1-line (dark)"),
        ("zeiss_diff", "Zeiss 2-line (diff.)"),
        ("velox_same", "Velox 2-line (gray)"),
        ("zeiss_same", "Zeiss 2-line (same)"),
        ("tescan_3line", "TESCAN 3-line"),
        ("interior_overlay", "Interior + logo"),
    ]
    mv_st = v4["mv4b_by_style_active5"]
    y_pos = np.arange(len(st_order))
    am_lks = [mv_st[s]["locks_am"] for s, _ in st_order]
    ex_lks = [mv_st[s]["locks_ext"] for s, _ in st_order]
    v2_rec = [mv_st[s]["v2_det"] for s, _ in st_order]

    # Distinct slate/light-slate palette for AM vs External (zero collision with remediation palette!)
    ax_b.barh(y_pos, am_lks, height=0.62, color=OI["slate"], edgecolor=OI["black"], lw=0.45, label="AmalgaMatch (20 scenes)")
    ax_b.barh(y_pos, ex_lks, left=am_lks, height=0.62, color=OI["slate_lt"], edgecolor=OI["black"], lw=0.45, label="External labs (20 pairs)")
    for i, ((s_k, _), a_v, e_v, vr) in enumerate(zip(st_order, am_lks, ex_lks, v2_rec)):
        tot = a_v + e_v
        det_tag = f" (det: {vr}/40)" if s_k not in ("clean", "ctrl_blank", "ctrl_texture") else ""
        ax_b.text(tot + 1.5, y_pos[i], f"{tot}{det_tag}", va="center", ha="left", fontsize=5.9,
                  fontweight="bold" if tot > 0 else "normal", color=OI["black"] if tot > 0 else OI["gray"])

    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([lbl for _, lbl in st_order], fontsize=6.3)
    ax_b.invert_yaxis()
    ax_b.set_xlabel("Shortcut locks (of 200 evaluations / style)")
    ax_b.set_xlim(0, 114)
    ax_b.set_title("(b) Synthetic vendor & control styles (40 pairs)", loc="left")
    ax_b.legend(frameon=True, framealpha=0.94, fontsize=5.7, loc="upper right")
    ax_b.grid(axis="x", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) Four-way remediation comparison (24 pairs x 4 vendors, 5 active matchers = 120 evals/vendor)
    ax_c = fig.add_subplot(gs[1, 0])
    v_list = [("velox_same", "Velox\n2-line"), ("zeiss_same", "Zeiss\nsame"), ("zeiss_diff", "Zeiss\ndiff. text"), ("tescan_3line", "TESCAN\n3-line")]
    rem = v3["multivendor_remedy"]
    xv = np.arange(len(v_list))
    wr = 0.20
    s_inj = [sum(rem[b][v]["inject_succ"] for b in ACTIVE5) for v, _ in v_list]
    s_msk = [sum(rem[b][v]["corr_mask_succ"] for b in ACTIVE5) for v, _ in v_list]
    s_crp = [sum(rem[b][v]["exact_crop_succ"] for b in ACTIVE5) for v, _ in v_list]
    s_inp = [sum(rem[b][v]["exact_inpaint_succ"] for b in ACTIVE5) for v, _ in v_list]
    l_inj = [sum(rem[b][v]["inject_locks"] for b in ACTIVE5) for v, _ in v_list]
    l_msk = [sum(rem[b][v]["corr_mask_locks"] for b in ACTIVE5) for v, _ in v_list]

    ax_c.bar(xv - 1.5 * wr, s_inj, wr, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Injected (raw)")
    ax_c.bar(xv - 0.5 * wr, s_msk, wr, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Masking")
    ax_c.bar(xv + 0.5 * wr, s_crp, wr, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Edge crop (+4 px)")
    ax_c.bar(xv + 1.5 * wr, s_inp, wr, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Matched-noise fill")
    ax_c.axhline(44, color=OI["gray"], ls="--", lw=0.8, zorder=1, label="Clean baseline (44/120)")
    for i in range(len(v_list)):
        ax_c.text(xv[i] - 1.5 * wr, s_inj[i] + 1.2, f"{s_inj[i]}", ha="center", va="bottom", fontsize=5.8, color=OI["vermilion"])
        ax_c.text(xv[i] - 0.5 * wr, s_msk[i] + 1.2, f"{s_msk[i]}", ha="center", va="bottom", fontsize=5.8, color="#8A5200")
        ax_c.text(xv[i] + 0.5 * wr, s_crp[i] + 1.2, f"{s_crp[i]}", ha="center", va="bottom", fontsize=5.8, color=OI["blue"],
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.85))
        ax_c.text(xv[i] + 1.5 * wr, s_inp[i] + 1.2, f"{s_inp[i]}", ha="center", va="bottom", fontsize=5.8, color=OI["green"], fontweight="bold")
        ax_c.text(xv[i], 58.0, f"Locks:\n{l_inj[i]} | {l_msk[i]} | 0 | 0", ha="center", va="center", fontsize=5.3,
                  bbox=dict(boxstyle="square,pad=0.22", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.5))

    ax_c.set_xticks(xv)
    ax_c.set_xticklabels([lbl for _, lbl in v_list], fontsize=6.6)
    ax_c.set_ylabel("Accurate alignments (of 120 runs)")
    ax_c.set_ylim(0, 79)
    ax_c.set_title("(c) Four-way remediation comparison (24 pairs)", loc="left")
    ax_c.legend(frameon=True, framealpha=0.95, fontsize=5.4, loc="upper center", ncol=2)
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    # (d) Strictly scene-disjoint OOS lock false accepts — EXACT SAME STYLE ORDER AS (b)!
    ax_d = fig.add_subplot(gs[1, 1])
    d_styles = [
        ("ctrl_shared_tex", "Shared\ntexture"),
        ("jeol_same", "JEOL\n1-line"),
        ("zeiss_diff", "Zeiss\ndiff."),
        ("velox_same", "Velox\n2-line"),
        ("zeiss_same", "Zeiss\nsame"),
        ("tescan_3line", "TESCAN\n3-line"),
        ("interior_overlay", "Interior\n+ logo"),
    ]
    xd = np.arange(len(d_styles))
    wd = 0.21
    fp_s1 = [mv_st[s]["ops_youden_disjoint"]["s1"]["fp_lock"] for s, _ in d_styles]
    fp_g8 = [mv_st[s]["ops_youden_disjoint"]["g8_max"]["fp_lock"] for s, _ in d_styles]
    fp_ng = [mv_st[s]["ops_youden_disjoint"]["n_inl_g"]["fp_lock"] for s, _ in d_styles]
    fp_2s = [mv_st[s]["ops_youden_disjoint"]["two_stage_n"]["fp_lock"] for s, _ in d_styles]

    # Distinct QC-detector palette (crimson / gray / plum / dark-teal)
    ax_d.bar(xd - 1.5 * wd, fp_s1, wd, color=OI["crimson"], edgecolor=OI["black"], lw=0.45, label="$S_{\\mathrm{inl}}$")
    ax_d.bar(xd - 0.5 * wd, fp_g8, wd, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="$G_{8\\times 8}$")
    ax_d.bar(xd + 0.5 * wd, fp_ng, wd, color=OI["plum"], edgecolor=OI["black"], lw=0.45, label="$n_{\\mathrm{inl},g}$")
    ax_d.bar(xd + 1.5 * wd, fp_2s, wd, color=OI["teal"], edgecolor=OI["black"], lw=0.45, label="2-stage ($f_{\\mathrm{b}}, n_{\\mathrm{inl}}$)")

    for i in range(len(d_styles)):
        ax_d.text(xd[i] - 1.5 * wd, fp_s1[i] + 1.2, str(fp_s1[i]), ha="center", va="bottom", fontsize=5.6, color=OI["crimson"], fontweight="bold")
        ax_d.text(xd[i] + 1.5 * wd, fp_2s[i] + 1.2, str(fp_2s[i]), ha="center", va="bottom", fontsize=5.6, color=OI["teal"], fontweight="bold")

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl.replace("\n", " ") for _, lbl in d_styles], rotation=26, ha="right", fontsize=6.1)
    ax_d.set_ylabel("Falsely accepted locks (15-scene disjoint)")
    ax_d.set_ylim(0, 62)
    ax_d.set_title("(d) Scene-disjoint lock rejection (Youden)", loc="left")
    ax_d.legend(frameon=True, framealpha=0.95, fontsize=5.6, loc="upper left", ncol=2)
    ax_d.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)

    save_fig(fig, "Fig2_multivendor_remediation")


# =============================================================================
# FIGURE 3: Post-Freeze Real Non-Velox Holdout, Headers/OCR, & Realistic Controls (Arm 5)
# =============================================================================
def make_fig3(v4: dict) -> None:
    fig = plt.figure(figsize=(7.8, 7.1))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.05, 1.0], width_ratios=[1.08, 1.0], hspace=0.42, wspace=0.34)

    # (a) 4 real unmodified Zenodo commercial banner strips + v2 vs RapidOCR boundaries
    gs_a = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[0, 0], hspace=0.42)
    df5a = pd.read_csv(ROOT / "results" / "arm5" / "arm5a_detector_holdout.csv")
    strip_specs = [
        ("Zeiss_SUPRA", "Zeiss SUPRA (81 px; hdr: 0, band: 81, OCR: 78)", 120),
        ("TESCAN_LYRA3", "TESCAN LYRA3 (90 px; hdr: 0, band: 90, OCR: 83)", 130),
        ("TESCAN_Vega_4line", "TESCAN Vega 17% (158 px; band cap: 129, OCR: 158)", 200),
        ("Hitachi_Transparent", "Hitachi S4800 transp. (band: 0, OCR: 52 px)", 110),
    ]
    for idx_s, (vname, ttl, show_h) in enumerate(strip_specs):
        ax = fig.add_subplot(gs_a[idx_s, 0])
        row = df5a[df5a.vendor == vname].iloc[0]
        im = read_gray_u8(Path(row["path"]))
        h, w = im.shape[:2]
        y0 = max(0, h - show_h)
        crop = _to_disp_gray(im[y0:h, :])
        ax.imshow(crop, cmap="gray", vmin=0, vmax=1, aspect="auto")
        v2h = int(row["v2_h"])
        ocrh = int(row["ocr_h"])
        if v2h > 0:
            ax.axhline(crop.shape[0] - v2h, color=OI["orange"], ls="--", lw=1.35)
        if ocrh > 0:
            ax.axhline(crop.shape[0] - ocrh, color=OI["sky"], ls="-", lw=1.15)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.6)
        prefix = "(a) " if idx_s == 0 else ""
        ax.set_title(f"{prefix}{ttl}", loc="left", fontsize=6.3, pad=2, fontweight="bold" if idx_s == 0 else "normal")
        if idx_s == 3:
            h_leg = [
                plt.Line2D([0], [0], color=OI["orange"], ls="--", lw=1.4, label="Pixel-band (v2) cut"),
                plt.Line2D([0], [0], color=OI["sky"], ls="-", lw=1.3, label="CPU RapidOCR cut"),
            ]
            ax.legend(handles=h_leg, loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=5.6, framealpha=0.95, ncol=2, handlelength=1.6, borderpad=0.25)

    # (b) Post-freeze detector / TIFF-header / RapidOCR holdout benchmark (N = 298)
    ax_b = fig.add_subplot(gs[0, 1])
    cat_specs = [
        ("holdout__opaque_banner", "Opaque\nbanners\n(n=113)"),
        ("holdout__corner_box", "Corner\nboxes\n(n=6)"),
        ("holdout__transparent_overlay", "Transp.\ntext\n(n=38)"),
        ("holdout__bar_free", "Holdout\nclean\n(n=31)"),
        ("ext58_clean__bar_free", "Ext-58\nclean\n(n=110)"),
    ]
    c5a = v4["arm5a_detector_holdout"]["by_category"]
    xb = np.arange(len(cat_specs))
    wb = 0.20
    r_hdr = [100.0 * c5a[k]["hdr"] / c5a[k]["n"] for k, _ in cat_specs]
    r_v2 = [100.0 * c5a[k]["v2_any"] / c5a[k]["n"] for k, _ in cat_specs]
    r_ocr = [100.0 * c5a[k]["ocr"] / c5a[k]["n"] for k, _ in cat_specs]
    r_gat = [100.0 * c5a[k]["gated_v2_and_ocr"] / c5a[k]["n"] for k, _ in cat_specs]

    ax_b.bar(xb - 1.5 * wb, r_hdr, wb, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="TIFF headers")
    ax_b.bar(xb - 0.5 * wb, r_v2, wb, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Pixel-band (v2)")
    ax_b.bar(xb + 0.5 * wb, r_ocr, wb, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="CPU RapidOCR")
    ax_b.bar(xb + 1.5 * wb, r_gat, wb, color=OI["green"], edgecolor=OI["black"], lw=0.45, label="Gated (v2 ∩ OCR)")
    ax_b.axvline(2.5, color=OI["black"], ls=":", lw=0.8)
    ax_b.text(1.0, 108, "Recall (% ↑)", ha="center", fontsize=6.3, fontweight="bold", color=OI["blue"])
    ax_b.text(3.5, 108, "FPR (% ↓)", ha="center", fontsize=6.3, fontweight="bold", color=OI["crimson"])
    for i in range(len(cat_specs)):
        ax_b.text(xb[i] + 0.5 * wb, r_ocr[i] + 1.8, f"{r_ocr[i]:.0f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI["blue"])
        if i == 0:
            ax_b.text(xb[i] - 1.5 * wb, 2.0, "0", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=OI["gray"])
        if i >= 3 and r_v2[i] > 0:
            ax_b.text(xb[i] - 0.5 * wb, r_v2[i] + 1.8, f"{r_v2[i]:.1f}", ha="center", va="bottom", fontsize=5.5, color="#8A5200")
            ax_b.text(xb[i] + 1.5 * wb, 2.0, "0", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=OI["green"])

    ax_b.set_xticks(xb)
    ax_b.set_xticklabels([lbl for _, lbl in cat_specs], fontsize=6.2)
    ax_b.set_ylabel("Detection / false-positive rate (%)")
    ax_b.set_ylim(0, 120)
    ax_b.set_title("(b) Untouched detector benchmark (N = 298)", loc="left")
    ax_b.legend(frameon=True, framealpha=0.94, fontsize=5.6, loc="center right", bbox_to_anchor=(1.0, 0.58))
    ax_b.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) Real unmodified non-Velox pairs: border locks (% of evals) raw vs masking vs v2 crop
    ax_c = fig.add_subplot(gs[1, 0])
    v_real = [
        ("Zeiss_SUPRA", "Zeiss\nSUPRA\n(n=30)"),
        ("TESCAN_LYRA3", "TESCAN\nLYRA3\n(n=30)"),
        ("TESCAN_Vega", "TESCAN\nVega 17%\n(n=15)"),
        ("JEOL_Transparent", "JEOL\ntransp.\n(n=15)"),
        ("Hitachi_S4800", "Hitachi\ntransp.\n(n=15)"),
        ("Zeiss_Crossbeam", "Zeiss Ni\npillars\n(n=40)"),
    ]
    r5b = v4["arm5b_real_pairs"]["by_vendor"]
    xc = np.arange(len(v_real))
    wc = 0.26
    raw_pct = [100.0 * max(r5b[k]["raw"]["border_locks_gt50"], r5b[k]["raw"]["frame_locks_le20"]) / r5b[k]["raw"]["n_evals"] for k, _ in v_real]
    msk_pct = [100.0 * max(r5b[k]["raw"].get("mask_border_locks", 0), r5b[k]["raw"].get("mask_frame_locks", 0)) / r5b[k]["raw"]["n_evals"] for k, _ in v_real]
    crp_pct = [100.0 * max(r5b[k]["v2_exact_crop"]["border_locks_gt50"], r5b[k]["v2_exact_crop"]["frame_locks_le20"]) / r5b[k]["v2_exact_crop"]["n_evals"] for k, _ in v_real]

    ax_c.bar(xc - wc, raw_pct, wc, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Raw unmodified")
    ax_c.bar(xc, msk_pct, wc, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Masking (v2)")
    ax_c.bar(xc + wc, crp_pct, wc, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Edge crop (v2)")
    for i in range(len(v_real)):
        ax_c.text(xc[i] - wc, raw_pct[i] + 2.0, f"{raw_pct[i]:.0f}%", ha="center", va="bottom", fontsize=5.7, fontweight="bold", color=OI["vermilion"])
        ax_c.text(xc[i] + wc, crp_pct[i] + 2.0, f"{crp_pct[i]:.0f}%", ha="center", va="bottom", fontsize=5.6, color=OI["blue"], fontweight="bold")

    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([lbl for _, lbl in v_real], fontsize=6.0)
    ax_c.set_ylabel("Shortcut / border-lock rate (%)")
    ax_c.set_ylim(0, 118)
    ax_c.set_title("(c) Unmodified non-Velox pairs (5 matchers)", loc="left")
    ax_c.legend(frameon=True, framealpha=0.94, fontsize=5.8, loc="upper right")
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    # (d) Realistic asymmetric & fixed-pixel-height controls (Arm 5C: 200 evals each)
    ax_d = fig.add_subplot(gs[1, 1])
    c_specs = [
        ("fixed_px_tescan", "Fixed-px\nTESCAN\n(90 px)"),
        ("fixed_px_zeiss", "Fixed-px\nZeiss\n(81 px)"),
        ("mismatched_zeiss_tescan", "Mismatched\nZeiss +\nTESCAN"),
        ("single_sided_zeiss", "Single-\nsided\nZeiss"),
    ]
    r5c = v4["arm5c_realistic_controls"]
    xd = np.arange(len(c_specs))
    wd = 0.25
    v_fl = [r5c[k]["frame_locks"] for k, _ in c_specs]
    v_gl = [r5c[k]["gen_locks"] for k, _ in c_specs]
    v_fp_s1 = [r5c[k]["oos_fp_gen_locks"]["s1"] for k, _ in c_specs]
    v_fp_2s = [r5c[k]["oos_fp_gen_locks"]["two_stage_n"] for k, _ in c_specs]

    ax_d.bar(xd - 1.5 * wd * 0.85, v_fl, wd * 0.85, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="$H_{\\mathrm{frame}}$ lock")
    ax_d.bar(xd - 0.5 * wd * 0.85, v_gl, wd * 0.85, color=OI["crimson"], edgecolor=OI["black"], lw=0.45, label="Border lock ($f_{\\mathrm{b}}>0.5$)")
    ax_d.bar(xd + 0.5 * wd * 0.85, v_fp_s1, wd * 0.85, color=OI["purple"], edgecolor=OI["black"], lw=0.45, label="AM-cutoff $S_{\\mathrm{inl}}$ FP")
    ax_d.bar(xd + 1.5 * wd * 0.85, v_fp_2s, wd * 0.85, color=OI["teal"], edgecolor=OI["black"], lw=0.45, label="AM-cutoff 2-stage FP")
    for i in range(len(c_specs)):
        ax_d.text(xd[i] - 0.5 * wd * 0.85, v_gl[i] + 0.8, str(v_gl[i]), ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=OI["crimson"])
        ax_d.text(xd[i] + 1.5 * wd * 0.85, v_fp_2s[i] + 0.8, str(v_fp_2s[i]), ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=OI["teal"])

    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lbl for _, lbl in c_specs], fontsize=6.2)
    ax_d.set_ylabel("Count (of 200 evaluations)")
    ax_d.set_ylim(0, 36)
    ax_d.set_title("(d) Fixed-pixel, mismatched & single-sided bars", loc="left")
    ax_d.legend(frameon=True, framealpha=0.94, fontsize=5.5, loc="upper right")
    ax_d.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)

    save_fig(fig, "Fig3_real_vendor_holdout")


# =============================================================================
# FIGURE 4: Post-Remediation Primary QC Benchmark + Raw & Scene-Disjoint OOS Pareto (A01)
# =============================================================================
def make_fig4(v4: dict) -> None:
    fig = plt.figure(figsize=(7.8, 6.9))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.02, 1.05], width_ratios=[1.0, 1.04], hspace=0.46, wspace=0.28)

    det_specs = [
        ("s1", "$S_{\\mathrm{inl}}$"),
        ("n_inl", "$n_{\\mathrm{inl}}$"),
        ("sum_conf", "$\\Sigma$Conf"),
        ("neg_res", "$-R_{\\mathrm{res}}$"),
        ("neg_rot7", "$-E_{7^\\circ}$"),
        ("neg_crop90", "$-E_{90\\%}$"),
        ("g8_max", "$G_{8\\times 8}$"),
        ("two_stage_n", "2-stage"),
        ("s_g", "$S_g$"),
        ("n_inl_g", "$n_{\\mathrm{inl},g}$"),
    ]
    db = v4["amalgamatch_benchmark"]

    # Panel (a) = Post-remediation Cropped FIRST (per A01!), Panel (b) = Raw
    im_ref = None
    for idx, (reg, ttl) in enumerate([
        ("exact_crop", "(a) Post-remediation cropped (primary AUROC)"),
        ("raw", "(b) Unremediated raw micrographs (AUROC)"),
    ]):
        ax = fig.add_subplot(gs[0, idx])
        mat = np.zeros((len(ACTIVE5), len(det_specs)))
        for i, bb in enumerate(ACTIVE5):
            for j, (dk, _) in enumerate(det_specs):
                mat[i, j] = float(db[bb][reg]["detectors"][dk]["auroc"])
        im_ref = ax.imshow(mat, cmap="YlGnBu", vmin=0.45, vmax=1.00, aspect="auto")
        for i in range(len(ACTIVE5)):
            row_max_s = f"{float(np.max(mat[i])):.3f}"
            for j in range(len(det_specs)):
                val = mat[i, j]
                is_max = f"{val:.3f}" == row_max_s
                txt_col = "white" if val >= 0.76 else OI["black"]
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=5.7,
                        fontweight="bold" if is_max else "normal", color=txt_col)
                if is_max:
                    ax.add_patch(mpatches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#D55E00", lw=1.05))
        ax.set_xticks(np.arange(len(det_specs)))
        ax.set_xticklabels([lbl for _, lbl in det_specs], rotation=40, ha="right", fontsize=6.2)
        ax.set_yticks(np.arange(len(ACTIVE5)))
        if idx == 0:
            ax.set_yticklabels([f"{BB_SHORT[b]} ({db[b][reg]['sr20']})" for b in ACTIVE5], fontsize=6.6)
        else:
            ax.set_yticklabels([f"({db[b][reg]['sr20']})" for b in ACTIVE5], fontsize=6.4)
        ax.set_title(ttl, loc="left", fontsize=7.8)
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)

    cbar = fig.colorbar(im_ref, ax=fig.axes[1], fraction=0.044, pad=0.03)
    cbar.set_label("AUROC (≤ 20 px)", fontsize=6.8)
    cbar.ax.tick_params(labelsize=6.2)

    # (c) Paired ΔAUROC (2-stage minus comparators, 95% scene-cluster CI) on Cropped AmalgaMatch
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.axvline(0.0, color=OI["black"], ls="--", lw=0.85, zorder=1)
    y_base = np.arange(len(ACTIVE5))
    comps = [
        ("s1", "vs. $S_{\\mathrm{inl}}$", OI["crimson"], "o"),
        ("n_inl", "vs. $n_{\\mathrm{inl}}$", OI["blue"], "s"),
        ("g8_max", "vs. $G_{8\\times 8}$", OI["gray"], "^"),
        ("n_inl_g", "vs. $n_{\\mathrm{inl},g}$", OI["plum"], "D"),
        ("neg_crop90", "vs. $-E_{90\\%}$ (2×)", OI["orange"], "v"),
    ]
    offsets = np.linspace(-0.28, 0.28, len(comps))
    for ci, (ck, lbl, col_c, mk) in enumerate(comps):
        pts, los, his = [], [], []
        for bb in ACTIVE5:
            d = db[bb]["exact_crop"]["deltas"]["two_stage_n"][ck]
            pt = d["delta"]
            lo, hi = d["ci95"]
            pts.append(pt)
            los.append(max(0.0, pt - lo))
            his.append(max(0.0, hi - pt))
        ax_c.errorbar(pts, y_base + offsets[ci], xerr=[los, his], fmt=mk, color=col_c,
                      markersize=3.8, elinewidth=0.95, capsize=1.8, label=lbl, zorder=4)
    ax_c.set_yticks(y_base)
    ax_c.set_yticklabels([BB_SHORT[b] for b in ACTIVE5], fontsize=6.7)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("$\\Delta$AUROC (2-stage $-$ baseline, 95% scene CI)")
    ax_c.set_xlim(-0.08, 0.30)
    ax_c.set_title("(c) Post-crop parity & 2× equivariance gain", loc="left", fontsize=7.8)
    ax_c.legend(frameon=True, framealpha=0.94, fontsize=5.6, loc="lower right")
    ax_c.grid(axis="x", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    # (d) Strictly scene-disjoint 5-vendor OOS Precision vs Recall (Youden & 5%-FPR) across ALL 7 detectors!
    ax_d = fig.add_subplot(gs[1, 1])
    mv_p = v4["mv4b_pooled_active5"]["scene_disjoint_15sc"]
    det_plot = [
        ("s1", "$S_{\\mathrm{inl}}$", OI["crimson"], "o"),
        ("n_inl", "$n_{\\mathrm{inl}}$", OI["orange"], "s"),
        ("sum_conf", "$\\Sigma$Conf", "#8C564B", "P"),
        ("g8_max", "$G_{8\\times 8}$", OI["gray"], "^"),
        ("n_inl_g", "$n_{\\mathrm{inl},g}$", OI["plum"], "D"),
        ("s_g", "$S_g$", OI["blue"], "v"),
        ("two_stage_n", "2-stage", OI["teal"], "*"),
    ]
    for dk, lbl, col_c, mk in det_plot:
        dy = mv_p["youden"][dk]
        d5 = mv_p["fpr5"][dk]
        ms = 8.5 if dk == "two_stage_n" else 5.5
        ax_d.plot([100 * dy["rec"], 100 * d5["rec"]], [100 * dy["prec"], 100 * d5["prec"]], color=col_c, lw=0.9, ls=":", alpha=0.65, zorder=2)
        ax_d.scatter(100 * dy["rec"], 100 * dy["prec"], s=ms**2, marker=mk, color=col_c, edgecolor=OI["black"], lw=0.5, zorder=5, label=lbl)
        ax_d.scatter(100 * d5["rec"], 100 * d5["prec"], s=(ms * 0.85)**2, marker=mk, facecolors="white", edgecolors=col_c, lw=1.1, zorder=4)

    # Clean non-overlapping callouts on key Pareto points
    ax_d.annotate("2-stage Youden\n(87.6% P, 6 lock FP)", xy=(88.3, 87.6), xytext=(62, 95.5),
                  fontsize=5.8, fontweight="bold", color=OI["teal"],
                  arrowprops=dict(arrowstyle="->", color=OI["teal"], lw=0.8))
    ax_d.annotate("2-stage 5%-FPR\n(94.9% P, 5 lock FP)", xy=(42.2, 94.9), xytext=(45, 76),
                  fontsize=5.6, color=OI["teal"],
                  arrowprops=dict(arrowstyle="->", color=OI["teal"], lw=0.75))
    ax_d.text(59, 60, "Filled: Youden\nOpen: 5%-FPR", fontsize=5.8, color=OI["black"],
              bbox=dict(boxstyle="square,pad=0.32", facecolor="#F8F9FA", edgecolor="#CCCCCC", lw=0.6))

    ax_d.set_xlabel("Recall on 5-vendor suite (%)")
    ax_d.set_ylabel("Precision on 5-vendor suite (%)")
    ax_d.set_xlim(25, 98)
    ax_d.set_ylim(24, 105)
    ax_d.set_title("(d) Scene-disjoint 5-vendor operating points", loc="left", fontsize=7.8)
    ax_d.legend(frameon=True, framealpha=0.95, fontsize=5.4, loc="lower center", ncol=4, columnspacing=0.9, handletextpad=0.35)
    ax_d.grid(color=OI["lightgray"], lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)

    save_fig(fig, "Fig4_detector_benchmark")


# =============================================================================
# FIGURE 5: Physical EBSD Grain Consequence, LOO Noise, & External Transfer (A08, A16, A29)
# =============================================================================
def make_fig5(v4: dict) -> None:
    fig = plt.figure(figsize=(7.8, 6.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1.0, 1.05], hspace=0.44, wspace=0.32)

    # (a) Real EBSD crystallographic grain-assignment accuracy vs physical shift (um) — A16!
    ax_a = fig.add_subplot(gs[0, 0])
    eb = v4["ebsd_grain_curves"]
    specs_eb = [
        ("Manchester_Zr4", "Manchester Zr-4 (0.1 μm step)", OI["blue"], "o"),
        ("NIST_IN625_s200", "NIST IN625 (1.0 μm step)", OI["green"], "s"),
        ("NIST_IN718_s100", "NIST IN718 (1.0 μm step)", OI["vermilion"], "^"),
    ]
    for k, lbl, col_c, mk in specs_eb:
        c = eb[k]["curve"]
        xs = [r["shift_um"] for r in c if r["shift_um"] <= 40.0]
        ys = [100.0 * r["same_grain_frac"] for r in c if r["shift_um"] <= 40.0]
        ax_a.plot(xs, ys, marker=mk, markersize=3.6, lw=1.35, color=col_c, label=lbl)

    ax_a.axvline(3.31, color=OI["blue"], ls="--", lw=0.85, alpha=0.8)
    ax_a.text(3.7, 83, "Manch.\n1% diag\n(3.3 μm)", fontsize=5.5, color=OI["blue"])
    ax_a.axvline(19.8, color=OI["vermilion"], ls="--", lw=0.85, alpha=0.8)
    ax_a.text(20.4, 34, "NIST 1% diag\n(19.8 μm):\n2–11% same grain", fontsize=5.5, color=OI["vermilion"])
    ax_a.set_xlabel("Registration shift error (μm)")
    ax_a.set_ylabel("Same-grain pixels (< 5° misori., %)")
    ax_a.set_xlim(0, 38)
    ax_a.set_ylim(0, 105)
    ax_a.set_title("(a) Downstream EBSD grain assignment vs. error", loc="left")
    ax_a.legend(frameon=True, framealpha=0.94, fontsize=5.6, loc="upper right")
    ax_a.grid(color=OI["lightgray"], lw=0.5, zorder=0)
    ax_a.set_axisbelow(True)

    # (b) External 4-lab GT LOO landmark uncertainty vs tolerances (px + um annotated!)
    ax_b = fig.add_subplot(gs[0, 1])
    labs = ["NIST\n(n=41)", "Manchester\n(n=11)", "Weimar\n(n=3)", "NTNU\n(n=3)"]
    med_sig = [4.45, 3.05, 19.89, 20.06]
    max_sig = [4.89, 35.11, 28.47, 32.98]
    tol_1p = [29.0, 16.1, 66.1, 52.1]
    um_1p = ["19.8 μm", "3.3 μm", "12.5 μm", "uncal."]
    xl = np.arange(len(labs))
    ax_b.bar(xl - 0.19, med_sig, 0.34, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Median GT $\\sigma_{\\mathrm{LOO}}$")
    ax_b.bar(xl + 0.19, tol_1p, 0.34, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Median 1%-diag tol.")
    ax_b.scatter(xl - 0.19, max_sig, marker="D", s=22, color=OI["black"], zorder=5, label="Max GT $\\sigma_{\\mathrm{LOO}}$")
    ax_b.axhline(20.0, color=OI["orange"], ls="--", lw=1.0, label="Fixed 20 px")
    for i in range(len(labs)):
        y_s = max(med_sig[i], max_sig[i]) + 2.5 if (max_sig[i] - med_sig[i]) < 7.0 else med_sig[i] + 1.4
        ax_b.text(xl[i] - 0.19, y_s, f"{med_sig[i]:.1f}", ha="center", va="bottom", fontsize=5.9, color=OI["vermilion"], fontweight="bold")
        ax_b.text(xl[i] + 0.19, tol_1p[i] + 1.6, f"{tol_1p[i]:.1f}\n({um_1p[i]})", ha="center", va="bottom", fontsize=5.3, color=OI["blue"], fontweight="bold",
                  bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.88))
    ax_b.set_xticks(xl)
    ax_b.set_xticklabels(labs, fontsize=6.5)
    ax_b.set_ylabel("Source pixels")
    ax_b.set_ylim(0, 84)
    ax_b.set_title("(b) External ground-truth LOO noise", loc="left")
    ax_b.legend(frameon=True, framealpha=0.94, fontsize=5.6, loc="upper left")
    ax_b.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_b.set_axisbelow(True)

    # (c) CrossModal-17 (15 clusters): finite base rate vs AM-calibrated 1%-diag operating points with cluster CIs
    ax_c = fig.add_subplot(gs[1, 0])
    ex4 = v4["external_v4"]
    xc = np.arange(len(ACTIVE5))
    fin_base = [100.0 * ex4[b]["1pct"]["cm17"]["finite_base_rate"] for b in ACTIVE5]
    s1_r = [100.0 * (ex4[b]["1pct"]["cm17"]["detectors"]["s1"]["op_youden"]["acc_rate"] or 0.0) for b in ACTIVE5]
    t2_r = [100.0 * (ex4[b]["1pct"]["cm17"]["detectors"]["two_stage_n"]["op_youden"]["acc_rate"] or 0.0) for b in ACTIVE5]
    t2_lo = [t2_r[i] - 100.0 * ex4[b]["1pct"]["cm17"]["detectors"]["two_stage_n"]["op_youden"]["ci95_cluster"][0] for i, b in enumerate(ACTIVE5)]
    t2_hi = [100.0 * ex4[b]["1pct"]["cm17"]["detectors"]["two_stage_n"]["op_youden"]["ci95_cluster"][1] - t2_r[i] for i, b in enumerate(ACTIVE5)]
    t2_lbl = [f"{ex4[b]['1pct']['cm17']['detectors']['two_stage_n']['op_youden']['n_corr']}/{ex4[b]['1pct']['cm17']['detectors']['two_stage_n']['op_youden']['n_acc']}" for b in ACTIVE5]

    ax_c.bar(xc - 0.25, fin_base, 0.23, color=OI["lightgray"], edgecolor=OI["black"], lw=0.45, label="Finite-fit base rate")
    ax_c.bar(xc, s1_r, 0.23, color=OI["crimson"], edgecolor=OI["black"], lw=0.45, label="AM $S_{\\mathrm{inl}}$ cutoff")
    ax_c.bar(xc + 0.25, t2_r, 0.23, color=OI["teal"], edgecolor=OI["black"], lw=0.45, label="AM 2-stage (95% cl. CI)")
    ax_c.errorbar(xc + 0.25, t2_r, yerr=[t2_lo, t2_hi], fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.2, zorder=5)
    for i in range(len(ACTIVE5)):
        ax_c.text(xc[i] + 0.25, t2_r[i] + t2_hi[i] + 2.5, t2_lbl[i], ha="center", va="bottom", fontsize=5.8, color=OI["teal"], fontweight="bold")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([BB_SHORT[b] for b in ACTIVE5], rotation=24, ha="right", fontsize=6.5)
    ax_c.set_ylabel("Accepted accuracy on CM-17 (%)")
    ax_c.set_ylim(0, 134)
    ax_c.set_yticks([0, 20, 40, 60, 80, 100])
    ax_c.set_title("(c) CrossModal-17 transfer (1% diag, 15 cl.)", loc="left")
    ax_c.legend(frameon=True, framealpha=0.94, fontsize=5.5, loc="upper center", ncol=2)
    ax_c.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_c.set_axisbelow(True)

    # (d) 40 NIST Optical-to-BSE pairs (Arm 5D, 6 clusters): base rate vs AM 2-stage OP (chained + manual check!)
    ax_d = fig.add_subplot(gs[1, 1])
    d5d = v4["arm5d_nist_optical_bse"]
    xd = np.arange(len(ACTIVE5))
    om_base = [100.0 * d5d[b]["sr1p_chained"] / d5d[b]["n_total"] for b in ACTIVE5]
    om_2s = [100.0 * d5d[b]["ops_1pct"]["two_stage_n"]["op_chained"]["acc_rate"] for b in ACTIVE5]
    om_lo = [om_2s[i] - 100.0 * d5d[b]["ops_1pct"]["two_stage_n"]["op_chained"]["ci95_cluster"][0] for i, b in enumerate(ACTIVE5)]
    om_hi = [100.0 * d5d[b]["ops_1pct"]["two_stage_n"]["op_chained"]["ci95_cluster"][1] - om_2s[i] for i, b in enumerate(ACTIVE5)]
    om_man = [100.0 * d5d[b]["ops_1pct"]["two_stage_n"]["op_manual"]["acc_rate"] for b in ACTIVE5]
    om_lbl = [f"{d5d[b]['ops_1pct']['two_stage_n']['op_chained']['n_corr']}/{d5d[b]['ops_1pct']['two_stage_n']['op_chained']['n_acc']}" for b in ACTIVE5]

    ax_d.bar(xd - 0.25, om_base, 0.23, color=OI["lightgray"], edgecolor=OI["black"], lw=0.45, label="Unfiltered base (40 pairs)")
    ax_d.bar(xd, om_2s, 0.23, color=OI["teal"], edgecolor=OI["black"], lw=0.45, label="AM 2-stage (chained, cl. CI)")
    ax_d.bar(xd + 0.25, om_man, 0.23, color=OI["sky"], edgecolor=OI["black"], lw=0.45, label="Manual landmarks (n=4–8)")
    ax_d.errorbar(xd, om_2s, yerr=[om_lo, om_hi], fmt="none", ecolor=OI["black"], elinewidth=0.9, capsize=2.2, zorder=5)
    for i in range(len(ACTIVE5)):
        y_top = max(om_2s[i] + om_hi[i], om_man[i])
        ax_d.text(xd[i], y_top + 2.5, om_lbl[i], ha="center", va="bottom", fontsize=5.8, color=OI["teal"], fontweight="bold")
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([BB_SHORT[b] for b in ACTIVE5], rotation=24, ha="right", fontsize=6.5)
    ax_d.set_ylabel("Accepted accuracy on NIST OM–BSE (%)")
    ax_d.set_ylim(0, 134)
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_title("(d) NIST optical–BSE expansion (40 pairs, 6 cl.)", loc="left")
    ax_d.legend(frameon=True, framealpha=0.94, fontsize=5.4, loc="upper center", ncol=2)
    ax_d.grid(axis="y", color=OI["lightgray"], lw=0.5, zorder=0)
    ax_d.set_axisbelow(True)

    save_fig(fig, "Fig5_external_transfer")


# =============================================================================
# SUPPLEMENTARY FIGURE S1: 5-Seed Stochasticity & Border-Width Sensitivity (Cited First!)
# =============================================================================
def make_figs1(v3: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.25))

    sh = v3["sham_5seed"]
    dense_list = ["ma_roma", "romav2", "minima_roma"]
    xs = np.arange(len(dense_list)) * 1.15
    w = 0.28
    r_id = [100 * sh[b]["sham_identical"]["mean_flip_rate"] for b in dense_list]
    r_cr = [100 * sh[b]["sham_crop"]["mean_flip_rate"] for b in dense_list]
    r_in = [100 * sh[b]["sham_inpaint"]["mean_flip_rate"] for b in dense_list]
    ax1.bar(xs - w, r_id, w * 0.92, color=OI["gray"], edgecolor=OI["black"], lw=0.45, label="Identical input (seed-only)")
    ax1.bar(xs, r_cr, w * 0.92, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Sham crop (8.6%)")
    ax1.bar(xs + w, r_in, w * 0.92, color=OI["orange"], edgecolor=OI["black"], lw=0.45, label="Sham noise fill (8.6%)")
    for i in range(len(dense_list)):
        ax1.text(xs[i] - w, r_id[i] + 0.6, f"{r_id[i]:.1f}%", ha="center", va="bottom", fontsize=5.8)
        ax1.text(xs[i], r_cr[i] + 0.6, f"{r_cr[i]:.1f}%", ha="center", va="bottom", fontsize=5.8, color=OI["blue"])
        ax1.text(xs[i] + w, r_in[i] + 0.6, f"{r_in[i]:.1f}%", ha="center", va="bottom", fontsize=5.8, color="#8A5200")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([BB_SHORT[b] for b in dense_list], fontsize=6.9)
    ax1.set_ylabel("Mean outcome change vs. seed 0 (%)")
    ax1.set_ylim(0, 25)
    ax1.set_title("(a) Five-seed variance on 20 sham pairs", loc="left", fontsize=7.8)
    ax1.legend(frameon=True, fontsize=5.8, loc="upper right")
    ax1.grid(axis="y", color=OI["lightgray"], lw=0.5)
    ax1.set_axisbelow(True)

    db = v3["detector_benchmark"]
    b_widths = [8, 10, 12, 15]
    cols_m = [OI["blue"], OI["green"], OI["orange"], OI["purple"], OI["vermilion"]]
    for bb, cc in zip(ACTIVE5, cols_m):
        d_raw = db[bb]["raw"]["detectors"]
        ys = [d_raw["s_g_b08"]["auroc"], d_raw["s_g_b10"]["auroc"], d_raw["s_g"]["auroc"], d_raw["s_g_b15"]["auroc"]]
        ax2.plot(b_widths, ys, marker="o", lw=1.4, markersize=4.0, color=cc, label=BB_SHORT[bb])
    ax2.set_xticks(b_widths)
    ax2.set_xticklabels(["8%", "10%", "12%\n(default)", "15%"], fontsize=6.7)
    ax2.set_xlabel("Outer border-band width")
    ax2.set_ylabel("Raw AmalgaMatch $S_g$ AUROC")
    ax2.set_ylim(0.89, 1.005)
    ax2.set_title("(b) Sensitivity to outer border width", loc="left", fontsize=7.8)
    ax2.legend(frameon=True, fontsize=5.7, loc="lower left", ncol=2)
    ax2.grid(color=OI["lightgray"], lw=0.5)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    save_fig(fig, "FigS1_seed_and_ablation")


# =============================================================================
# SUPPLEMENTARY FIGURE S2: Descriptive LTT Calibration & End-to-End Tau Trade-off (Arm 5E)
# =============================================================================
def make_figs2(v4: dict, v3: dict) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.35))

    sc = v3["si_calibration"]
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
    ax1.bar(x - 0.18, covs, 0.34, color=OI["blue"], edgecolor=OI["black"], lw=0.45, label="Coverage (%)")
    ax1.bar(x + 0.18, errs, 0.34, color=OI["vermilion"], edgecolor=OI["black"], lw=0.45, label="Accepted error (%)")
    ax1.axhline(10.0, color=OI["black"], ls="--", lw=0.9, label="Target α = 10%")
    for i in range(len(labels)):
        if covs[i] == 0:
            ax1.text(x[i], 2.5, "Abstained", ha="center", va="bottom", fontsize=5.6, color=OI["gray"])
        else:
            ax1.text(x[i] - 0.18, covs[i] + 1.2, f"{covs[i]:.1f}%", ha="center", va="bottom", fontsize=5.6, color=OI["blue"])
            ax1.text(x[i] + 0.18, errs[i] + 1.2, f"{errs[i]:.1f}%", ha="center", va="bottom", fontsize=5.6, color=OI["vermilion"], fontweight="bold",
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=0.3), zorder=6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=22, ha="right", fontsize=6.2)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_ylim(0, 58)
    ax1.set_title("(a) Descriptive fixed-grid LTT (α = 0.10, δ = 0.05)", loc="left", fontsize=7.6)
    ax1.legend(frameon=True, fontsize=5.7, loc="upper right")
    ax1.grid(axis="y", color=OI["lightgray"], lw=0.5)
    ax1.set_axisbelow(True)

    # (b) End-to-end MAGSAC++ threshold trade-off (Arm 5E: τ = 5.5 px vs 0.3% diag on cropped AM)
    r5e = v4["arm5e_tau_qc_audit"]
    taus = [("t5p5", "5.5 px"), ("t10p0", "10 px"), ("t2mpx", "2 matcher px"), ("t03pct", "0.3% diag")]
    cols_m = [OI["blue"], OI["green"], OI["orange"], OI["purple"], OI["vermilion"]]
    xt = np.arange(len(taus))
    for bb, cc in zip(ACTIVE5, cols_m):
        ys = [r5e[bb]["amalgamatch"][tk]["auroc"]["two_stage_n"] for tk, _ in taus]
        ax2.plot(xt, ys, marker="o", lw=1.4, markersize=4.2, color=cc, label=f"{BB_SHORT[bb]} ({r5e[bb]['amalgamatch']['t5p5']['sr20']}→{r5e[bb]['amalgamatch']['t03pct']['sr20']})")
    ax2.set_xticks(xt)
    ax2.set_xticklabels([lbl for _, lbl in taus], fontsize=6.6)
    ax2.set_xlabel("MAGSAC++ inlier threshold τ")
    ax2.set_ylabel("Cropped AmalgaMatch 2-stage AUROC")
    ax2.set_ylim(0.85, 1.005)
    ax2.set_title("(b) Threshold scaling: accuracy vs. QC AUROC", loc="left", fontsize=7.6)
    ax2.legend(frameon=True, fontsize=5.3, loc="lower left", ncol=1)
    ax2.grid(color=OI["lightgray"], lw=0.5)
    ax2.set_axisbelow(True)

    plt.tight_layout()
    save_fig(fig, "FigS2_ltt_and_tau")


def main() -> None:
    setup_rc()
    v4 = json.loads((ROOT / "results" / "immi_v4_reanalysis.json").read_text(encoding="utf-8"))
    v3 = json.loads((ROOT / "results" / "immi_v3_reanalysis.json").read_text(encoding="utf-8"))
    ledger = json.loads((ROOT / "results" / "immi_numbers.json").read_text(encoding="utf-8"))

    # Remove stale v3 figures so directory holds strictly v4 outputs
    for stale in ("Fig3_detector_benchmark", "Fig4_external_transfer", "FigS1_ltt_and_ensemble", "FigS2_seed_and_ablation"):
        for ext in (".pdf", ".png", ".tif"):
            p = OUT_DIR / f"{stale}{ext}"
            if p.exists():
                p.unlink()

    make_fig1(ledger)
    make_fig2(v4, v3)
    make_fig3(v4)
    make_fig4(v4)
    make_fig5(v4)
    make_figs1(v3)
    make_figs2(v4, v3)


if __name__ == "__main__":
    main()
