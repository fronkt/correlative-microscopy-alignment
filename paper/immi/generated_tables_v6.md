# Auto-Generated v6 Tables (from results/immi_v6_reanalysis.json)

## Table 4 (Merged Phenomenon & End-to-End Remediation Across All 6 Matchers)

| Cohort & Remediation | Runs | Ret. Area | Near-ID Int. | Frame Locks | Banner-Mask Locks | Union Locks | Accurate (≤20 px) | Paired Δ vs. Tiled OCR-Hybrid [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Real 3-vendor overlapping (19 pairs) — Raw | 114 | — | 13 | — | 15 | 15 (BML) | N/A | — |
| Real 3-vendor overlapping — OCR-Hybrid Crop | 114 | — | 12 | — | 0 | 0 (BML) | N/A | — |
| Real 3-vendor overlapping — Standalone OCR Crop | 114 | — | 17 | — | 0 | 0 (BML) | N/A | — |
| Real 3-vendor overlapping — Blind Bottom-15% Crop | 114 | — | 18 | — | 0 | 0 (BML) | N/A | — |
| Real 4-vendor non-overlapping (24 pairs) — Raw | 144 | 100.0% | — | 88 | 93 | 96 | N/A | — |
| Real 4-vendor non-overlapping — Tiled OCR-Hybrid | 144 | 90.1% | — | 2 | 0 | 2 | N/A | — |
| Real 4-vendor non-overlapping — Standalone OCR | 144 | 89.5% | — | 2 | 0 | 2 | N/A | — |
| Real 4-vendor non-overlapping — Adaptive Pixel-Band | 144 | 90.3% | — | 3 | 0 | 3 | N/A | — |
| Real 4-vendor non-overlapping — Blind Bottom-15% | 144 | 85.0% | — | 1 | 5 | 5 | N/A | — |
| Real 4-vendor non-overlapping — Blind Bottom-18% | 144 | 82.0% | — | 0 | 0 | 0 | N/A | — |
| Real 4-vendor non-overlapping — Blind Bottom-20% | 144 | 80.0% | — | 0 | 0 | 0 | N/A | — |
| Contrast-perturbed 5-vendor GT (35 pairs) — Raw | 210 | 100.0% | — | 59 | 62 | 62 | 145/210 (69.0%) | +12.4 pp [+6.7, +18.6] |
| Contrast-perturbed 5-vendor GT (35 pairs) — Tiled OCR-Hybrid | 210 | 88.5% | — | 0 | 0 | 0 | 171/210 (81.4%) | Reference |
| Contrast-perturbed 5-vendor GT (35 pairs) — Standalone OCR | 210 | 88.1% | — | 0 | 0 | 0 | 168/210 (80.0%) | +1.4 pp [-1.4, +4.3] |
| Contrast-perturbed 5-vendor GT (35 pairs) — Adaptive Pixel-Band | 210 | 88.5% | — | 0 | 0 | 0 | 171/210 (81.4%) | +0.0 pp [+0.0, +0.0] |
| Contrast-perturbed 5-vendor GT (35 pairs) — Blind Bottom-15% | 210 | 85.0% | — | 0 | 0 | 0 | 168/210 (80.0%) | +1.4 pp [-1.4, +3.8] |
| Contrast-perturbed 5-vendor GT (35 pairs) — Blind Bottom-18% | 210 | 82.0% | — | 0 | 0 | 0 | 167/210 (79.5%) | +1.9 pp [-0.9, +5.2] |
| Contrast-perturbed 5-vendor GT (35 pairs) — Blind Bottom-20% | 210 | 80.0% | — | 0 | 0 | 0 | 165/210 (78.6%) | +2.9 pp [-0.5, +6.2] |
| AmalgaMatch-187 (blind) — Tiled OCR-Hybrid | 1122 | 97.4% | — | 0 | 0 | 0 | 209/1122 (18.6%) | Reference |
| AmalgaMatch-187 (blind) — Standalone OCR | 1122 | 96.9% | — | 0 | 0 | 0 | 205/1122 (18.3%) | +0.4 pp [+0.0, +1.2] |
| AmalgaMatch-187 (blind) — Adaptive Pixel-Band | 1122 | 97.0% | — | 0 | 0 | 0 | 198/1122 (17.6%) | +1.0 pp [+0.0, +2.8] |
| AmalgaMatch-187 (blind) — Blind Bottom-15% | 1122 | 85.0% | — | 1 | 0 | 1 | 193/1122 (17.2%) | +1.4 pp [-0.1, +2.8] |
| AmalgaMatch-187 (blind) — Blind Bottom-18% | 1122 | 82.0% | — | 0 | 0 | 0 | 189/1122 (16.8%) | +1.8 pp [+0.1, +3.4] |
| AmalgaMatch-187 (blind) — Blind Bottom-20% | 1122 | 80.0% | — | 0 | 0 | 0 | 194/1122 (17.3%) | +1.3 pp [-0.2, +3.0] |
| Synthetic 40 × 5 vendors (exact GT BML) — Raw (exact GT BML) | 1200 | 100.0% | — | 299 | 628 | 641 | 294/1200 (24.5%) | +6.2 pp [+2.6, +10.2] |
| Synthetic 40 × 5 vendors (exact GT BML) — Untiled OCR-Hybrid (640 px) | 1200 | 92.2% | — | 20 | 69 | 70 | 340/1200 (28.3%) | +2.3 pp [+0.0, +5.4] |
| Synthetic 40 × 5 vendors (exact GT BML) — Tiled OCR-Hybrid (v6) | 1200 | 91.4% | — | 1 | 0 | 1 | 368/1200 (30.7%) | Reference |
| Synthetic 40 × 5 vendors (exact GT BML) — Standalone OCR | 1200 | 92.3% | — | 22 | 70 | 71 | 340/1200 (28.3%) | +2.3 pp [-0.2, +5.4] |
| Synthetic 40 × 5 vendors (exact GT BML) — Adaptive Pixel-Band | 1200 | 93.6% | — | 19 | 24 | 29 | 377/1200 (31.4%) | -0.8 pp [-2.1, +0.8] |
| Synthetic 40 × 5 vendors (exact GT BML) — Blind Bottom-15% | 1200 | 85.0% | — | 0 | 0 | 0 | 366/1200 (30.5%) | +0.2 pp [-1.9, +2.5] |
| Synthetic 40 × 5 vendors (exact GT BML) — Blind Bottom-18% | 1200 | 82.0% | — | 2 | 0 | 2 | 366/1200 (30.5%) | +0.2 pp [-1.8, +2.2] |
| Synthetic 40 × 5 vendors (exact GT BML) — Blind Bottom-20% | 1200 | 80.0% | — | 4 | 0 | 4 | 362/1200 (30.2%) | +0.5 pp [-1.5, +2.6] |

## Table 5 (498-Micrograph Five-Vendor Detection Benchmark)

| File Cohort | Files (TIFF / Other) | Vendor Headers | Pixel-Band (14% cap) Band | Pixel-Band (14% cap) Any | Adaptive Band (24%) | Standalone OCR | Tiled OCR-Hybrid (Ref. / FB) | Tiled Raw Err Med / Max (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FEI/Thermo SEM TIFFs (tag 34682) | 31 (31 / 0) | 31/31 | 31/31 | 31/31 | 31/31 | 31/31 | 31/31 (31 / 0) | 5.0 / 6.0 |
| FEI/Thermo Velox STEM TIFFs (tag 34683) | 29 (29 / 0) | 20/29 | 29/29 | 29/29 | 29/29 | 29/29 | 29/29 (29 / 0) | 6.0 / 6.0 |
| JEOL JSM Cathode TIFFs + .txt sidecar | 13 (13 / 0) | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 (13 / 0) | 0.0 / 6.0 |
| Zeiss SmartSEM TIFFs (tag 34118, overwrite) | 92 (92 / 0) | 0/92 | 92/92 | 92/92 | 92/92 | 92/92 | 92/92 (92 / 0) | 1.0 / 6.0 |
| TESCAN Vega TIFFs (IrfanView-stripped) | 5 (5 / 0) | 0/5 | 5/5 (5 clipped) | 5/5 | 5/5 | 5/5 | 5/5 (5 / 0) | 2.0 / 8.0 |
| Hitachi solid TIFF (no vendor tag) | 1 (1 / 0) | 0/1 | 0/1 | 1/1 | 1/1 | 1/1 | 1/1 (1 / 0) | 8.0 / 8.0 |
| Non-TIFF opaque banners (PNG/BMP) | 15 (0 / 15) | 0/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 (15 / 0) | 0.0 / 6.0 |
| Transparent overlays (JEOL/Hitachi) | 38 (25 / 13) | 0/38 | 0/38 | 20/38 | 0/38 | 34/38 | 34/38 (1 / 33) | — |
| Overlaid corner scale-bar boxes (Holdout + C103) | 14 (8 / 6) | 3/14 | 3/14 | 14/14 | 3/14 | 14/14 | 14/14 (7 / 7) | — |
| Discovered undocumented scale bar (WBDF2-1-10_Ti3AlC2.tif) | 1 (1 / 0) | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 (0 / 1) | — |
| Bar-free controls (AM + Ext-58 + Holdout + 1 clean C103) | 259 (124 / 135) | 0/259 | 3/259 | 7/259 | 22/259 | 0/259 | 0/259 (0 / 0) | — |

## Table 8 (Per-Matcher Held-Out AmalgaMatch Operating Points, External-58 Transfer, & Runtime)

| Matcher (Seeds) | AM Test Prec [Cluster 95% CI] | AM Cov (±SD) / Ret. Pos | AM Acc. Subclasses | AM Ach. FPR | Ext-58 Prec [Cluster 95% CI] | Ext-58 Med / P90 Err (µm) | GPU Med (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MINIMA-SP+LG (1s) | 90.9% [81.8–100.0%] | 33.3% / 20.0/21.0 | 4.0/9 | 4.4% | 100.0% [80.5–100.0%] | 0.97 / 2.16 | 0.16 |
| MA-ELoFTR (1s) | 57.1% [0.0–66.7%] | 10.6% / 4.0/4.0 | 3.0/9 | 4.8% | 68.8% [41.3–89.0%] | 4.65 / 17.52 | 0.34 |
| MINIMA-LoFTR (1s) | 100.0% [47.8–100.0%] | 33.3% / 22.0/26.0 | 5.0/9 | 0.0% | 100.0% [78.2–100.0%] | 0.86 / 2.72 | 0.35 |
| MA-RoMa (5s) | 91.8% [42.1–99.6%] | 18.5% ± 1.7% / 11.2/32.6 | 6.6/9 | 3.0% | 98.0% [93.0–100.0%] | 0.71 / 2.28 | 1.26 |
| RoMa v2 (5s) | 100.0% [29.2–100.0%] | 14.2% ± 0.8% / 9.4/12.0 | 3.0/9 | 0.0% | 100.0% [76.8–100.0%] | 0.67 / 1.60 | 1.50 |
| MINIMA-RoMa (5s) | 100.0% [47.8–100.0%] | 22.1% ± 0.8% / 14.6/34.0 | 5.0/9 | 0.0% | 95.7% [88.4–100.0%] | 0.64 / 1.47 | 1.01 |
