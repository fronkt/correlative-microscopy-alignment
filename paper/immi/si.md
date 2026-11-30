---
title: "Supplementary Information: Burned-In Instrument Data Bars and Border-Guarded Quality Control for Correlative Microscopy Registration"
---

# Supplementary Information

**Burned-In Instrument Data Bars and Border-Guarded Quality Control for Correlative Microscopy Registration**

**Frank Cai**

Purdue University, West Lafayette, IN, USA

Correspondence: Frank Cai (frankyc11223@gmail.com). ORCID: 0009-0003-0041-1459

---

## S1. Five-Seed Stochasticity, Calibrated Operating Cutoffs, and MA-ELoFTR Diagnostics

Dense warp matchers (MA-RoMa, RoMa v2, and MINIMA-RoMa) draw random correspondence samples inside their internal warp refinement, introducing seed-to-seed variance even on identical unaltered inputs. Table S1a summarizes five-seed outcome variance across 20 bar-free sham pairs (Fig. S1a), the 67 AmalgaMatch shared-overlay pairs, and the 58 external pairs from four laboratories. Sparse and semi-dense matchers are deterministic on identical inputs (0.0% seed-only flip rate), whereas dense matchers vary by 2.5–12.5% on identical sham inputs and 7.0–20.0% under 8.6% sham cropping or matched-noise fill. On the 58 external pairs at 1% of the source diagonal under Torr GRIC, all three dense matchers had zero seed-to-seed flips (SD = 0.0), whereas at 20 px each varied by 2 borderline pairs (SD = 0.00–0.89).

This stochasticity plus the change in model-selection rule also explains the difference between the single-seed Phase 1 cropped MA-RoMa count on the 67 Velox overlay pairs (16 of 67 within 20 px under the earlier unequal-set selection rule and single random seed) and the Phase 4 five-seed Torr GRIC mean (12.4 ± 0.55 of 67 within 20 px; 0 locks across all five seeds). Both protocols confirm that banner removal eliminates every Velox lock while converting most locked dislocation pairs into correctly rejected failures rather than accurate alignments.

**Table S1a.** Five-seed stochasticity across sham controls (20 bar-free pairs), real Velox overlay pairs (67 pairs), and external four-laboratory pairs (58 pairs), plus MA-ELoFTR positive-control and configuration checks.

| Experiment / cohort | Matcher | Primary outcome (mean ± SD or count) | Flip rate or control detail |
|---|---|---|---|
| Sham 5-seed (20 bar-free pairs; identical / crop / fill) | MINIMA-SP+LG / MA-ELoFTR / MINIMA-LoFTR | 0.0% / 0.0% / 0.0% identical seed flips | Sham crop flips: 0%, 0%, 5%; sham noise fill: 0% |
| Sham 5-seed (20 bar-free pairs; identical / crop / fill) | MA-RoMa | 12.5% / 14.0% / 20.0% flips vs. seed 0 | Raw successes per seed: 4–6; cropped: 4–5; fill: 2–4 |
| Sham 5-seed (20 bar-free pairs; identical / crop / fill) | RoMa v2 | 3.8% / 7.0% / 7.0% flips vs. seed 0 | Raw successes per seed: 1–2; cropped: 0–1; fill: 0–1 |
| Sham 5-seed (20 bar-free pairs; identical / crop / fill) | MINIMA-RoMa | 2.5% / 15.0% / 15.0% flips vs. seed 0 | Raw successes per seed: 4–5; cropped: 3–4; fill: 2–6 |
| External-58 5-seed (1% diag / 20 px, Torr GRIC) | MA-RoMa / RoMa v2 / MINIMA-RoMa | 1% diag: 49.0±0.0 / 46.0±0.0 / 48.0±0.0 | 0 flip pairs at 1% diag; 20 px: 45.6±0.55 / 43.4±0.89 / 46.0±0.0 |
| MA-ELoFTR synthetic positive control (NIST BSE) | MA-ELoFTR (default threshold 0.20) | 100.0% within 5 px on (+120, +50) px shifts | 8,922–8,926 matches on 1,600×1,600 and 1,200×1,800 images |
| MA-ELoFTR scale-gap test (NIST serial BSE) | MA-ELoFTR (default threshold 0.20) | 9/21 IN625 (2.0× scale); 0/20 IN718 (2.47×) | Fixed 832×832 square resize amplifies IN718 ratio to 2.88× |
| MA-ELoFTR threshold & resize check | Default (0.20) / 0.05 long-side / 0.05 stretch | AM 20 px: 4 / 4 / 6 of 187 (65 locks in all) | External-58 1% diag: 13 / 13 / 13 (CrossModal-17: 0/17 in all) |

Table S1b records the exact calibrated operating cutoffs derived on cropped AmalgaMatch under Torr GRIC for both Youden's index and a 5% calibration false-positive rate (FPR). The 15-scene disjoint cutoffs (96 cropped pairs, holding out all 20 scenes appearing in the 40-pair synthetic multi-vendor cohort) govern Table 9 in the main text; the full-187 cutoffs govern external transfer in Table 13 and the 1,280 px transfer check.

**Table S1b.** Calibrated per-matcher operating cutoffs on cropped AmalgaMatch (Torr GRIC, *τ* = 5.5 px) for all five active matchers and MA-ELoFTR.

| Calibration set & criterion | Matcher | *S*~inl~ | *n*~inl~ / 2-stage | *G*~8×8~ | *S*~g~ | *n*~inl,*g*~ |
|---|---|---:|---:|---:|---:|---:|
| **All 187 cropped (20 px, Youden / 5% FPR)** | | | | | | |
| 20 px Youden / 5% FPR | MINIMA-SP+LG | 0.200 / 0.879 | 14 / 27 | 0.141 / 0.250 | 0.166 / 0.166 | 3.38 / 14.17 |
| 20 px Youden / 5% FPR | MINIMA-LoFTR | 0.207 / 0.511 | 86 / 107 | 0.328 / 0.297 | 0.069 / 0.142 | 26.59 / 45.96 |
| 20 px Youden / 5% FPR | MA-RoMa | 0.222 / 0.664 | 2,221 / 6,640 | 0.500 / 0.875 | 0.137 / 0.419 | 1,400.1 / 4,058.8 |
| 20 px Youden / 5% FPR | RoMa v2 | 0.351 / 0.344 | 1,756 / 1,721 | 0.469 / 0.703 | 0.271 / 0.239 | 1,401.8 / 1,261.4 |
| 20 px Youden / 5% FPR | MINIMA-RoMa | 0.245 / 0.571 | 2,446 / 5,712 | 0.609 / 1.000 | 0.223 / 0.484 | 2,425.5 / 5,166.5 |
| 20 px Youden / 5% FPR | MA-ELoFTR* | 0.032 / 0.336 | 23 / 35 | 0.094 / 0.156 | 0.075 / 0.075 | 1.98 / 11.62 |
| **All 187 cropped (1% diagonal, Youden / 5% FPR)** | | | | | | |
| 1% diag Youden / 5% FPR | MINIMA-SP+LG | 0.026 / 0.879 | 6 / 13 | 0.078 / 0.141 | 0.041 / 0.166 | 1.25 / 3.31 |
| 1% diag Youden / 5% FPR | MINIMA-LoFTR | 0.184 / 0.511 | 40 / 54 | 0.109 / 0.234 | 0.065 / 0.138 | 7.12 / 23.97 |
| 1% diag Youden / 5% FPR | MA-RoMa | 0.128 / 0.215 | 1,282 / 2,148 | 0.469 / 0.469 | 0.052 / 0.106 | 663.3 / 1,072.1 |
| 1% diag Youden / 5% FPR | RoMa v2 | 0.094 / 0.240 | 469 / 1,202 | 0.438 / 0.438 | 0.045 / 0.127 | 230.7 / 747.8 |
| 1% diag Youden / 5% FPR | MINIMA-RoMa | 0.172 / 0.214 | 1,722 / 2,145 | 0.484 / 0.578 | 0.103 / 0.135 | 1,060.7 / 1,468.0 |
| **15-scene disjoint (96 cropped pairs, 20 px, Youden / 5% FPR)** | | | | | | |
| Disjoint Youden / 5% FPR | MINIMA-SP+LG | 0.232 / 0.994 | 14 / 49 | 0.141 / 0.453 | 0.171 / 0.204 | 3.38 / 27.60 |
| Disjoint Youden / 5% FPR | MINIMA-LoFTR | 0.248 / 0.401 | 110 / 155 | 0.328 / 0.328 | 0.069 / 0.144 | 26.59 / 65.01 |
| Disjoint Youden / 5% FPR | MA-RoMa | 0.095 / 0.889 | 951 / 8,894 | 0.516 / 0.953 | 0.055 / 0.617 | 880.1 / 6,122.8 |
| Disjoint Youden / 5% FPR | RoMa v2 | 0.351 / 0.416 | 1,756 / 2,080 | 0.703 / 0.875 | 0.271 / 0.304 | 1,401.8 / 1,683.5 |
| Disjoint Youden / 5% FPR | MINIMA-RoMa | 0.245 / 0.897 | 2,446 / 8,973 | 0.609 / ∞ | 0.223 / 0.765 | 1,321.6 / 7,755.0 |

*Note:* The two-stage rule shares the calibrated *n*~inl~ cutoff because zero accurate calibration pairs exceeded *f*~border~ = 0.50. Asterisk marks MA-ELoFTR (6 cropped positives at 20 px). On 15-scene disjoint MINIMA-RoMa, the 5%-FPR *G*~8×8~ threshold reached ∞ (abstaining) because more than 5% of calibration failures achieved full 8×8 grid occupancy.

**Figure S1.** Dense-matcher five-seed stochasticity and spatial-score border-width sensitivity. **(a)** Mean outcome change rate relative to seed 0 across 20 bar-free sham pairs under identical unaltered inputs (seed-only variance), 8.6% sham cropping, and 8.6% sham matched-noise fill. **(b)** Raw AmalgaMatch *S*~g~ AUROC across outer border-band widths from 8% to 15% for all five active matchers (variations ≤ 0.005 AUROC).

---

## S2. Model Selection by Geometry, End-to-End Threshold Sweep, 1,280 px Transfer, and Multi-Vendor Confusion Matrices

Table S2a stratifies planar model selection (Torr GRIC, earlier unequal-set heuristic, affine-only, and homography-only) across normal-incidence STEM/TEM pairs (*n* = 69 DislocationCharacterization pairs) and 70°-tilted EBSD-containing workflows (*n* = 68 SameSlice and SerialSectioning pairs) on cropped AmalgaMatch. Affine fitting outperformed homography on normal-incidence STEM/TEM across all five active matchers (by 1–4 pairs), where perspective tilt is absent and two extra projective degrees of freedom overfit sparse dislocation textures. On 70°-tilted EBSD pairs, homography and Torr GRIC outperformed affine fitting across all five matchers (by 1–6 pairs), where foreshortening requires projective degrees of freedom. Overall, Torr GRIC changed model selection on 29.2–68.4% of raw pairs (46.1–72.7% cropped) relative to the earlier unequal-set heuristic while maintaining or improving aggregate accuracy.

**Table S2a.** Geometric model selection stratified by imaging geometry on cropped AmalgaMatch (20 px) and External-58 (1% of diagonal).

| Matcher | STEM/TEM normal (*n* = 69): GRIC / aff. / hom. / earlier | 70°-tilted EBSD (*n* = 68): GRIC / aff. / hom. / earlier | All AmalgaMatch (*n* = 187): GRIC / aff. / hom. / earlier | Raw / cropped family change (%) | External-58 (1% diag): GRIC / aff. / hom. / earlier |
|---|---|---|---|---:|---|
| MINIMA-SP+LG | 7 / 8 / 6 / 8 | 17 / 12 / 16 / 11 | 27 / 23 / 25 / 22 | 30.2 / 54.7 | 45 / 45 / 46 / 46 |
| MINIMA-LoFTR | 7 / 7 / 6 / 8 | 23 / 20 / 25 / 20 | 34 / 31 / 34 / 31 | 40.0 / 50.3 | 46 / 46 / 45 / 45 |
| MA-RoMa | 14 / 18 / 14 / 16 | 31 / 25 / 29 / 24 | 56 / 54 / 54 / 51 | 61.5 / 72.7 | 49 / 49 / 49 / 49 |
| RoMa v2 | 12 / 14 / 12 / 13 | 9 / 8 / 8 / 7 | 25 / 27 / 24 / 24 | 68.4 / 69.5 | 46 / 46 / 47 / 46 |
| MINIMA-RoMa | 23 / 26 / 22 / 24 | 29 / 27 / 29 / 28 | 57 / 58 / 56 / 57 | 65.8 / 72.2 | 48 / 48 / 48 / 48 |

Table S2b reports the Phase 5 end-to-end MAGSAC++ threshold (*τ*) sweep across all five active matchers on cropped AmalgaMatch (187 pairs, 20 px) and External-58 (58 pairs, 1% of diagonal), comparing *τ* = 5.5 native px, 10.0 native px, 2.0 matcher pixels, and 0.3% of the source diagonal (plotted in Fig. S2b). Widening *τ* from 5.5 px to 0.3% of the diagonal raised cropped AmalgaMatch successes on four of five matchers (by 3–9 pairs, including +9 on MA-RoMa and +9 on MINIMA-RoMa), but reduced quality-control AUROC across every active matcher and every score (*S*~inl~, two-stage, *S*~g~, and *n*~inl,*g*~) because looser inlier tolerances admit false correspondences on failed pairs. On External-58, accuracy changed by 0–1 pair while AUROCs remained 0.973–1.000. Setting *τ* = 5.5 px as the primary default therefore preserves peak discrimination when automated batch screening is prioritized, whereas 0.3% of the diagonal is an option when maximizing recall on high-resolution micrographs under visual review.

**Table S2b.** End-to-end MAGSAC++ threshold (*τ*) sweep across all five active matchers on cropped AmalgaMatch (187 pairs, 20 px) and External-58 (58 pairs, 1% of diagonal).

| Matcher | *τ* setting | AM 20 px successes | AM 2-stage AUROC | AM *n*~inl,*g*~ AUROC | AM *S*~g~ AUROC | Ext-58 1% successes | Ext-58 2-stage AUROC |
|---|---|---:|---:|---:|---:|---:|---:|
| MINIMA-SP+LG | 5.5 px / 10.0 px / 2 matcher px / 0.3% diag | 27 / 28 / 28 / 30 | 0.982 / 0.988 / 0.982 / 0.980 | 0.984 / 0.988 / 0.982 / 0.982 | 0.956 / 0.983 / 0.956 / 0.975 | 45 / 46 / 45 / 46 | 0.995 / 1.000 / 0.992 / 1.000 |
| MINIMA-LoFTR | 5.5 px / 10.0 px / 2 matcher px / 0.3% diag | 34 / 40 / 42 / 41 | 0.945 / 0.923 / 0.917 / 0.938 | 0.949 / 0.929 / 0.926 / 0.944 | 0.905 / 0.898 / 0.905 / 0.929 | 46 / 47 / 46 / 47 | 0.994 / 1.000 / 0.984 / 1.000 |
| MA-RoMa | 5.5 px / 10.0 px / 2 matcher px / 0.3% diag | 50 / 54 / 56 / 59 | 0.901 / 0.894 / 0.879 / 0.873 | 0.904 / 0.904 / 0.886 / 0.878 | 0.905 / 0.902 / 0.887 / 0.878 | 49 / 49 / 49 / 50 | 0.996 / 0.998 / 0.996 / 1.000 |
| RoMa v2 | 5.5 px / 10.0 px / 2 matcher px / 0.3% diag | 26 / 25 / 24 / 26 | 0.949 / 0.952 / 0.951 / 0.936 | 0.952 / 0.957 / 0.953 / 0.938 | 0.953 / 0.958 / 0.953 / 0.939 | 46 / 47 / 46 / 47 | 0.998 / 1.000 / 0.998 / 1.000 |
| MINIMA-RoMa | 5.5 px / 10.0 px / 2 matcher px / 0.3% diag | 58 / 64 / 63 / 67 | 0.917 / 0.917 / 0.896 / 0.892 | 0.917 / 0.913 / 0.891 / 0.886 | 0.919 / 0.916 / 0.892 / 0.889 | 48 / 48 / 48 / 49 | 0.973 / 0.960 / 0.977 / 0.996 |

*Note:* Dense-matcher 5.5 px counts in Phase 5 differ by 0–6 pairs from Phase 4 single-seed counts (e.g., MA-RoMa 50 vs. 56) due to fresh GPU process seeds on borderline pairs, consistent with Section S1; all four *τ* settings within each matcher ran under the same paired Phase 5 seed.

Table S2c summarizes the 1,280 px high-resolution input runs (30 AmalgaMatch pairs, including 10 raw/cropped STEM pairs), transferring the standard 832 px Youden cutoffs without recalibration, alongside coarse-to-fine zoom refinement on cropped MA-RoMa. At 1,280 px, 5 of 10 raw STEM pairs still locked on MA-RoMa (1 of 10 on MINIMA-RoMa) and 0 of 10 locked after cropping; applying 832 px two-stage cutoffs directly cut raw false accepts on MA-RoMa in half (from 8 with *S*~inl~ to 4 with two-stage) while matching recall (12 of 15).

**Table S2c.** High-resolution (1,280 px) input check with 832 px Youden cutoff transfer and coarse-to-fine zoom refinement (Torr GRIC).

| Experiment & cohort | Matcher | 20 px / 1% diag successes | Raw locks | *S*~g~ AUROC (20 px / 1% diag) | 832 px cutoff transfer (20 px TP/accepted; FP) |
|---|---|---:|---:|---|---|
| 1,280 px raw (30 AM pairs, incl. 10 STEM) | MA-RoMa | 15 / 19 of 30 | 5 of 10 | 0.929 / 0.976 | *S*~inl~: 12/20 (8 FP); 2-stage: 12/16 (4 FP); *S*~g~: 13/17 (4 FP) |
| 1,280 px cropped STEM (10 pairs) | MA-RoMa | 2 / 6 of 10 | 0 of 10 | 0.750 / 0.917 | *S*~inl~: 1/2 (1 FP); 2-stage: 1/2 (1 FP); *S*~g~: 1/2 (1 FP) |
| 1,280 px raw (30 AM pairs, incl. 10 STEM) | MINIMA-RoMa | 15 / 20 of 30 | 1 of 10 | 0.911 / 0.905 | *S*~inl~: 13/18 (5 FP); 2-stage: 13/18 (5 FP); *S*~g~: 12/15 (3 FP) |
| 1,280 px cropped STEM (10 pairs) | MINIMA-RoMa | 3 / 6 of 10 | 0 of 10 | 0.952 / 1.000 | *S*~inl~: 3/4 (1 FP); 2-stage: 3/4 (1 FP); *S*~g~: 1/1 (0 FP) |
| Coarse-to-fine zoom (67 cropped overlay) | MA-RoMa | 13 / 36 of 67 | 0 of 67 | 0.755 / 0.945 | Zoom did not increase locks; 1% diag AUROC 0.945 |
| Coarse-to-fine zoom (20 Multiscale/Slip) | MA-RoMa | 2 / 2 of 20 | 0 of 20 | 1.000 / 1.000 | Clean rejection on scale-mismatch failures |

Table S2d reports the complete scene-disjoint confusion matrices for every style in the 40-pair synthetic multi-vendor cohort across the five active matchers (200 runs per style; 1,000 pooled across the five vendor bar styles), separating lock false accepts (FP~lock~) from ordinary-failure false accepts (FP~ord~).

**Table S2d.** Scene-disjoint confusion matrices (TP / FP~lock~ / FP~ord~ / FN / TN) on the 40-pair synthetic multi-vendor suite (five active matchers, 200 runs per style, 15-scene disjoint Youden cutoffs).

| Style (positives / locks of 200) | *S*~inl~ | *n*~inl~ | *G*~8×8~ | 2-stage | *S*~g~ | *n*~inl,*g*~ |
|---|---|---|---|---|---|---|
| Clean unaltered (85 / 0) | 67/0/22 / 18/93 | 77/0/17 / 8/98 | 75/0/11 / 10/104 | 77/0/17 / 8/98 | 74/0/12 / 11/103 | 79/0/14 / 6/101 |
| Blank bar control (92 / 0) | 70/0/21 / 22/87 | 79/0/20 / 13/88 | 75/0/10 / 17/98 | 79/0/20 / 13/88 | 74/0/11 / 18/97 | 83/0/15 / 9/93 |
| Independent texture (91 / 0) | 66/0/17 / 25/92 | 77/0/15 / 14/94 | 75/0/9 / 16/100 | 77/0/13 / 14/96 | 71/0/12 / 20/97 | 82/0/15 / 9/94 |
| Shared texture, non-text (79 / 25) | 65/11/24 / 14/86 | 73/8/19 / 6/94 | 68/1/6 / 11/114 | 72/1/11 / 7/109 | 66/1/8 / 13/112 | 74/1/13 / 5/107 |
| Velox identical (72 / 40) | 61/24/37 / 11/67 | 67/26/35 / 5/67 | 58/7/17 / 14/104 | 66/1/6 / 6/121 | 59/1/6 / 13/121 | 66/2/12 / 6/114 |
| Zeiss identical (65 / 53) | 54/37/33 / 11/65 | 58/40/38 / 7/57 | 53/11/13 / 12/111 | 57/1/6 / 8/128 | 55/3/6 / 10/126 | 58/3/16 / 7/116 |
| Zeiss differing text (72 / 30) | 57/22/43 / 15/63 | 64/22/47 / 8/59 | 60/5/13 / 12/110 | 61/1/8 / 11/119 | 57/1/7 / 15/120 | 66/2/12 / 6/114 |
| JEOL identical (78 / 12) | 61/11/47 / 17/64 | 72/11/43 / 6/68 | 68/1/16 / 10/105 | 72/1/10 / 6/111 | 65/2/10 / 13/110 | 74/2/14 / 4/106 |
| TESCAN 3-line (64 / 66) | 53/46/38 / 11/52 | 55/48/41 / 9/47 | 49/11/16 / 15/109 | 54/2/8 / 10/126 | 52/1/8 / 12/127 | 54/3/14 / 10/119 |
| Pooled 5 vendor bars (351 / 201 of 1,000) | 286/140/198 / 65/311 | 316/147/204 / 35/298 | 288/35/75 / 63/539 | 310/6/38 / 41/605 | 288/8/37 / 63/604 | 318/12/68 / 33/569 |
| Floating interior + corner logo (87 / 22) | 63/12/32 / 24/69 | 77/12/26 / 10/75 | 72/3/10 / 15/100 | 77/11/26 / 10/76 | 65/8/13 / 22/92 | 76/8/19 / 11/86 |

---

## S3. Extended Quality-Control Ablations, Stratified Raw AUROCs, and Post-Warp Appearance Baselines

Tables S3a and S3b supplement Table 12 of the main text with component ablations (*S*~sp~, *S*~bg~, *A*~hull~), AURC, planar-feasible 156-pair AUROCs (excluding the 31 non-planar pairs verified by direct nonlinear optimization), raw AUROCs stratified by failure type (shortcut locks vs. ordinary finite-fit failures), border-width sensitivity from 8% to 15% (Fig. S1b), hull-area exponent sensitivity, finite-fit residual checks (confirming −*R*~res~ + +*R*~res~ = 1.000 identically after excluding invalid fits), Phase 3 cycle consistency (−*C*~cyc~) and 90° equivariance (−*E*~90~), post-warp mutual information (MI) and normalized gradient fields (NGF) up to 1,024 px with CLAHE, and full MA-ELoFTR rows.

**Table S3a.** Area under the risk–coverage curve (AURC, lower is better), planar-feasible 156-pair AUROC, and raw AUROC stratified by failure mode on AmalgaMatch (20 px tolerance, Torr GRIC).

| Matcher (condition) | AURC: *S*~inl~ / *n*~inl~ / 2-stage / *S*~g~ / *n*~inl,*g*~ | Planar-156 AUROC: *S*~inl~ / *n*~inl~ / 2-stage / *n*~inl,*g*~ | Raw AUROC vs. lock: *S*~inl~ / *n*~inl~ / *G*~8×8~ / 2-stage / *n*~inl,*g*~ | Raw AUROC vs. ordinary finite: *S*~inl~ / *n*~inl~ / *G*~8×8~ / 2-stage / *n*~inl,*g*~ |
|---|---|---|---|---|
| **Raw micrographs (187 pairs)** | | | | |
| MINIMA-SP+LG (23 pos, 65 lock, 58 ins.) | 0.824 / 0.781 / 0.623 / 0.627 / 0.623 | 0.622 / 0.727 / 0.999 / 0.999 | 0.209 / 0.280 / 1.000 / 1.000 / 1.000 | 0.702 / 0.977 / 0.997 / 0.994 / 0.995 |
| MA-ELoFTR* (4 pos, 65 lock, 9 ins.) | 0.975 / 0.915 / 0.900 / 0.913 / 0.900 | 0.686 / 0.916 / 0.998 / 0.998 | 0.315 / 0.750 / 1.000 / 1.000 / 1.000 | 0.846 / 0.995 / 1.000 / 0.998 / 0.998 |
| MINIMA-LoFTR (30 pos, 46 lock, 7 ins.) | 0.762 / 0.653 / 0.556 / 0.580 / 0.559 | 0.593 / 0.812 / 0.990 / 0.986 | 0.296 / 0.564 / 0.989 / 1.000 / 0.995 | 0.695 / 0.899 / 0.986 / 0.982 / 0.976 |
| MA-RoMa (49 pos, 25 lock, 0 ins.) | 0.511 / 0.511 / 0.449 / 0.438 / 0.437 | 0.813 / 0.813 / 0.925 / 0.934 | 0.710 / 0.710 / 0.996 / 1.000 / 0.998 | 0.879 / 0.879 / 0.912 / 0.925 / 0.933 |
| RoMa v2 (28 pos, 7 lock, 0 ins.) | 0.612 / 0.612 / 0.612 / 0.606 / 0.607 | 0.943 / 0.943 / 0.943 / 0.950 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.948 / 0.948 / 0.962 / 0.948 / 0.955 |
| MINIMA-RoMa (56 pos, 7 lock, 0 ins.) | 0.428 / 0.428 / 0.428 / 0.422 / 0.424 | 0.891 / 0.891 / 0.891 / 0.892 | 1.000 / 1.000 / 1.000 / 1.000 / 1.000 | 0.909 / 0.909 / 0.908 / 0.909 / 0.911 |
| **Cropped micrographs (187 pairs)** | | | | |
| MINIMA-SP+LG (27 pos) | 0.713 / 0.593 / 0.593 / 0.612 / 0.591 | 0.808 / 0.982 / 0.982 / 0.984 | — | — |
| MA-ELoFTR* (6 pos) | 0.938 / 0.873 / 0.887 / 0.902 / 0.880 | 0.808 / 0.976 / 0.824 / 0.941 | — | — |
| MINIMA-LoFTR (34 pos) | 0.649 / 0.544 / 0.543 / 0.574 / 0.541 | 0.767 / 0.944 / 0.944 / 0.949 | — | — |
| MA-RoMa (56 pos) | 0.454 / 0.454 / 0.454 / 0.441 / 0.439 | 0.846 / 0.846 / 0.846 / 0.858 | — | — |
| RoMa v2 (25 pos) | 0.635 / 0.635 / 0.635 / 0.632 / 0.633 | 0.956 / 0.956 / 0.956 / 0.960 | — | — |
| MINIMA-RoMa (57 pos) | 0.422 / 0.422 / 0.422 / 0.422 / 0.422 | 0.891 / 0.891 / 0.891 / 0.887 | — | — |

*Note:* Full 187-pair AUROCs for MA-ELoFTR (asterisk; 4 raw / 6 cropped positives): raw *S*~inl~ 0.665, *n*~inl~ 0.908, *G*~8×8~ 1.000, 2-stage 0.999, *S*~g~ 0.978, *n*~inl,g~ 0.999; cropped *S*~inl~ 0.819, *n*~inl~ 0.980, *G*~8×8~ 0.956, 2-stage 0.827, *S*~g~ 0.864, *n*~inl,g~ 0.950.

**Table S3b.** Component ablations, border-width and exponent sensitivity, finite-fit residual checks, Phase 3 cycle/90° checks, and post-warp MI/NGF baselines on AmalgaMatch (187 pairs, 20 px).

| Matcher | *S*~sp~ / *S*~bg~ / *A*~hull~ | *S*~g~ border 8/10/12/15% | *S*~g~ exp 0.25/0.5/1.0 | Finite-fit −*R*~res~ / +*R*~res~ (*n*~inv~) | Phase 3 −*C*~cyc~ / −*E*~90~ | Post-warp MI 512 / 1024 / +CLAHE | Post-warp NGF 512 / 1024 / +CLAHE |
|---|---|---|---|---|---|---|---|
| **Raw micrographs** | | | | | | | |
| MINIMA-SP+LG | 0.920 / 0.933 / 0.994 | 0.996 / 0.995 / 0.994 / 0.995 | 0.978 / 0.994 / 0.998 | 0.046 / 0.954 (58) | 0.607 / 0.622 | 0.592 / 0.592 / 0.636 | 0.893 / 0.895 / 0.926 |
| MA-ELoFTR* | 0.917 / 0.902 / 0.986 | 0.977 / 0.977 / 0.978 / 0.978 | 0.947 / 0.978 / 0.993 | 0.024 / 0.976 (9) | 0.640 / 0.554 | 0.564 / 0.582 / 0.563 | 0.715 / 0.711 / 0.810 |
| MINIMA-LoFTR | 0.753 / 0.878 / 0.932 | 0.952 / 0.951 / 0.950 / 0.949 | 0.925 / 0.950 / 0.969 | 0.102 / 0.898 (7) | 0.833 / 0.609 | 0.433 / 0.434 / 0.494 | 0.838 / 0.833 / 0.861 |
| MA-RoMa | 0.892 / 0.942 / 0.856 | 0.942 / 0.942 / 0.943 / 0.944 | 0.944 / 0.943 / 0.940 | 0.458 / 0.542 (0) | 0.815 / 0.588 | 0.542 / 0.548 / 0.599 | 0.640 / 0.622 / 0.633 |
| RoMa v2 | 0.958 / 0.951 / 0.963 | 0.958 / 0.959 / 0.959 / 0.959 | 0.956 / 0.959 / 0.963 | 0.460 / 0.540 (0) | 0.904 / 0.781 | 0.726 / 0.731 / 0.760 | 0.732 / 0.727 / 0.765 |
| MINIMA-RoMa | 0.920 / 0.910 / 0.885 | 0.919 / 0.918 / 0.917 / 0.915 | 0.915 / 0.917 / 0.919 | 0.543 / 0.457 (0) | 0.852 / 0.474 | 0.580 / 0.582 / 0.594 | 0.664 / 0.687 / 0.708 |
| **Cropped micrographs** | | | | | | | |
| MINIMA-SP+LG | 0.960 / 0.823 / 0.977 | 0.959 / 0.957 / 0.956 / 0.960 | 0.912 / 0.956 / 0.978 | 0.095 / 0.905 (59) | 0.905 / 0.625 | 0.748 / 0.756 / 0.818 | 0.890 / 0.897 / 0.930 |
| MA-ELoFTR* | 0.922 / 0.731 / 0.976 | 0.918 / 0.889 / 0.864 / 0.805 | 0.807 / 0.864 / 0.925 | 0.092 / 0.908 (9) | 0.970 / 0.573 | 0.656 / 0.678 / 0.729 | 0.676 / 0.644 / 0.719 |
| MINIMA-LoFTR | 0.901 / 0.806 / 0.938 | 0.907 / 0.907 / 0.905 / 0.906 | 0.871 / 0.905 / 0.933 | 0.200 / 0.800 (6) | 0.917 / 0.596 | 0.567 / 0.574 / 0.642 | 0.824 / 0.831 / 0.863 |
| MA-RoMa | 0.883 / 0.876 / 0.829 | 0.885 / 0.885 / 0.885 / 0.884 | 0.883 / 0.885 / 0.884 | 0.611 / 0.389 (0) | 0.844 / 0.636 | 0.614 / 0.628 / 0.681 | 0.662 / 0.661 / 0.671 |
| RoMa v2 | 0.966 / 0.964 / 0.954 | 0.967 / 0.967 / 0.967 / 0.966 | 0.966 / 0.967 / 0.969 | 0.464 / 0.536 (0) | 0.918 / 0.779 | 0.741 / 0.753 / 0.790 | 0.786 / 0.820 / 0.855 |
| MINIMA-RoMa | 0.916 / 0.907 / 0.888 | 0.914 / 0.914 / 0.913 / 0.911 | 0.912 / 0.913 / 0.914 | 0.630 / 0.370 (0) | 0.866 / 0.492 | 0.618 / 0.626 / 0.654 | 0.723 / 0.764 / 0.785 |

---

## S4. Descriptive Learn-Then-Test (LTT) Calibration and Multi-Matcher Ensemble Selection

We evaluated fixed-sequence Learn-Then-Test (LTT) calibration (*α* = 0.10, *δ* = 0.05) on cropped AmalgaMatch using *S*~g~ over a strictly data-independent 200-point grid *λ* ∈ {1.000, 0.995, …, 0.005}, scanning strictly downward and halting at the first grid point whose one-sided 95% Clopper–Pearson upper bound exceeded *α*. Because AmalgaMatch pairs are clustered within 35 scenes across six distinct microscopy workflows, pair-level binomial bounds are descriptive rather than finite-sample guaranteed under cross-group shift or intra-scene dependence.

Table S4a and Figure S2a summarize both the pre-registered confirmatory leave-one-group-out (LOGO) test at 20 px and exploratory tests at 1% of the diagonal under LOGO and across 100 in-domain 50/50 scene-level splits (holding out complete scenes rather than individual pairs). At 20 px LOGO under Torr GRIC, five of six matchers abstained completely and MINIMA-RoMa accepted 26 of 69 pairs in the held-out DislocationCharacterization fold (26 of 187 pooled, 13.9% coverage) at 46.2% held-out error (12 of 26 failed), demonstrating failure of cross-workflow risk guarantees. At 1% of the diagonal under LOGO, MA-RoMa accepted 32 of 187 pairs across two folds (27 of 69 in DislocationCharacterization with 2 failures and 5 of 13 in Multiscale with 0 failures; 6.3% pooled error), while MINIMA-RoMa accepted 76 of 187 pairs (40.6% coverage, 4.0% pooled error, with 0/31, 0/20, and 0/17 failures on DislocationCharacterization, SameSlice, and SerialSectioning, 1/6 on Multiscale, and 2/2 on SlipPartitioning). Across 100 in-domain 50/50 scene splits at 1% of the diagonal, MINIMA-RoMa activated on 53 of 100 splits (mean held-out error 7.1%, ≤ 10% on 67.9% of active splits; mean coverage 38.2%) and MA-RoMa activated on 8 of 100 splits (mean error 13.1%).

**Table S4a.** Descriptive fixed-grid LTT calibration (*α* = 0.10, *δ* = 0.05, grid 1.000 to 0.005 in 200 steps) on cropped AmalgaMatch (187 pairs, Torr GRIC) using *S*~g~.

| Matcher (cropped) | Confirmatory 20 px LOGO: accepted (cov.) / error | Exploratory 1% diag LOGO: accepted (cov.) / error | In-domain 50/50 scene splits (1% diag, 100 splits): active / mean error / % ≤ 10% / mean cov. |
|---|---|---|---|
| MINIMA-SP+LG | 0 (0.0%) / N/A | 0 (0.0%) / N/A | 0 / N/A / N/A / N/A |
| MA-ELoFTR | 0 (0.0%) / N/A | 0 (0.0%) / N/A | 0 / N/A / N/A / N/A |
| MINIMA-LoFTR | 0 (0.0%) / N/A | 0 (0.0%) / N/A | 0 / N/A / N/A / N/A |
| MA-RoMa | 0 (0.0%) / N/A | 32 (17.1%) / 6.3% | 8 / 13.1% / 12.5% / 50.1% |
| RoMa v2 | 0 (0.0%) / N/A | 0 (0.0%) / N/A | 0 / N/A / N/A / N/A |
| MINIMA-RoMa | 26 (13.9%) / 46.2% | 76 (40.6%) / 4.0% | 53 / 7.1% / 67.9% / 38.2% |

Table S4b summarizes multi-matcher ensemble selection across all six cropped architectures on AmalgaMatch (Torr GRIC) and across 15 candidate pipelines in Phase 2 (55 external pairs). On cropped AmalgaMatch at 20 px, choosing the matcher with highest raw *S*~g~ increased successes from 57 (MINIMA-RoMa alone) to 65 of 187 (12 gained vs. 4 lost; exact two-sided McNemar *p* = 0.077, non-significant; six-matcher oracle 77 of 187), while cutoff-normalized *S*~g~ and *S*~inl~ yielded 59 of 187 (*p* = 0.832 and 0.815). At 1% of the diagonal, raw *S*~g~ selection reached 96 vs. 93 of 187 (*p* = 0.648; oracle 111 of 187). On Phase 2 external pairs (55 pairs), selecting among 15 candidates by *n*~inl~ reached 50 of 55 vs. 47 of 55 for the best single pipeline (3 gained vs. 0 lost; exact two-sided McNemar *p* = 0.250, one-sided *p* = 0.125). In raw 15-candidate screening on AmalgaMatch, cross-candidate transform consensus (*S*~cons~, AUROC 0.718) and combined rank (*S*~rank~, AUROC 0.796) trailed single-pass *S*~inl~ (0.854) because multiple candidates co-locked onto the same data bars.

**Table S4b.** Multi-matcher ensemble selection on cropped AmalgaMatch (187 pairs, Torr GRIC) and Phase 2 external pairs (55 pairs).

| Dataset & tolerance | Best single model | Selection rule | Selected successes | Discordant (won / lost) | Exact two-sided McNemar *p* | Oracle |
|---|---|---|---:|---:|---:|---:|
| AmalgaMatch cropped (20 px) | MINIMA-RoMa (57/187) | Highest *S*~inl~ | 59/187 | 10 / 8 | 0.815 | 77/187 |
| AmalgaMatch cropped (20 px) | MINIMA-RoMa (57/187) | Highest raw *S*~g~ | 65/187 | 12 / 4 | 0.077 | 77/187 |
| AmalgaMatch cropped (20 px) | MINIMA-RoMa (57/187) | Highest cutoff-normalized *S*~g~ | 59/187 | 12 / 10 | 0.832 | 77/187 |
| AmalgaMatch cropped (1% diag) | MA-RoMa (93/187) | Highest *S*~inl~ | 85/187 | 7 / 15 | 0.134 | 111/187 |
| AmalgaMatch cropped (1% diag) | MA-RoMa (93/187) | Highest raw *S*~g~ | 96/187 | 11 / 8 | 0.648 | 111/187 |
| AmalgaMatch cropped (1% diag) | MA-RoMa (93/187) | Highest cutoff-normalized *S*~g~ | 86/187 | 3 / 10 | 0.092 | 111/187 |
| Phase 2 external (20 px, 15 cand.) | Best single (47/55) | Highest *n*~inl~ | 50/55 | 3 / 0 | 0.250 (0.125 one-sided) | 52/55 |

**Figure S2.** Descriptive Learn-Then-Test (LTT) calibration and end-to-end MAGSAC++ threshold (*τ*) trade-off. **(a)** Coverage and held-out error under fixed-grid LTT (*α* = 0.10, *δ* = 0.05) on cropped AmalgaMatch for LOGO at 20 px and 1% of the diagonal plus 100 in-domain 50/50 scene-level splits. **(b)** Phase 5 end-to-end sweep of *τ* (5.5 px, 10.0 px, 2 matcher px, and 0.3% of diagonal) showing the trade-off between 20 px registration accuracy and two-stage quality-control AUROC across all five active matchers.

---

## S5. Protocol History, Commit Provenance, and Execution Completeness

Table S5 archives the time-stamped Git commits, protocol updates, execution counts, and cross-hardware verification checks across all five evaluation phases (27,608 total GPU registration runs plus 298 holdout image evaluations, with zero infrastructure errors across all 22,559 new runs). Three historical methodological refinements recorded in earlier commits are documented here for full transparency:

1. **Model selection:** Baseline screening and Phases 1–3 used an unequal-set heuristic comparing affine and homography inlier counts before Phase 4 replaced it with Torr's (1998) scale-invariant GRIC evaluated over the full correspondence set (Table S2a).
2. **Banner detector evolution:** The initial Velox-tuned banner detector (*v*1) achieved 0 of 40 recall on synthetic TESCAN 3-line bars and 18 of 110 single-image false positives on external bar-free micrographs before Phase 4 introduced the multi-vendor pixel-band detector (*v*2: 37–40 of 40 recall on synthetic banners, 3 of 110 band-mode false positives on external bar-free images) and Phase 5 benchmarked both against TIFF headers and RapidOCR on 298 untouched micrographs (0 of 141 false positives for RapidOCR and gated pixel-band plus OCR).
3. **Equivariance perturbation:** Phase 3 initially tested 90° target rotation (−*E*~90~), which penalized pretrained matchers trained on upright imagery (AUROC 0.474–0.781, Table S3b); Phase 4 replaced it with small-angle +7° rotation and 90% interior cropping.

**Table S5.** Time-stamped repository provenance, execution completeness, and cross-hardware verification across Phases 1–5.

| Phase / item | Git commit(s) | Scope & execution completeness | Key verification detail |
|---|---|---|---|
| Baseline screening | Public archive | 5,049 runs (15 candidate pipelines on 187 AM pairs) | Identified 42 STEM shortcut false accepts under *S*~inl~ ≥ 0.1711 |
| Phase 1 (bar removal & sham) | 91c8b67 / ae57397 | 708 runs (0 infrastructure errors) | Cross-hardware check: 360/360 runs within 1 px of baseline |
| Phase 2 (four-lab external pool) | a59cb01 / f328135 / dc71e54 | 1,615 runs (0 infrastructure errors) | Manual landmark check on 17 NIST pairs (6 landmarks each) |
| Phase 3 (six-matcher QC & bars) | d78134e / 1265e10 / 9af7a00 | 2,850 runs (0 infrastructure errors; AWS L40S) | L40S vs. baseline MA-RoMa: 179/187 (95.7%) 20 px agreement, identical locks |
| Phase 4 (GRIC, multi-vendor, 5-seed, 1,280 px) | fbefaaf / 45647b1 | 10,371 runs (0 infrastructure errors; AWS L40S) | 59/59 unit tests passing; 58/9/7 matcher-insufficient raw AM runs on SP+LG / MA-ELoFTR / LoFTR |
| Phase 5 pre-inspection code lock | ef69de6 | Pipeline modules locked before inspecting any Phase 5 vendor archive | Verified unchanged relative to ef69de6 through all Phase 5 execution |
| Phase 5 (untouched non-Velox, controls, NIST OM–BSE, *τ* sweep) | 12e7ebb / 792602c | 7,015 GPU runs + 298 holdout images (0 infrastructure errors; AWS L40S) | Modules: 5A (298 img), 5B real (435), 5B GT (480), 5C (1,000), 5D (200), 5E (4,900) |
