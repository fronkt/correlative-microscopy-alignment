---
title: "Supplementary Information: Burned-In Instrument Data Bars and Matching Locks in Correlative Electron Microscopy"
---

# Supplementary Information

**Burned-In Instrument Data Bars and Matching Locks in Correlative Electron Microscopy**

**Frank Cai**

Purdue University, West Lafayette, IN, USA

Correspondence: Frank Cai (frankyc11223@gmail.com). ORCID: 0009-0003-0041-1459

---

## S1. Study Inventory, Endpoint Classification, and Dataset Crosswalk

All experiments were archived in the public repository alongside per-run CSV logs and split manifests (Table S1a). Pre-specified endpoints defined prior to external vendor archive collection are separated from exploratory endpoints added after initial inspection of AmalgaMatch, including negative outcomes (Table S1b). Table S1c maps all 187 AmalgaMatch pairs across six characterization workflows, 19 specimen subclasses, 35 fine acquisition scenes, and four overlay classes; the complete pair-level manifest is archived in the repository as amalgamatch_187_inventory.csv.

**Table S1a.** Evaluation counts across experimental stages archived in the public repository.

| Experiment | Scope and primary evaluation | Pairs or images | Evaluators and conditions | Total runs |
|---|---|---:|---|---:|
| Initial AmalgaMatch screen | Candidate quality-control screening on AmalgaMatch | 187 pairs | 15 matcher and preprocessing configurations plus ground-truth fits and seed checks | 5,049 |
| Paired bar removal | Velox banner cropping and bar-free sham controls | 90 pairs | 4 dense pipelines across 67 overlay pairs, 20 sham pairs, and 3 controls | 708 |
| External laboratory pool | Four-laboratory external cohort assembly and manual checks | 95 pairs (58 primary) | 15 matcher configurations plus planar and non-planar ground-truth fits | 1,615 |
| Six-matcher core benchmark | Banner removal, synthetic injection, and quality-control scores | 245 pairs | 6 matchers across AmalgaMatch raw, crop, fill, sham, synthetic, and External-58 | 2,850 |
| Model selection and variance | GRIC stratification, multi-vendor controls, five-seed sweeps, 1,280 px check | 245 pairs | Main and equivariance (2,764), multi-vendor (3,312), five-seed (4,128), 1,280 px (167) | 10,371 |
| Holdout archive expansion | External vendor archives and asymmetric banner controls | 298 images; 346 pairs | Detector benchmark plus 5 matchers across real and asymmetric suites | 7,015 |
| End-to-end screening suite | Automated OCR-hybrid cropping, edge controls, five-seed decoupled thresholds | 498 images; 412 pairs | 6 matchers across real (43), contrast-perturbed (35), edge (24), synthetic (40 × 5), AmalgaMatch, and decoupled sweeps | 50,700 |
| Expanded baseline suite | Tiled OCR-hybrid, standalone OCR, adaptive band, blind 18% and 20% crops, five-seed dense AmalgaMatch (10,000 iterations) | 498 images; 446 pairs | 6 matchers across real non-overlapping (24), contrast-perturbed (35), AmalgaMatch (187; 5 dense seeds), and exact-mask synthetic (40 × 5) | 19,068 |

*Note:* The expanded baseline suite comprises 295 runs per matcher on real non-overlapping and contrast-perturbed pairs, 935 runs per sparse or semi-dense matcher and 2,431 five-seed runs per dense matcher on AmalgaMatch, and 1,200 runs per matcher on the 40-pair × 5-vendor synthetic suite. All 97,376 GPU runs completed without runtime exceptions.

**Table S1b.** Classification of pre-specified and exploratory endpoints and observed outcomes.

| Endpoint | Evaluation criterion | Outcome | Classification |
|---|---|---|---|
| Real STEM banner removal and *S*~inl~ false acceptances | Remove Velox matching locks and reduce *S*~inl~ ≥ 0.1711 false acceptances | Met: five-seed dense locks fell from 43.4 to 0; false acceptances fell from 42 to 14 | Pre-specified |
| Six-matcher banner removal and synthetic injection | Remove locks on 67 Velox and C103 pairs and synthetic banners | Met: Velox locks fell to 0 on 5 matchers and 1 on MINIMA-LoFTR | Pre-specified |
| Spatial-hull score *S*~g~ versus *S*~inl~ | Higher AUROC on AmalgaMatch at 20 px | Met on sparse and semi-dense matchers; tied on remediated dense matchers | Pre-specified |
| Cross-group Learn-Then-Test risk control (*α* = 0.10, 20 px) | Held-out error ≤ 10% across six workflows | Not met: 5 matchers abstained (*n* < 29); MINIMA-RoMa yielded 46.2% error (12/26) | Pre-specified |
| Holdout vendor banner detection | Code locked before downloading external Zenodo archives | Met on locked holdout (232 files): 157/157 opaque, 34/38 transparent, 6/6 corner boxes, 0/31 bar-free false positives | Pre-specified |
| Tiled OCR-hybrid, blind 18% and 20% crops, adaptive pixel-band, post-remediation screening, and cluster-disjoint calibration | Paired cluster-bootstrap differences, per-matcher held-out precision, and target-batch calibration | Tiled OCR-hybrid cleared wide-panorama locks; blind 18%–20% crops eliminated locks while losing 9–10% more image area; small-sample calibration succeeded on External-58 but failed on AmalgaMatch | Exploratory |

**Table S1c.** AmalgaMatch-187 crosswalk mapping six workflows, 19 specimen subclasses, 35 acquisition scenes, split assignments, and overlay classes.

| Workflow | Pairs | Subclasses (19) | Fine scenes (35) | Train / Test (10 / 9 subclasses) | Overlay breakdown |
|---|---:|---:|---:|---:|---|
| DislocationCharacterization | 69 | 4 | 4 | 50 / 19 | 66 Velox bottom banners, 1 undocumented Ti~3~AlC~2~ scale bar, 2 bar-free |
| FractureSurfaces | 6 | 1 | 3 | 6 / 0 | 6 C103 corner scale-bar pairs (1 pair shares corners on both images) |
| Multiscale | 13 | 4 | 4 | 1 / 12 | 13 bar-free |
| SameSlice | 26 | 3 | 7 | 5 / 21 | 26 bar-free |
| SerialSectioning | 42 | 5 | 15 | 28 / 14 | 42 bar-free |
| SlipPartitioning | 31 | 2 | 2 | 31 / 0 | 31 bar-free |
| **Total** | **187** | **19** | **35** | **121 / 66** | **66 Velox + 6 C103 + 1 Ti~3~AlC~2~ + 114 bar-free = 187** |

*Note:* Automated path checks verify zero shared full image paths across the 10-training / 9-test subclass boundary and zero shared full image paths across the 15-scene calibration (96 pairs) and 20-scene synthetic (91 pairs) split. Because the 20 AmalgaMatch pairs used in the 40 × 5 synthetic suite span 12 specimen subclasses, end-to-end synthetic screening cutoffs exclude all 12 touched subclasses completely (leaving 93 calibration pairs across 7 disjoint subclasses). Across the 498-micrograph detection collection, 266 files belong to the development set (AmalgaMatch and External-58: 29 opaque, 8 overlaid corner boxes, 1 discovered Ti~3~AlC~2~ scale bar, 228 bar-free) and 232 belong to the locked holdout (157 opaque, 38 transparent, 6 overlaid corner boxes, 31 bar-free); by specimen domain, 449 are materials micrographs, 44 are biological SEM micrographs (Zeiss GeminiSEM 360 sensilla), and 5 are geological SEM micrographs (JEOL stromatolite controls).

---

## S2. Five-Seed Stochasticity, Real Velox Remediation, MA-ELoFTR Scale-Gap Diagnostics, and Calibrated Cutoffs

Dense warp regressors sample correspondences stochastically during refinement, producing outcome flips across random seeds even on identical bar-free images (Fig. S1a; Table S2a). On the 67 real AmalgaMatch overlay pairs (66 Velox STEM pairs plus the 1 shared-corner C103 pair), cropping significantly increased MA-RoMa accuracy relative to raw inputs (+11.9 percentage points, pair-cluster 95% CI [+4.1, +20.5]), while paired differences between cropping, zero-edit masking, and matched-noise fill had 95% CIs spanning zero on all three dense matchers (Table S2a). On MA-ELoFTR, testing lower confidence thresholds (0.05) with either aspect-preserving long-side resizing or square stretching produced nearly identical accuracy on AmalgaMatch (4 to 6 of 187) and identical accuracy on External-58 (12 of 58: 12/21 on 2.0×-scale NIST IN625, 0/20 on 2.47×-scale NIST IN718, and 0/17 on CrossModal-17), showing that its low yield stems from Efficient LoFTR's scale-gap ceiling rather than solely from aspect-ratio distortion. Table S2b lists per-matcher calibrated screening cutoffs on remediated AmalgaMatch, including dense-matcher failure inlier inflation statistics showing why bar-free dense failures still accumulate thousands of geometric inliers.

**Table S2a.** Five-seed stochasticity on 20 bar-free sham pairs, six-matcher remediation on 67 real Velox and C103 pairs (with pair-cluster 95% CIs), and MA-ELoFTR scale-gap diagnostics.

| Experiment or cohort | Matcher | Outcome (mean ± SD or count) | Paired differences and detail |
|---|---|---|---|
| Sham five-seed flips (20 bar-free pairs) | MINIMA-SP+LG / MA-ELoFTR / MINIMA-LoFTR | 0.0% / 0.0% / 0.0% on identical inputs | Sham 8.6% crop: 0%, 0%, 5%; noise fill: 0%, 0%, 0% |
| Sham five-seed flips (20 bar-free pairs) | MA-RoMa / RoMa v2 / MINIMA-RoMa | Identical: 12.5% / 3.8% / 2.5% | Sham 8.6% crop: 14.0%, 7.0%, 15.0%; noise fill: 20.0%, 7.0%, 15.0% |
| Real 67 overlay pairs (locks: raw / mask / crop / fill) | MINIMA-SP+LG | 65 / 0 / 0 / 0 | Accurate ≤ 20 px: 0 / 6 / 4 / 7 |
| Real 67 overlay pairs (locks: raw / mask / crop / fill) | MA-ELoFTR | 65 / 11 / 0 / 0 | Accurate ≤ 20 px: 0 / 0 / 2 / 1 |
| Real 67 overlay pairs (locks: raw / mask / crop / fill) | MINIMA-LoFTR | 46 / 2 / 1 / 1 | Accurate ≤ 20 px: 0 / 2 / 4 / 0 |
| Real 67 overlay pairs (locks: raw / mask / crop / fill) | MA-RoMa (5 seeds) | 28.8 ± 3.3 / 0 / 0 / 0 | Accurate: 4.6 / 10.6 / 12.4 / 12.4; crop − raw +11.9 pp [+4.1, +20.5], crop − mask +3.0 pp [−2.2, +8.6], crop − fill −0.4 pp [−3.7, +3.0] |
| Real 67 overlay pairs (locks: raw / mask / crop / fill) | RoMa v2 (5 seeds) | 7.2 ± 1.5 / 0 / 0 / 0 | Accurate: 11.8 / 11.6 / 9.4 / 11.0; crop − raw −3.4 pp [−10.8, +3.0], crop − mask −3.4 pp [−10.8, +3.0], crop − fill −3.0 pp [−8.2, +1.1] |
| Real 67 overlay pairs (locks: raw / mask / crop / fill) | MINIMA-RoMa (5 seeds) | 7.4 ± 0.9 / 0 / 0 / 0 | Accurate: 19.2 / 19.6 / 19.6 / 20.2; crop − raw +0.4 pp [−4.9, +6.0], crop − mask −0.8 pp [−7.1, +5.6], crop − fill −1.5 pp [−7.8, +4.9] |
| MA-ELoFTR positive control (translation shifts) | MA-ELoFTR (threshold 0.20) | 100.0% within 5 px on (+120, +50) px shifts | 8,922–8,926 matches on 1,600 × 1,600 and 1,200 × 1,800 NIST BSE |
| MA-ELoFTR resize and threshold ablation | Default (0.20) / 0.05 aspect-preserving / 0.05 square stretch | AmalgaMatch ≤ 20 px: 4 / 4 / 6 of 187 | External-58 ≤ 1% diagonal: 12 / 12 / 12 of 58 (12/21 IN625 at 2.0× scale, 0/20 IN718 at 2.47× scale, 0/17 CrossModal-17) |

**Table S2b.** Calibrated per-matcher screening cutoffs on remediated AmalgaMatch (Torr GRIC, *τ* = 5.5 px) across all six neural matchers.

| Calibration set and criterion | Matcher | *S*~inl~ | *n*~inl~ / 2-stage | *G*~8×8~ | *S*~g~ | *n*~inl,*g*~ |
|---|---|---:|---:|---:|---:|---:|
| **All 187 remediated pairs (20 px, Youden / 5% FPR)** | | | | | | |
| Youden / 5% FPR | MINIMA-SP+LG | 0.200 / 0.879 | 14 / 27 | 0.141 / 0.250 | 0.166 / 0.166 | 3.38 / 14.17 |
| Youden / 5% FPR | MA-ELoFTR | 0.032 / 0.336 | 23 / 35 | 0.094 / 0.156 | 0.075 / 0.075 | 1.98 / 11.62 |
| Youden / 5% FPR | MINIMA-LoFTR | 0.207 / 0.511 | 86 / 107 | 0.328 / 0.297 | 0.069 / 0.142 | 26.59 / 45.96 |
| Youden / 5% FPR | MA-RoMa | 0.222 / 0.664 | 2,221 / 6,640 | 0.500 / 0.875 | 0.137 / 0.419 | 1,400.1 / 4,058.8 |
| Youden / 5% FPR | RoMa v2 | 0.351 / 0.344 | 1,756 / 1,721 | 0.469 / 0.703 | 0.271 / 0.239 | 1,401.8 / 1,261.4 |
| Youden / 5% FPR | MINIMA-RoMa | 0.245 / 0.571 | 2,446 / 5,712 | 0.609 / 1.000 | 0.223 / 0.484 | 2,425.5 / 5,166.5 |
| **15-scene disjoint calibration (96 pairs, 20 px, Youden / 5% FPR)** | | | | | | |
| Disjoint Youden / 5% FPR | MINIMA-SP+LG | 0.232 / 0.994 | 14 / 49 | 0.141 / 0.453 | 0.171 / 0.204 | 3.38 / 27.60 |
| Disjoint Youden / 5% FPR | MA-ELoFTR | 0.032 / 0.227 | 23 / 81 | 0.094 / 0.250 | 0.005 / 0.035 | 7.04 / 37.05 |
| Disjoint Youden / 5% FPR | MINIMA-LoFTR | 0.248 / 0.401 | 110 / 155 | 0.328 / 0.328 | 0.069 / 0.144 | 26.59 / 65.01 |
| Disjoint Youden / 5% FPR | MA-RoMa | 0.095 / 0.889 | 951 / 8,894 | 0.516 / 0.953 | 0.055 / 0.617 | 880.1 / 6,122.8 |
| Disjoint Youden / 5% FPR | RoMa v2 | 0.351 / 0.416 | 1,756 / 2,080 | 0.703 / 0.875 | 0.271 / 0.304 | 1,401.8 / 1,683.5 |
| Disjoint Youden / 5% FPR | MINIMA-RoMa | 0.245 / 0.897 | 2,446 / 8,973 | 0.609 / ∞ | 0.223 / 0.765 | 1,321.6 / 7,755.0 |

*Note:* Dense-failure inlier inflation on remediated AmalgaMatch (valid fits with *ε* > 20 px vs. accurate-fit median *n*~inl~): MINIMA-SP+LG failure median 4 (P90 17, max 113; accurate median 106), MA-ELoFTR 5 (P90 20, max 294; accurate 582), MINIMA-LoFTR 13 (P90 72, max 295; accurate 299), MA-RoMa 584 (P90 4,229, max 9,798; accurate 4,103), RoMa v2 84 (P90 1,137, max 4,296; accurate 2,556), and MINIMA-RoMa 723 (P90 3,195, max 9,712; accurate 4,778).

**Figure S1.** Five-seed stochasticity on bar-free sham pairs and border-gate false rejections on edge-localized microstructures. **(a)** Mean outcome change rate relative to seed 0 across 20 bar-free sham pairs under identical inputs, 8.6% sham cropping, and 8.6% sham noise fill. **(b)** Border-gate trigger rate on the 96 raw non-overlapping locks versus false-rejection rate across 118 accurate fits on 24 bar-free edge-localized controls for outer border widths (12%, 15%, 18%, 20%) and inlier collinearity (< 0.04).

---

## S3. Five-Seed Paired Dense Remediation, Asymmetric Controls, and Per-Matcher Real-Vendor Breakdowns

On the 24-pair × 4-vendor five-seed dense comparison (Table S3a), OCR-hybrid cropping exceeded correspondence masking by 4.0 to 5.2 percentage points, though all pair-cluster 95% CIs included zero; cropping and matched-noise fill stayed within −0.4 to +1.5 percentage points (all CIs included zero). Asymmetric controls (Table S3b) demonstrate why matching locks are concentrated in same-instrument dual-banner workflows: mismatched-vendor and single-sided banners produced 0/200 frame locks and only 3/200 outer-12% border triggers. Table S3c disaggregates raw banner-dominated fits and union locks by matcher and vendor across the three real multi-vendor cohorts, showing that all 15/114 raw banner-dominated fits on the 19 overlapping pairs arose from sparse and semi-dense matchers (0/57 across the three dense matchers), whereas all six matchers locked heavily on non-overlapping negatives.

**Table S3a.** Five-seed 24-pair × 4-vendor dense remediation: mean ± SD accurate alignments (of 96), mean union locks, and pair-cluster 95% CIs for paired accuracy differences (in percentage points, pp).

| Dense matcher | Raw accurate (±SD) / locks | Mask accurate (±SD) / locks | Crop accurate (±SD) / locks | Fill accurate (±SD) / locks | Crop − Mask Δ [95% CI] | Crop − Fill Δ [95% CI] |
|---|---:|---:|---:|---:|---:|---:|
| MA-RoMa | 27.6 ± 1.7 / 52.0 | 30.4 ± 0.6 / 0.8 | 34.2 ± 1.3 / 8.0 | 32.8 ± 1.8 / 10.2 | +4.0 pp [+0.0, +10.8] | +1.5 pp [−5.2, +9.8] |
| RoMa v2 | 22.4 ± 2.7 / 32.2 | 20.6 ± 0.9 / 4.8 | 25.2 ± 1.3 / 3.2 | 23.8 ± 1.5 / 4.2 | +4.8 pp [−1.5, +13.5] | +1.5 pp [−10.0, +13.5] |
| MINIMA-RoMa | 33.4 ± 0.9 / 21.0 | 27.8 ± 2.0 / 1.4 | 32.8 ± 1.1 / 1.0 | 33.2 ± 1.1 / 1.8 | +5.2 pp [−6.7, +18.5] | −0.4 pp [−7.3, +7.3] |

*Note:* Untiled 640-px OCR-hybrid was used in this five-seed sweep; residual locks concentrated on wide AF9628 panoramas where native-resolution edge tiling removes the failure (Table 5 in the main text).

**Table S3b.** Asymmetric and fixed-pixel banner controls on 40 pairs (200 runs per condition across the five active matchers).

| Condition (200 runs each) | Accurate (≤ 20 px) | Frame locks | Border triggers (*f*~border,12~ > 0.50) | Frame ∪ border | Disjoint *S*~inl~ accepted |
|---|---:|---:|---:|---:|---:|
| Fixed-pixel TESCAN (90 px) | 91 | 2 | 28 | 28 | 13 |
| Fixed-pixel Zeiss (81 px) | 88 | 1 | 20 | 20 | 8 |
| Mismatched Zeiss and TESCAN | 90 | 0 | 3 | 3 | 2 |
| Single-sided Zeiss (raw) | 89 | 0 | 3 | 3 | 1 |
| Single-sided Zeiss (cropped) | 87 | 0 | 4 | 4 | 0 |

*Note:* Border triggers reflect *f*~border,12~ > 0.50 rather than independent ground-truth banner masks; two-stage screening rejects *f*~border,12~ > 0.50 by construction and is therefore omitted from this table.

**Table S3c.** Per-matcher by per-vendor raw lock breakdown across real overlapping (3 vendors, banner-dominated fits), real non-overlapping (4 vendors, union locks), and contrast-perturbed ground-truth (5 vendors, union locks) cohorts.

| Cohort and vendor subset | Pairs | MINIMA-SP+LG | MA-ELoFTR | MINIMA-LoFTR | MA-RoMa | RoMa v2 | MINIMA-RoMa | All-6 total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real 3-vendor overlapping (banner-dominated fits)** | | | | | | | | |
| Zeiss Crossbeam Ni micropillars | 8 | 1/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 1/48 |
| FEI DualBeam cement ablation | 5 | 0/5 | 2/5 | 0/5 | 0/5 | 0/5 | 0/5 | 2/30 |
| FEI DualBeam C~3~S beam damage | 3 | 3/3 | 2/3 | 1/3 | 0/3 | 0/3 | 0/3 | 6/18 |
| Hitachi S4800 multi-kV transparent | 3 | 2/3 | 2/3 | 2/3 | 0/3 | 0/3 | 0/3 | 6/18 |
| **Real 4-vendor non-overlapping (union locks)** | | | | | | | | |
| Zeiss SUPRA biocarbon | 6 | 6/6 | 6/6 | 6/6 | 5/6 | 2/6 | 5/6 | 30/36 |
| TESCAN LYRA3 metal alloys | 6 | 5/6 | 5/6 | 5/6 | 2/6 | 4/6 | 5/6 | 26/36 |
| TESCAN Vega (17%-tall 4-line bar) | 3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 3/3 | 18/18 |
| JEOL JSM-IT500HR solid bar | 3 | 2/3 | 3/3 | 3/3 | 0/3 | 0/3 | 0/3 | 8/18 |
| JEOL Nd-Fe-B transparent overlay | 3 | 2/3 | 0/3 | 1/3 | 0/3 | 0/3 | 0/3 | 3/18 |
| FEI Helios Mg micropillars | 3 | 3/3 | 3/3 | 3/3 | 2/3 | 0/3 | 0/3 | 11/18 |
| **Contrast-perturbed 5-vendor GT (union locks)** | | | | | | | | |
| FEI Helios (79 px bar) | 6 | 6/6 | 6/6 | 6/6 | 0/6 | 2/6 | 0/6 | 20/36 |
| Zeiss SUPRA (81 px bar) | 6 | 0/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0/6 | 6/36 |
| TESCAN LYRA3 (90 px bar) | 6 | 4/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0/6 | 10/36 |
| TESCAN Vega (158 px / 17% bar) | 6 | 3/6 | 6/6 | 3/6 | 0/6 | 0/6 | 0/6 | 12/36 |
| JEOL JSM-IT500HR (64 px bar) | 6 | 1/6 | 6/6 | 0/6 | 0/6 | 0/6 | 0/6 | 7/36 |
| Hitachi S4800 solid (120 px bar) | 5 | 0/5 | 5/5 | 1/5 | 0/5 | 1/5 | 0/5 | 7/30 |

*Note:* Interior CLAHE-ECC motion estimation on the 19 overlapping pairs identified 12 pairs with estimated specimen drift > 20 px and 7 with drift ≤ 20 px; 7 of the 15 raw banner-dominated fits occurred on > 20 px drifting pairs, including verified 48.0 px drift on FEI C~3~S pair 3 (interior normalized cross-correlation rose from 0.165 to 0.821), where MINIMA-SP+LG (0.002 px frame error) and MA-ELoFTR (8.89 px) locked onto the stationary 70 px banner.

---

## S4. Geometric Model Selection, High-Resolution Transfer, and Decoupled Threshold Sweeps

Normal-incidence STEM and TEM pairs (*n* = 69) retained 0 to 4 more accurate alignments under 6-DoF affine fitting than under homography or adapted GRIC across the five active matchers (for example, MA-RoMa 18 affine vs. 14 GRIC; MINIMA-RoMa 26 vs. 23; MINIMA-LoFTR tied at 7 vs. 7; Table S4a). This occurs because GRIC's complexity gap 2 ln(4*N*) grows slowly from 11.98 at *N* = 100 correspondences (equivalent to 3.0 outlier-vs-inlier flips) to 16.59 at *N* = 1,000 (4.15 flips), 19.81 at *N* = 5,000 (4.95 flips), and 21.19 at *N* = 10,000 (5.30 flips), allowing dense correspondence sets to select homography on planar STEM scenes. On 70°-tilted EBSD pairs (*n* = 68), homography and GRIC gained 0 to 6 alignments over affine (with RoMa v2 tied at 8 vs. 8 for homography and affine). Deterministic MINIMA-SP+LG (27 in Table S4a vs. 29 in main Table 7) and MINIMA-LoFTR (34 vs. 35) shifted by 1–2 pairs between fixed exact-crop runs and automated OCR-hybrid runs due to a 6 px deeper Velox crop moving borderline MoTaTiZrHf pairs across 20 px and MAGSAC++ random-sample variation on one borderline AF9628 pair each.

Table S4b separates in-sample precision–recall envelopes (oracle thresholds attaining ≥ 85% precision on AmalgaMatch-187 across the five active matchers, Fig. S2b) from out-of-sample thresholds selected on the 10 training subclasses and applied to the 9 held-out subclasses. Out of sample at ≥ 85% calibration precision, sparse MINIMA-SP+LG and semi-dense MINIMA-LoFTR accepted 16/24 and 16/30 held-out positives at 100% precision under decoupled *τ*~fit~ = 0.3% diagonal and *τ*~QC~ = 2 matcher px, whereas dense MA-RoMa and MINIMA-RoMa abstained at every tested threshold because bar-free training failures still exceeded 8,000 inliers. At 1,280 px input resolution (30 AmalgaMatch pairs, including 10 STEM pairs), 5/10 raw STEM pairs still locked on MA-RoMa (1/10 on MINIMA-RoMa) and 0/10 locked after cropping; transferring 832 px two-stage cutoffs reduced raw MA-RoMa false acceptances from 8 (*S*~inl~) to 4 (12/16 accepted accurate vs. 12/20).

**Table S4a.** Geometric model selection stratified by imaging geometry on cropped AmalgaMatch (20 px) and External-58 (1% diagonal) across the five active matchers.

| Matcher | Normal-incidence STEM/TEM (*n* = 69): GRIC / affine / homography | 70°-tilted EBSD (*n* = 68): GRIC / affine / homography | All AmalgaMatch (*n* = 187): GRIC / affine / homography | External-58 (1% diagonal): GRIC / affine / homography |
|---|---|---|---|---|
| MINIMA-SP+LG | 7 / 8 / 6 | 17 / 12 / 16 | 27 / 23 / 25 | 45 / 45 / 46 |
| MINIMA-LoFTR | 7 / 7 / 6 | 23 / 20 / 25 | 34 / 31 / 34 | 46 / 46 / 45 |
| MA-RoMa | 14 / 18 / 14 | 31 / 25 / 29 | 56 / 54 / 54 | 49 / 49 / 49 |
| RoMa v2 | 12 / 14 / 12 | 9 / 8 / 8 | 25 / 27 / 24 | 46 / 46 / 47 |
| MINIMA-RoMa | 23 / 26 / 22 | 29 / 27 / 29 | 57 / 58 / 56 | 48 / 48 / 48 |

**Table S4b.** Five-seed decoupled *τ*~fit~ × *τ*~QC~ precision–recall envelope (oracle threshold at ≥ 85% precision on AmalgaMatch-187 and ≥ 90% on External-58) and out-of-sample subclass-disjoint (10 training to 9 test subclasses) validation.

| Matcher | Cohort (target prec.) | 5.5 px coupled: Acc. / AUROC / Envelope TP | 2 matcher px coupled: Acc. / AUROC / Envelope TP | 0.3% diag coupled: Acc. / AUROC / Envelope TP | 0.3% fit / 2 matcher px QC: Envelope TP | Subclass-disjoint 0.3% / 2 mat. px (test TP / test pos, prec.) |
|---|---|---:|---:|---:|---:|---:|
| MINIMA-SP+LG | AmalgaMatch (≥ 85%) | 29.0 / 0.990 / 26.0 | 30.0 / 0.983 / 25.0 | 30.0 / 0.981 / 25.0 | 23.0 | 16/24 (100.0%) |
| MA-ELoFTR | AmalgaMatch (≥ 85%) | 5.0 / 0.989 / 3.0 | 5.0 / 0.982 / 3.0 | 5.0 / 0.980 / 3.0 | 3.0 | 0/4 (abstained) |
| MINIMA-LoFTR | AmalgaMatch (≥ 85%) | 35.0 / 0.942 / 24.0 | 40.0 / 0.927 / 28.0 | 42.0 / 0.929 / 28.0 | 29.0 | 16/30 (100.0%) |
| MA-RoMa | AmalgaMatch (≥ 85%) | 55.4 / 0.894 / 5.0 | 57.2 / 0.875 / 4.8 | 58.8 / 0.872 / 11.6 | 5.0 | 0/36 (abstained) |
| RoMa v2 | AmalgaMatch (≥ 85%) | 23.4 / 0.958 / 16.2 | 23.8 / 0.952 / 13.0 | 23.6 / 0.946 / 13.2 | 13.0 | 0/11 (abstained)^a^ |
| MINIMA-RoMa | AmalgaMatch (≥ 85%) | 59.6 / 0.913 / 6.2 | 63.2 / 0.893 / 14.6 | 65.4 / 0.890 / 8.2 | 13.2 | 0/34 (abstained) |
| MINIMA-SP+LG | External-58 (≥ 90%) | 46.0 / 1.000 / 46.0 | 46.0 / 1.000 / 46.0 | 46.0 / 1.000 / 46.0 | 46.0 | — |
| MA-ELoFTR | External-58 (≥ 90%) | 12.0 / 0.982 / 10.0 | 12.0 / 0.982 / 10.0 | 12.0 / 0.991 / 11.0 | 11.0 | — |
| MINIMA-LoFTR | External-58 (≥ 90%) | 46.0 / 0.996 / 46.0 | 46.0 / 0.984 / 46.0 | 47.0 / 1.000 / 47.0 | 47.0 | — |
| MA-RoMa | External-58 (≥ 90%) | 49.6 / 0.989 / 49.6 | 49.6 / 0.991 / 49.6 | 49.6 / 0.998 / 49.6 | 49.6 | — |
| RoMa v2 | External-58 (≥ 90%) | 45.8 / 0.999 / 45.8 | 46.0 / 0.999 / 46.0 | 46.6 / 0.999 / 46.6 | 46.6 | — |
| MINIMA-RoMa | External-58 (≥ 90%) | 48.0 / 0.978 / 48.0 | 48.0 / 0.975 / 48.0 | 48.2 / 0.979 / 48.2 | 48.2 | — |

*Note:* ^a^Under coupled 0.3% diagonal, RoMa v2 accepted 7/11 held-out positives at 100.0% precision out of sample.

---

## S5. Extended Quality-Control Comparators, Classical Baselines, and Physical-Scale Screening

Normalizing the mean inlier transfer residual *R*~res~ by degrees of freedom (*n*~inl~ − 4) lifted AUROC on every matcher (for example, 0.427 to 0.585 on MINIMA-SP+LG and 0.108 to 0.307 on MA-ELoFTR), yet still trailed *n*~inl~ by 0.23 to 0.68 AUROC (Table S5a). Summed inlier certainty ΣConf tracked *n*~inl~ closely (0.837 to 0.990 AUROC). After automated banner removal, *f*~border,12~ > 0.50 fired on 0/761 accurate AmalgaMatch runs and 0/821 accurate External-58 runs (and on 116/3,366 failure runs on AmalgaMatch and 1/1,044 total runs on External-58), explaining why two-stage screening and plain *n*~inl~ differ by 0.000 to 0.002 AUROC on interior-textured datasets.

Classical SIFT and AKAZE locked onto all 66/66 raw Velox STEM pairs under the frame-lock criterion and dropped to 0/187 frame locks after banner removal (Table S5b); three bar-free SIFT failures with 3–9 spurious inliers also exceeded *f*~border,12~ > 0.50 on both raw and cropped runs. On External-58, SIFT and AKAZE solved all 41 intra-modal NIST BSE pairs (paired neural-minus-classical differences −5.9 to 0.0 percentage points, all 95% CIs including zero), whereas on CrossModal-17 every active neural matcher beat SIFT (paired cluster-bootstrap gains +28.2 to +64.7 percentage points, all 95% CIs excluding zero) and MA-RoMa (+47.1 pp [+23.5, +73.3]) and MINIMA-RoMa (+35.3 pp [+5.3, +66.7]) also beat AKAZE (4/17: 3 Weimar plus 1 NTNU).

**Table S5a.** Post-remediation comparator AUROC (including ΣConf and DoF-normalized *R*~res,DoF~) and border-gate activation counts across all six neural matchers on AmalgaMatch-187 and External-58.

| Matcher | *S*~inl~ | ΣConf | *R*~res~ / *R*~res,DoF~ | *E*~7°~ (2×) | *E*~90%~ (2×) | *C*~cyc~ (2×) | CLAHE MI / NGF | AM *f*~b,12~ gated (total / accurate) | Ext-58 *f*~b,12~ gated (total / accurate) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MINIMA-SP+LG | 0.837 | 0.990 | 0.427 / 0.585 | 0.953 | 0.958 | 0.905 | 0.818 / 0.930 | 1/187 (0/29) | 0/58 (0/46) |
| MA-ELoFTR | 0.841 | 0.986 | 0.108 / 0.307 | 0.709 | 0.992 | 0.970 | 0.729 / 0.719 | 7/187 (0/5) | 0/58 (0/12) |
| MINIMA-LoFTR | 0.811 | 0.940 | 0.230 / 0.288 | 0.920 | 0.902 | 0.917 | 0.642 / 0.863 | 10/187 (0/35) | 1/58 (0/46) |
| MA-RoMa | 0.894 | 0.837 | 0.648 / 0.661 | 0.885 | 0.876 | 0.844 | 0.681 / 0.671 | 28/935 (0/277) | 0/290 (0/248) |
| RoMa v2 | 0.958 | 0.962 | 0.568 / 0.627 | 0.914 | 0.954 | 0.918 | 0.790 / 0.855 | 37/935 (0/117) | 0/290 (0/229) |
| MINIMA-RoMa | 0.913 | 0.909 | 0.630 / 0.639 | 0.881 | 0.893 | 0.866 | 0.654 / 0.785 | 33/935 (0/298) | 0/290 (0/240) |

**Table S5b.** Classical SIFT and AKAZE baselines and metadata-dependent physical-scale screening.

| Baseline and cohort | Pairs | Valid fits | Accurate ≤ 20 px | Accurate ≤ 1% diagonal | Frame locks (≤ 20 px to **H**~frame~) | *f*~border,12~ > 0.50 triggers |
|---|---:|---:|---:|---:|---:|---:|
| SIFT — Raw AmalgaMatch-187 | 187 | 132 | 4 | 4 | 66 | 69 |
| SIFT — Cropped AmalgaMatch-187 | 187 | 112 | 4 | 4 | 0 | 3 |
| AKAZE — Raw AmalgaMatch-187 | 187 | 104 | 2 | 2 | 66 | 66 |
| AKAZE — Cropped AmalgaMatch-187 | 187 | 92 | 2 | 2 | 0 | 0 |
| SIFT — External-58 (41 NIST + 17 cross-modal) | 58 | 54 | 41 | 41 (0/17 cross-modal) | 0 | 0 |
| AKAZE — External-58 (41 NIST + 17 cross-modal) | 58 | 53 | 41 | 45 (4/17 cross-modal) | 0 | 0 |
| Physical-scale check (\|log~2~(1 / *s*~gt~)\| > 0.25) — Velox STEM | 66 | — | — | — | Caught 0/66 (*s*~gt~ ∈ [0.973, 1.003]) | Requires calibrated metadata |
| Physical-scale check (\|log~2~(1 / *s*~gt~)\| > 0.25) — All AmalgaMatch | 187 | — | — | — | Flagged 75/187 multiscale pairs | Requires calibrated metadata |

*Note:* The physical-scale rows test whether a hypothetical identity lock (*s* = 1) deviates from the metadata-derived pixel-size ratio *s*~gt~ by > 0.25 log~2~ units; this check requires intact calibrated pixel-size headers and is unavailable on uncalibrated PNG exports such as NTNU Al–Mn.

---

## S6. Edge-Localized Controls, Floating Overlays, Modality-Stratified Risk, and Cluster-Disjoint Calibration

On the 24 bar-free edge-localized controls (144 runs across all six matchers, 118 accurate fits spanning all 24 pairs), tiled OCR-hybrid triggered 0/144 false positives, whereas *f*~border,12~ > 0.50 falsely rejected 82/118 accurate fits (69.5%, 23/24 pairs), *f*~border,18~ > 0.50 rejected 89/118 (75.4%), and collinearity (< 0.04) rejected 48/118 (40.7%). On the 40-pair floating interior scale bar plus detached corner logo cohort (240 runs), full-frame OCR detected text on 198/240 runs, yet masking text boxes reduced frame locks from 31 to 27 (accuracy 69 to 67) because unannotated corner logos still matched.

Table S6a reports modality-stratified transfer and exact matched-coverage risk counts (selected pairs *k*~sel~ = min(ceil(*c* × *N*), *n*~valid~), achieved coverage, successes, and failures), clarifying why MINIMA-SP+LG on CrossModal-17 has only 8 valid fits (achieved coverage 47.1%, 2/8 = 0.250 risk at both 50% and 70% targets). The 8 manually landmarked NIST optical-to-BSE pairs come from 2 specimen clusters selected non-randomly from slices where chained homographies failed and serve only as an exploratory check. Table S6b replaces pair-level splits with cluster-disjoint calibration across External-58 (27 clusters), CrossModal-17 (15 clusters plus leave-one-laboratory-out checks), and AmalgaMatch-187 (19 specimen subclasses), using the explicit rule of choosing the lowest threshold attaining calibration precision ≥ *P*~target~ (90% on External-58, 85% on CrossModal-17 and AmalgaMatch) and abstaining if no threshold qualifies or calibration lacks positive pairs.

**Table S6a.** Modality-stratified transfer on CrossModal-17 (15 clusters), NIST BSE-41 (12 clusters), and 8 manually landmarked NIST optical–BSE pairs, with exact matched-coverage risk counts.

| Matcher | CM-17 Youden transfer (clusters) [95% CI] | CM-17 Risk@50%: fail / sel (ach. cov.) | CM-17 Risk@70%: fail / sel (ach. cov.) | NIST-41 Risk@50% and 70% | Manual NIST OM–BSE (2 clusters) [Exact 95% CI] |
|---|---:|---:|---:|---:|---:|
| MINIMA-SP+LG | 6/6 (5) [47.8–100.0%] | 2/8 = 0.250 (47.1%) | 2/8 = 0.250 (47.1%) | 0/21, 0/29 (0.0%) | 4/4 [39.8–100.0%] |
| MA-ELoFTR | 0/0 (0) [—] | 9/9 = 1.000 (52.9%) | 12/12 = 1.000 (70.6%) | 9/21 (42.9%), 17/29 (58.6%) | — |
| MINIMA-LoFTR | 5/6 (5) [35.9–99.6%] | 4/9 = 0.444 (52.9%) | 7/12 = 0.583 (70.6%) | 0/21, 0/29 (0.0%) | 4/4 [39.8–100.0%] |
| MA-RoMa | 11/13 (11) [61.5–100.0%] | 0/9 = 0.000 (52.9%) | 1/12 = 0.083 (70.6%) | 0/21, 0/29 (0.0%) | 6/6 [54.1–100.0%] |
| RoMa v2 | 4/5 (4) [28.4–99.5%] | 4/9 = 0.444 (52.9%) | 7/12 = 0.583 (70.6%) | 0/21, 0/29 (0.0%) | 5/7 [29.0–96.3%] |
| MINIMA-RoMa | 9/11 (10) [54.6–100.0%] | 1/9 = 0.111 (52.9%) | 3/12 = 0.250 (70.6%) | 0/21, 0/29 (0.0%) | 5/6 [35.9–99.6%] |

**Table S6b.** Cluster-disjoint target-batch calibration (1,000 cluster splits per *N*) contrasting high-prevalence External-58 against CrossModal-17 and low-prevalence AmalgaMatch-187.

| Cohort (target prec.) and matcher | Base rate | *N* | Abstain rate | Held-out prec.: P10 / Median | Median lift over base | Median recall | *P*(prec. ≥ target) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **External-58 (27 clusters, target ≥ 90%)** | | | | | | | |
| MINIMA-SP+LG | 79.3% | 15 | 0.0% | 97.1% / 100.0% | +20.9 pp | 93.9% | 100.0% |
| MINIMA-LoFTR | 79.3% | 15 | 0.0% | 85.7% / 96.9% | +16.2 pp | 100.0% | 81.2% |
| MA-RoMa | 86.2% | 15 | 0.0% | 89.5% / 97.1% | +9.3 pp | 97.2% | 88.5% |
| RoMa v2 | 79.3% | 15 | 0.0% | 83.8% / 94.4% | +15.2 pp | 100.0% | 73.0% |
| MINIMA-RoMa | 82.8% | 15 | 0.0% | 86.5% / 94.6% | +11.2 pp | 97.2% | 78.3% |
| **CrossModal-17 (15 clusters, target ≥ 85%)** | | | | | | | |
| MINIMA-SP+LG | 35.3% | 8 | 11.5% | 100.0% / 100.0% | +66.7 pp | 100.0% | 88.2% |
| MINIMA-LoFTR | 29.4% | 8 | 9.7% | 100.0% / 100.0% | +71.4 pp | 100.0% | 90.3% |
| MA-RoMa | 64.7% | 8 | 1.1% | 62.5% / 100.0% | +22.2 pp | 100.0% | 62.1% |
| RoMa v2 | 29.4% | 8 | 21.9% | 50.0% / 100.0% | +66.7 pp | 75.0% | 52.1% |
| MINIMA-RoMa | 52.9% | 8 | 2.5% | 66.7% / 83.3% | +30.6 pp | 66.7% | 47.1% |
| **AmalgaMatch-187 (19 subclasses, target ≥ 85%)** | | | | | | | |
| MINIMA-SP+LG | 15.5% | 20 / 60 | 47.1% / 15.3% | 35.5% / 72.0% (42.9% / 85.0%) | +60.6 / +69.0 pp | 94.4% / 86.7% | 26.1% / 43.7% |
| MINIMA-LoFTR | 18.7% | 20 / 60 | 40.6% / 10.5% | 28.6% / 80.0% (44.7% / 77.3%) | +61.4 / +55.9 pp | 66.7% / 66.7% | 24.1% / 38.8% |
| MA-RoMa | 31.0% | 20 / 60 | 25.8% / 26.2% | 52.3% / 67.8% (52.5% / 66.7%) | +37.0 / +33.1 pp | 77.8% / 76.2% | 4.4% / 15.6% |
| RoMa v2 | 11.8% | 20 / 60 | 47.1% / 29.7% | 39.1% / 73.9% (46.4% / 75.0%) | +60.8 / +61.0 pp | 71.4% / 70.6% | 6.2% / 18.6% |
| MINIMA-RoMa | 31.6% | 20 / 60 | 33.6% / 18.0% | 50.5% / 71.4% (60.0% / 72.5%) | +38.1 / +36.5 pp | 67.3% / 63.2% | 4.0% / 24.9% |

*Note:* Leave-one-laboratory-out calibration within CrossModal-17 yielded 100% precision on held-out Manchester and Weimar batches across sparse/semi-dense matchers (with abstention on 3-pair Weimar for MINIMA-SP+LG), while dense matchers dropped to 66.7% (2/3) on held-out NTNU.

---

## S7. Pre-Specified Learn-Then-Test Trace and Multi-Matcher Ensemble Selection

Fixed-grid Learn-Then-Test (LTT) calibration (*α* = 0.10, *δ* = 0.05) scanned *S*~g~ across 200 evenly spaced thresholds from 1.000 down to 0.005. Empty calibration acceptance sets (*n*~cal~ = 0) were skipped without halting; among non-empty sets, scanning retained the lowest threshold whose one-sided 95% Clopper–Pearson upper bound did not exceed *α* = 0.10 and abstained if no threshold qualified. Because a zero-error binomial upper bound requires *n*~cal~ ≥ 29 to satisfy 1 − 0.05^(1/*n*) ≤ 0.10 (at *n* = 28 the bound is 0.1015; at *n* = 29 it is 0.0981), five of six matchers had maximum zero-error calibration prefixes of only 1–25 pairs at 20 px across all six leave-one-group-out (LOGO) folds and therefore abstained completely (Table S7a; Fig. S2a). On MINIMA-RoMa, only the fold holding out DislocationCharacterization cleared the 29-pair floor (selecting *S*~g~ ≥ 0.240 with 31/31 accurate calibration pairs, upper bound 0.0921), because negative scores in the other five workflows peaked at 0.013–0.237. Transferring *S*~g~ ≥ 0.240 to held-out DislocationCharacterization—where bar-free STEM failures reached *S*~g~ = 0.843—accepted 26 pairs with 12 errors (46.2% error), demonstrating violated cross-workflow exchangeability rather than monotone score rescaling. Table S7b reports multi-matcher ensemble selection across all six cropped matchers on AmalgaMatch, where selecting per pair by highest raw *S*~g~ reached 65/187 accurate registrations at 20 px versus 57/187 for the best single matcher.

**Table S7a.** Pre-specified fixed-grid LTT threshold transfer (*α* = 0.10, *δ* = 0.05) on remediated AmalgaMatch (187 pairs, Torr GRIC).

| Matcher (remediated) | 20 px LOGO: accepted (cov.) / error | 1% diagonal LOGO: accepted (cov.) / error | 100 in-domain 50/50 scene splits (1% diagonal): active / mean error / mean cov. |
|---|---|---|---|
| MINIMA-SP+LG, MA-ELoFTR, MINIMA-LoFTR, RoMa v2 | 0 (0.0%) / N/A (max prefix < 29) | 0 (0.0%) / N/A | 0 / N/A / N/A |
| MA-RoMa | 0 (0.0%) / N/A (max prefix 25) | 32 (17.1%) / 6.3% | 8 / 13.1% / 50.1% |
| MINIMA-RoMa | 26 (13.9%) / 46.2% (Dislocation fold only) | 76 (40.6%) / 4.0% | 53 / 7.1% / 38.2% |

**Table S7b.** Multi-matcher ensemble selection across all six remediated neural matchers on AmalgaMatch (187 pairs, Torr GRIC).

| Tolerance | Best single model | Selection rule | Selected accurate pairs | Discordant (won / lost) | Oracle union |
|---|---|---|---:|---:|---:|
| 20 px | MINIMA-RoMa (57/187) | Highest *S*~inl~ | 59/187 | 10 / 8 | 77/187 |
| 20 px | MINIMA-RoMa (57/187) | Highest raw *S*~g~ | 65/187 | 12 / 4 | 77/187 |
| 20 px | MINIMA-RoMa (57/187) | Highest cutoff-normalized *S*~g~ | 59/187 | 12 / 10 | 77/187 |
| 1% diagonal | MA-RoMa (93/187) | Highest raw *S*~g~ | 96/187 | 11 / 8 | 111/187 |

**Figure S2.** Pre-specified Learn-Then-Test transfer and decoupled MAGSAC++ threshold envelope. **(a)** Coverage and held-out error under fixed-grid LTT (*α* = 0.10) on remediated AmalgaMatch for leave-one-group-out (LOGO) splits at 20 px and 1% diagonal plus 100 in-domain 50/50 scene splits (abstained folds lacked the *n* ≥ 29 zero-error calibration prefix required by the Clopper–Pearson bound). **(b)** Oracle precision–recall envelope (five-seed dense means) for decoupled *τ*~fit~ × *τ*~QC~ accepted-accurate true positives at ≥ 85% precision on remediated AmalgaMatch-187 across the five active matchers.
