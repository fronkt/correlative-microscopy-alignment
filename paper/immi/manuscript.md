---
title: "Burned-In Instrument Data Bars and Border-Guarded Quality Control for Correlative Microscopy Registration"
article_type: "Technical Article"
running_head: "Data-Bar Shortcuts and Registration Quality Control"
---

# Burned-In Instrument Data Bars and Border-Guarded Quality Control for Correlative Microscopy Registration

**Frank Cai**

Purdue University, West Lafayette, IN, USA

Correspondence: Frank Cai (frankyc11223@gmail.com). ORCID: 0009-0003-0041-1459

**Article type:** Technical Article

**Running head:** Data-Bar Shortcuts and Registration Quality Control

**Keywords:** correlative microscopy; image registration; data-bar artifacts; quality control; electron microscopy

---

## Abstract

Pretrained neural image matchers automate multimodal correlative microscopy registration, yet robust geometric fitting emits a planar transform even when correspondences lock onto non-microstructural artifacts. Across AmalgaMatch, external pairs from four laboratories, and untouched micrographs from four commercial scanning electron microscope vendors (Zeiss, TESCAN, JEOL, and Hitachi), we measured how burned-in instrument data bars corrupt registration and evaluated label-free remediation and quality control. Shared banners caused shortcut locks across all five tested matchers on real Velox scanning transmission electron microscopy pairs (7–65 of 67 pairs across three scenes) and on unmodified Zeiss and TESCAN archives (most runs), whereas mismatched-vendor and single-sided controls rarely locked. Correspondence masking, edge cropping, and matched-noise fill eliminated 85–100% of Velox locks, converting most into rejected failures rather than accurate alignments. On 298 untouched micrographs, tagged image file format headers detected none of the non-Velox banners, whereas off-the-shelf optical character recognition detected every opaque banner and 95% of transparent text overlays with zero false positives on bar-free controls. Once bars are removed, geometric inlier count matches multiplicative spatial composites within 0.011 area under the receiver operating characteristic curve; pairing remediation with a two-stage border-guarded inlier count achieved 87.6% precision on scene-disjoint multi-vendor evaluations while matching or outperforming two-pass equivariance checks.

---

## 1. Introduction

Correlative microscopy links complementary structural and chemical signals acquired from the same specimen region across separate instruments. Typical materials workflows register electron backscatter diffraction (EBSD) orientation maps with high-resolution digital image correlation (HR-DIC) strain fields, or align backscattered electron (BSE) atomic-number contrast with secondary electron (SE) topography, optical microscopy (OM), and scanning transmission electron microscopy (STEM) dislocation contrast [1, 2]. Manual landmark selection does not scale to serial sectioning or high-throughput characterization batches, motivating landmark-free registration with pretrained neural image matchers [1–7].

Current neural matchers span dense warp regressors such as RoMa [4], MatchAnything-RoMa (MA-RoMa) [5], RoMa v2 [6], and MINIMA-RoMa [7], semi-dense transformers such as MatchAnything Efficient LoFTR (MA-ELoFTR) [5] and MINIMA-LoFTR [7], and sparse keypoint-graph models such as MINIMA SuperPoint+LightGlue (MINIMA-SP+LG) [7]. On the public AmalgaMatch benchmark of 187 correlative materials pairs across 35 scenes [1, 3], single-pass registration within 20 source pixels succeeds on 13.4–30.5% of cropped pairs across dense matchers [2, 8]. Whenever a matcher returns at least four correspondences and robust estimation finds an inlier set, the pipeline outputs a transform regardless of microstructural accuracy. Batch characterization workflows therefore need an automated, label-free quality check.

Durmaz et al. [2] proposed the fraction of correspondences retained as geometric inliers after robust fitting, denoted *S*~inl~, to flag reliable alignments. When we applied their cutoff (*S*~inl~ ≥ 0.1711, calibrated on two bar-free task groups) to the remaining four groups of AmalgaMatch, it falsely accepted 42 failed registrations, all of them STEM dislocation micrographs of one MoTaTiZrHf high-entropy alloy. Inspection traced these false accepts to spurious correspondences on shared instrument text, a test-time analogue of shortcut learning [9]. Every MoTaTiZrHf micrograph carried an identical Thermo Fisher Velox banner (camera length, collection angle, convergence angle, spot size, and scale bar) burned into its bottom rows. Paired images shared identical pixel dimensions while the specimen was displaced by 50–600 px or rescaled between acquisitions, so matching the high-contrast text produced a near-identity transform accepted by MAGSAC++ [10] with elevated *S*~inl~ despite large microstructural misalignment.

Spurious matching on watermarks, timestamps, and frames is documented in internet photo collections [11], and geometric degeneracy or spatial coverage checks are standard in structure-from-motion [12, 13]. Against that background, this study characterizes burned-in data-bar locks in correlative materials microscopy and evaluates practical defenses. We measure how often real and synthetic banners from five instrument ecosystems (Velox, Zeiss, TESCAN, JEOL, and Hitachi) induce locks under matched, mismatched-vendor, single-sided, and fixed-pixel-height conditions; benchmark tagged image file format (TIFF) headers, deterministic pixel-band scanning, and off-the-shelf optical character recognition (OCR) on untouched public archives; compare correspondence masking, edge cropping, and matched-noise fill; and test whether multiplicative spatial composites add value over border-guarded inlier counts once bars are removed. A separate companion manuscript [8] addresses field-of-view (FOV) scale mismatch and image tiling on AmalgaMatch and does not overlap with this study.

---

## 2. Materials and Methods

### 2.1 Study Design and Endpoint Classification

Our study spans baseline screening plus five sequential evaluation phases archived in a public repository [14] (Table 1; commit provenance and protocol history in Supplementary Information Section S5). Phases 1–4 progressively evaluated Velox bar cropping, four-laboratory external transfer, six-matcher remediation and quality control, Torr's geometric robust information criterion (GRIC) [15], synthetic multi-vendor controls, and five-seed variance. After locking all pipeline code prior to downloading any external vendor archive, Phase 5 evaluated untouched Zeiss, TESCAN, JEOL, and Hitachi micrographs, asymmetric controls, all 40 NIST optical-to-BSE pairs against independent manual landmarks, and end-to-end MAGSAC++ threshold scaling.

**Table 1.** Programmatic evaluation counts across all five experimental phases.

| Phase | Scope and primary test | Pairs / images | Evaluators and treatments | Total runs |
|---|---|---:|---|---:|
| Baseline | Candidate screening on AmalgaMatch | 187 pairs | 15 matcher/preprocessor pipelines + 2 ground-truth fits + 10 seed checks | 5,049 |
| Phase 1 | Paired bar cropping and sham controls | 90 pairs | 4 dense pipelines × (67 overlay × 2 + 20 sham × 2 + 3 controls) | 708 |
| Phase 2 | External pool assembly and manual check | 95 pairs (55 scored) | 15 pipelines + 2 ground-truth fits (40 optical–BSE checked separately) | 1,615 |
| Phase 3 | Six-matcher removal, synthetic bar, detectors | 245 pairs | 6 matchers × (187 raw + 67 crop + 67 fill + 40 sham + 56 synth + 58 ext) | 2,850 |
| Phase 4 | GRIC, multi-vendor controls, 5-seed, 1,280 px | 245 pairs | Main + equivariance (2,764), multi-vendor (3,312), 5-seed (4,128), 1,280 px (167) | 10,371 |
| Phase 5 | Real non-Velox holdout, NIST OM–BSE, *τ* sweep | 298 images; 346 pairs | Detector/OCR benchmark (298 images) + 5 matchers across 5 GPU modules | 7,015 |

*Note:* Multi-vendor runs (3,312) span 6 matchers × (9 styles × 40 pairs + 4 vendors × 2 remedies × 24 pairs). Five-seed runs (4,128) span 3 dense matchers × (4 extra seeds × 279 base runs + 5 seeds × 40 sham) plus 3 deterministic matchers × 60 sham. Phase 5 GPU runs (7,015) span 5 matchers × (29 real pairs × 3 + 32 real-banner GT pairs × 3 + 40 controls × 5 + 40 NIST OM–BSE + 245 pairs × 4 *τ* settings).

Table 2 classifies every pre-specified and exploratory endpoint under both the original registered protocol and the final pipeline, including negative outcomes.

**Table 2.** Endpoint classification and outcomes under registered and final pipelines.

| Endpoint | Pre-specified criterion | Registered outcome | Final-pipeline outcome | Classification |
|---|---|---|---|---|
| Real STEM bar cropping and *S*~inl~ false accepts | Drop locks and *S*~inl~ ≥ 0.1711 false accepts | Pass: locks 110 to 0; false accepts 42 to 14 | Pass: dense locks 43.4 to 0 (5-seed mean) | Confirmatory (Phase 1) |
| External transfer of *S*~inl~ ≥ 0.1711 and *n*~inl~ pick | Accepted accuracy on 55 external pairs | Pass: *S*~inl~ 93.8% (45/48); *n*~inl~ 50 vs. 47/55 (*p* = 0.25) | Consistent on 58 pairs (Table 13) | Confirmatory (Phase 2) |
| Six-matcher bar removal and synthetic injection | Lock removal on 67 overlay and 28 bar-free pairs | Pass: 226 to 2 locks; synthetic 95 to 0 | Pass under GRIC: 154.4 to 1.0 locks (5 matchers) | Confirmatory (Phase 3) |
| Spatial-hull score *S*~sp~ vs. *S*~inl~ | Higher AUROC on AmalgaMatch (20 px) | Pass on raw/cropped sparse & semi-dense; tied on cropped dense | Raw: +0.006 to +0.308; cropped dense within 0.006 | Confirmatory (Phase 3) |
| Leave-one-group-out LTT risk control (*α* = 0.10) | Held-out 20 px error ≤ 10% across 6 groups | Fail: 5 matchers abstained; MINIMA-RoMa 51.7% error | Fail: 5 abstained; MINIMA-RoMa 46.2% error (26/187) | Confirmatory (Phase 3) |
| Real non-Velox detector and lock holdout | Untouched Zeiss, TESCAN, JEOL, Hitachi archives | Pre-committed before download (commit ef69de6) | Pixel-band 107/107 accurate on standard bars; OCR 113/113, 0% FPR; real locks 67–100% | Confirmatory (Phase 5) |
| Post-remediation QC, scene-disjoint 4B, NIST OM–BSE | AUROC, precision, cluster CIs, *τ* trade-off | Added after inspecting Phases 1–3 | 2-stage rule matches composites after crop; 87.6% 5-vendor precision; *τ* = 5.5 px optimal | Exploratory (Phases 4–5) |

### 2.2 Registration Pipeline, Matchers, and Datasets

Every registration estimated a global planar transform from target (narrow-FOV) to source (wide-FOV) coordinates via MAGSAC++ [10] (10,000 iterations, 0.999 confidence, default threshold *τ* = 5.5 native source pixels), fitting both a 6-degree-of-freedom (DoF) affine model and an 8-DoF homography. Runs returning fewer than four correspondences or no finite transform were scored as insufficient-match failures (infinite error; detector score −∞). Between affine and homography, the pipeline selects the model with lower Torr GRIC [15] evaluated over all *N* shared correspondences:

GRIC = Σ~*i*=1..*N*~ min(*e*~*i*~² / *σ*², *λ*~3~(*r*~dim~ − *m*)) + *λ*~1~ *m* *N* + *λ*~2~ *k*

Here *e*~*i*~ = ‖proj(**H**, *p*~*i*,tgt~) − *p*~*i*,src~‖~2~ is the one-sided target-to-source transfer residual in native source pixels, *σ* = *τ* / 2, ambient dimension *r*~dim~ = 4, manifold dimension *m* = 2, *λ*~1~ = ln(4), *λ*~2~ = ln(4*N*), *λ*~3~ = 2, and parameter count *k* ∈ {6, 8}. Because *e*~*i*~ and *σ* scale identically with coordinate units and *λ*~1~ *m* *N* cancels between competing planar models, GRIC selection is invariant under uniform coordinate rescaling (verified numerically to machine precision across 0.1×, 1×, and 10× scaling). A sensitivity sweep also evaluated *τ* ∈ {5.5, 10.0} native pixels, 2.0 matcher pixels, and 0.3% of the source diagonal across all 245 pairs (Section S2). Earlier phases used an unequal-set heuristic before switching to Torr's GRIC; model-selection comparisons appear in Section S2 and S5.

Main experiments ran six neural matchers (Table 3) in isolated processes on an NVIDIA L40S GPU. Because MA-ELoFTR solved only 4 of 187 raw AmalgaMatch pairs (6 cropped) and 0 of 17 cross-modal external pairs, we verified its wrapper with a synthetic positive control on real NIST BSE micrographs: on same-scale (+120, +50) px shifts of square (1,600 × 1,600 px) and rectangular (1,200 × 1,800 px) images, it returned 8,922–8,926 matches with 100.0% within 5 px of ground truth. On real NIST serial sections it solved 9 of 21 IN625 pairs (2.0× scale change) but 0 of 20 IN718 pairs (2.47× physical scale, amplified to 2.88× by its fixed 832 × 832 resize); lowering its threshold to 0.05 changed 0 AmalgaMatch outcomes. Its scale-gap failure is intrinsic rather than a wrapper bug, so we exclude MA-ELoFTR from primary five-matcher totals (hereafter, the five matchers) to avoid distorting pooled precision and report its results in Supplementary Information.

**Table 3.** Neural matcher paradigms, input sizing, and correspondence sampling specifications.

| Matcher | Paradigm | Input sizing (longest side) | Correspondence sampling / cap |
|---|---|---|---|
| MINIMA-SP+LG [7, 16, 17] | Sparse keypoint + graph neural network | Aspect-preserving cap 832 px | Up to 2,048 matched keypoints |
| MINIMA-LoFTR [7, 18] | Semi-dense detector-free transformer | Aspect-preserving cap 832 px | Up to 2,048 correspondences |
| MA-RoMa [5] | Dense correlation-and-warp regressor | Aspect-preserving cap 832 px (1,280 px check) | 10,000 bidirectional warp samples |
| RoMa v2 [6] | Dense correlation-and-warp regressor | Aspect-preserving cap 832 px | 5,000 dense warp samples |
| MINIMA-RoMa [4, 7] | Dense correlation-and-warp regressor | Aspect-preserving cap 832 px (1,280 px check) | 10,000 bidirectional warp samples |
| MA-ELoFTR [5, 19] (excluded) | Semi-dense transformer | Fixed 832 × 832 resize | Confidence ≥ 0.20 (positive control verified) |

*Note:* All matcher outputs were mapped back to native source and target coordinates before MAGSAC++ fitting.

AmalgaMatch [1, 3] comprises 187 pairs across 35 scenes, 156 unique files, and six task groups: DislocationCharacterization (69 STEM/TEM), SerialSectioning (42), SlipPartitioning (31), SameSlice (26), Multiscale (13), and FractureSurfaces (6). Sixty-seven pairs (35.8%, spanning three MoTaTiZrHf STEM scenes and one C103 fracture pair) carry burned-in overlays; 120 are bar-free. Baseline screening calibrated *S*~inl~ ≥ 0.1711 on SerialSectioning and SameSlice (68 bar-free pairs) and evaluated the remaining 119 pairs. Error *μ* is mean Euclidean landmark distance in native source pixels, scored at 20 px and at a coarse 1.0%-of-diagonal tolerance. Direct nonlinear minimization of *μ* over all 8 homography parameters (Powell, Nelder–Mead, and BFGS from DLT and affine starts) confirmed that exactly 156 of 187 pairs (83.4%, 0 status changes vs. DLT) are planar-feasible at ≤ 20 px; the remaining 31 (16 bent-foil STEM, min 28.1 px; 15 serial sections, 22.3–51.3 px) exceed 20 px under any global homography. We therefore report detector AUROCs on all 187 pairs, on finite fits, and on the 156 planar-feasible pairs.

External cross-laboratory data spanned 98 bar-free pairs from four laboratories (Table 4): 17 cross-modal pairs from Manchester DefDAP [20–26], Weimar hydrated alite [27], and NTNU Al–Mn [28, 29] (CrossModal-17, 15 clusters; Phase 2 scored 55 pairs before three NTNU pairs completed the 58-pair set in Phase 3), 41 NIST AM Bench 2022 IN625/IN718 BSE–BSE serial-section pairs (NIST-41, 12 clusters) [30–32], and 40 NIST IN718 optical-to-BSE pairs (NIST OM–BSE, 6 clusters). A manual landmark check (six points per pair across 17 NIST pairs) confirmed that chained BSE–BSE ground truth stayed within 4.0–4.9 target pixels (0.14–0.17% of diagonal), whereas optical-to-BSE chained transforms showed 12.5–25.4 target-pixel median discrepancy; Phase 5 therefore evaluated all 40 optical-to-BSE pairs against both chained homographies and independent manual landmarks (8 pairs).

To tie pixel tolerances to microstructure, we computed crystallographic grain-assignment retention (fraction of indexed pixels remaining within 5° symmetry-reduced misorientation) versus spatial shift on raw Channel Text File (.ctf) EBSD maps from Manchester Zr-4 (0.10 μm step, hexagonal) and NIST IN625/IN718 (1.0 μm step, cubic), averaged over eight directions.

**Table 4.** External validation datasets across four independent laboratories (98 bar-free pairs, 33 specimen clusters).

| Laboratory (workflow) | Material and modalities | Pairs (clusters) | Native W × H (px) | Pixel size (µm/px) & FOV ratio | Ground truth, median LOO residual & 1% diag |
|---|---|---|---|---|---|
| Manchester DefDAP [20–26] (SlipPartitioning) | Zr-4, Ni alloy, Ti-6Al-4V, HEA, Ti; EBSD BC / HR-DIC | 11 (11) | Src: 336–2,503 × 280–1,940; Tgt: 664–2,366 × 627–2,187 | Src: 0.10–0.70; Tgt/Src FOV: 0.23–0.95 | Author landmarks (6–23 pts); LOO 3.0 px (max 35.1); 1% diag 16.1 px (3.3 µm) |
| Weimar refodat [27] (Multiscale) | Hydrated alite (C~3~S); SEM-BSE / EBSD BC | 3 (1) | Src: 4,935–6,917 × 3,999–5,525; Tgt: 414–577 × 285–397 | Src: 0.18–0.19; Tgt: 2.00; FOV ≈ 0.85 | QGIS GCPs (8–11 pts); LOO 19.9 px (max 28.5); 1% diag 66.1 px (12.5 µm, 6.3 EBSD px) |
| NTNU Ånes [28, 29] (EBSD–BSE) | Cold-rolled Al–Mn (AA3103); BSE mosaic / EBSD | 3 (3) | Src: 3,100–3,600 × 3,460–3,858; Tgt: 714–919 × 714–919 | Uncalibrated PNGs (≈ 4.1× pixel ratio) | Particle control points (82–95 pts); LOO 20.1 px (max 33.0); 1% diag 52.1 px (≈ 12 EBSD px) |
| NIST AM Bench [30–32] (BSE serial) | IN625 (21), IN718 (20); BSE FOV1 / BSE FOV2 | 41 (12) | Src: 2,048 × 2,048; Tgt: 1,757–2,194 × 1,757–2,194 | Src: 0.68–0.85; Tgt: 0.34–0.35; FOV 0.35–0.54 | Chained homographies (25 pts); LOO 4.5 px (max 4.9); 1% diag 29.0 px (19.8 µm) |
| NIST AM Bench [31] (OM–BSE) | IN718; Optical mosaic / BSE FOV1 & FOV2 | 40 (6) | Src: 1,724 × 1,668; Tgt: 1,757–2,194 × 1,757–2,194 | Optical ×1/4 mosaic / BSE 0.35 µm | Chained homographies + independent manual clicks (8 pairs, 6 pts each); 1% diag 24.0–29.0 px |

To test generalization to genuine non-Velox instruments without tuning bias, we locked all detector and pipeline code before downloading ten open-access Zenodo archives from eight laboratories covering four SEM vendors [33–42]. The 188 holdout images included 113 opaque banners from Zeiss GeminiSEM 360 (44 TIFFs, 76 px) [33], Zeiss SUPRA (32 TIFFs, 81 px) [34], Zeiss Crossbeam Ni micropillars (16 TIFFs, 58–64 px) [35], TESCAN LYRA3 (14 PNGs, 90 px) [36], TESCAN Vega (5 TIFFs, 158 px, 17.0% height) [37], JEOL (1 BMP, 64 px) [38], and Hitachi S4800 (1 TIFF, 120 px) [39]; 6 corner-boxed scale bars [40]; 38 transparent text overlays from JEOL (35) [38] and Hitachi S4800 (3) [41]; and 31 bar-free controls [36–38, 42]. Combined with 110 bar-free External-58 micrographs, this formed a 298-image detector benchmark, 29 unmodified non-Velox pairs, and 32 same-modality ground-truth pairs carrying verbatim real banners.

### 2.3 Banner Detection, Remediation, Controls, and Lock Definitions

We compared three banner detectors on all 298 untouched micrographs and the 132 MoTaTiZrHf Velox TIFFs: (1) vendor TIFF header parsing via tifffile (FEI/Velox XML tag 34683 and Zeiss SmartSEM tag 34118); (2) a deterministic pixel-band detector (Table 5; < 10 ms per 8-bit grayscale image); and (3) CPU optical character recognition (RapidOCR ONNX, 640 px working width, flagging any high-confidence text box inside the outer 20% border), plus the band-and-OCR intersection.

**Table 5.** Deterministic pixel-band detector workflow and parameters (committed prior to holdout inspection).

| Stage | Operation | Specification |
|---|---|---|
| 1. Edge scan | Quantize outer strip to 32 intensity bins; mark row flat if ≥ 50% of pixels lie in modal ±1 bin (anchor ≥ 90%); scan inward allowing ≤ 3-row gap; trim to last anchor | Outer 14% of top and bottom edges; background intensity bin fixed from outermost 6 rows |
| 2. Glyph check | Extract 8-connected components with abs(*I* − median) > 45, height ≥ 5 px, component width ≤ 12% of image width, foreground 0.5–45% | Require ≥ 10 glyphs, ≥ 70% within ±40% of median height, ≥ 75% on ≤ 4 text lines |
| 3. Corner check | Inspect 30% corner window within 8% of edges for bright boxes (intensity ≥ 250 with ≥ 2 dark holes) or ≥ 3 aligned saturated glyphs | Detects corner-boxed scale bars and captions |
| 4. Remediation | Trigger when both images carry an overlay on the same edge (or single-sided when testing independent cropping) | Independent per-image detected depth + 4 px margin (crop, mask, or matched-noise fill) |

Three remedies were compared against raw inputs: correspondence masking (dropping matches inside the detected band before MAGSAC++, zero pixel edits), edge cropping (trimming each image at its detected depth plus 4 px and remapping coordinates), and matched-noise fill (replacing the band with Gaussian-blurred noise matched to the adjacent interior strip's mean and standard deviation using independent seeds and a 6 px cosine feather, keeping image dimensions fixed).

A deterministic 40-pair synthetic multi-vendor cohort (20 bar-free AmalgaMatch pairs from 20 scenes across all five non-STEM groups plus 17 CrossModal-17 pairs and 3 NIST slices) tested nine appended bottom-banner conditions: three equal-height (6.6%) non-text controls (blank gray, independent noise, identical texture), five vendor layouts (JEOL 1-line 5.2%, Velox 2-line 6.6%, Zeiss 2-line identical text 7.5%, Zeiss 2-line differing values 7.5%, TESCAN 3-line 9.5%), and an interior scale bar plus detached corner logo. A 24-pair subset compared all three remedies across four vendor layouts. Phase 5 also tested realistic asymmetric controls on the same 40 pairs: verbatim fixed-pixel-height Zeiss (81 px) and TESCAN (90 px) bars across unequal resolutions, single-sided Zeiss bars, and mismatched Zeiss-plus-TESCAN pairs. Five-seed variance (seeds 0–4) was measured on 20 sham pairs, 67 overlay pairs, and 58 external pairs.

Two definitions quantified shortcut locks. Letting **H**~frame~ = diag(*w*~s~ / *w*~t~, *h*~s~ / *h*~t~, 1) map target borders to source borders, a *frame lock* occurs when the estimated transform lies within 20 source px of **H**~frame~ on a 5 × 5 grid while *μ* exceeds tolerance and ground-truth distance to **H**~frame~ exceeds 40 px. This 40 px guard excludes near-identity pairs (0/67 real overlay, 3/187 AmalgaMatch at 1.8–20.0 px, and 2/58 external). Bare **H**~frame~ succeeded on 2 of 187 AmalgaMatch pairs and 0 of 58 external pairs; 50 random similarity transforms (uniform scale 0.2 to 2.0, rotation −*π* to *π*) yielded zero successes. Because fixed-pixel banners on unequal-resolution images deviate from **H**~frame~, a *generalized border lock* flags any inaccurate fit satisfying either frame lock or *f*~border~ > 0.50 (over half of inliers inside one outer 12% edge strip).

### 2.4 Quality-Control Scores and Statistical Analysis

Table 6 lists every label-free quality score. Two-pass equivariance baselines perturb the target image by a +7° reflected rotation (−*E*~7°~) or 90% interior crop (−*E*~90%~), re-run matching, conjugate the transform back, and measure 5 × 5 grid discrepancy divided by source diagonal. Post-warp mutual information (MI) [43] (32 bins) and normalized gradient fields (NGF) [44] (3 × 3 Sobel gradients, *ε* = 0.1 × mean gradient norm) were computed at 512 px, 1,024 px, and 1,024 px with contrast-limited adaptive histogram equalization (CLAHE) [45] over the overlapping warped mask (> 0.99; rejecting < 5% overlap).

**Table 6.** Label-free failure detectors evaluated on AmalgaMatch and external datasets. Higher values predict accurate alignment.

| Symbol | Definition | GPU passes | Extra compute |
|---|---|---|---|
| *S*~inl~ | Retained-inlier fraction *n*~inl~ / *n*~matches~ [2] | 1× | None |
| *n*~inl~ | Count of MAGSAC++ geometric inliers | 1× | None |
| ΣConf | Sum of matcher certainty across MAGSAC++ inliers (*n*~inl~ × mean certainty) | 1× | None |
| −*R*~res~ | Negated mean MAGSAC++ inlier transfer residual (native source px) | 1× | None |
| MI, NGF | Post-warp mutual information [43] and normalized gradient fields [44] on overlapping warped pixels | 1× | CPU warp |
| −*C*~cyc~ | Negated mean round-trip error ‖**H**~st~(**H**~ts~(*p*)) − *p*‖~2~ / target diagonal (Phase 3) | 2× | ≈ 2× GPU time |
| −*E*~7°~, −*E*~90%~ | Negated source-diagonal discrepancy under +7° reflected rotation or 90% interior crop | 2× | ≈ 2× GPU time |
| *A*~hull~, *G*~8×8~ | Target-frame convex-hull area fraction; symmetric max fraction of occupied 8 × 8 grid cells | 1× | None |
| 2-stage | Reject if *f*~border~ > 0.50 (assign −∞); otherwise score by *n*~inl~ | 1× | None |
| *S*~g~ | Multiplicative normalized score *S*~inl~ × √(*A*~hull~) × (1 − *f*~border~) | 1× | None |
| *n*~inl,*g*~ | Multiplicative count-aware score *n*~inl~ × √(*G*~8×8~) × (1 − *f*~border~) | 1× | None |

Here *f*~border~ is the maximum over the four edges of the fraction of inliers whose source and target endpoints both lie inside the outer 12% strip, and *G*~8×8~ = max(*G*~8×8,src~, *G*~8×8,tgt~) prevents penalizing narrow-FOV targets on wide-FOV sources.

Discrimination used AUROC [46], AUPRC, and AURC [47], with 4,000 scene-cluster or specimen-cluster bootstrap replicates for 95% confidence intervals (CIs) [48], paired cluster sign-flip permutation tests, and exact two-sided McNemar tests [49]. To prevent scene leakage on the 40-pair synthetic multi-vendor suite, operating cutoffs were calibrated strictly on the 15 disjoint AmalgaMatch scenes (96 cropped pairs) at Youden's index [50] and a 5% false-positive rate (FPR); external cutoffs were fixed on cropped AmalgaMatch at the matching tolerance. Fixed-sequence Learn-Then-Test (LTT) calibration [51, 52] appears in Section S4.

---

## 3. Results

### 3.1 Burned-In Data Bars Induce Shortcut Locks on Real Velox STEM and Synthetic Multi-Vendor Layouts

Shared bottom data bars induced shortcut locks across all five matchers on real Velox STEM micrographs and all five synthetic banner styles, whereas equal-height blank and independent-texture controls produced zero locks. Figure 1 illustrates the mechanism. On a raw MoTaTiZrHf STEM pair (Fig. 1a), all 1,857 MAGSAC++ inliers of 10,000 MA-RoMa correspondences landed on the 188 px Velox bar (*f*~border~ = 1.00, *μ* = 186.1 px, *S*~inl~ = 0.186); automated cropping (Fig. 1b) and matched-noise fill (Fig. 1c) restored interior matches (*μ* = 14.1 and 9.7 px). On a bar-free CoNi SEM pair aligned by MINIMA-SP+LG (Fig. 1d), appending a 6.6% synthetic bar pulled all 209 inliers onto glyphs (Fig. 1e; *μ* = 101.2 px, *f*~border~ = 1.00), and cropping restored alignment (Fig. 1f; *μ* = 5.7 px, shifting from 7.1 px due to the +4 px margin).

**Figure 1.** Representative data-bar shortcut locks and remediation using MAGSAC++ inliers. **Row 1 (real STEM target, MoTaTiZrHf, MA-RoMa):** 2,048 × 2,192 px, 1.065 nm/px, scale bar 500 nm [1, 3]. **(a)** Raw: all 1,857 inliers (vermilion) concentrate on the 188 px Velox banner (magnified strip, 1.48 μm wide; *μ* = 186.1 px, *f*~border~ = 1.00). **(b)** Edge crop (*μ* = 14.1 px, *f*~border~ = 0.21). **(c)** Matched-noise fill (*μ* = 9.7 px, *f*~border~ = 0.17). **Row 2 (synthetic bar target, CoNi SEM-SE/BSE, MINIMA-SP+LG):** 1,536 × 1,024 px, 0.846 μm/px, scale bar 300 μm. **(d)** Bar-free (*μ* = 7.1 px, *f*~border~ = 0.08). **(e)** 6.6% synthetic bar pulls all 209 inliers onto glyphs (*μ* = 101.2 px, *f*~border~ = 1.00). **(f)** Automated crop (*μ* = 5.7 px, *f*~border~ = 0.08).

On the 67 real AmalgaMatch overlay pairs (Table 7; Fig. 2a), raw banners locked in 46–65 pairs (69–97%) on sparse/semi-dense matchers and 7.2–28.8 pairs (11–43%, five-seed means) on dense matchers across all three MoTaTiZrHf scenes (zero on the C103 fracture pair). Masking removed all dense and MINIMA-SP+LG locks without editing pixels (leaving 2 on MINIMA-LoFTR); cropping (+4 px) and matched-noise fill left 0 dense/sparse locks and 1 on MINIMA-LoFTR. Remediation mainly turned silent false accepts into rejected failures: cropped MA-RoMa averaged 12.4 ± 0.55 successes at 20 px versus 4.6 ± 0.55 raw (Section S1 reconciles single-seed Phase 1's 16/67). On 20 bar-free sham pairs across five seeds (Fig. S1a; Table S1), sparse/semi-dense matchers had 0% seed-only flips, whereas dense matchers showed 2.5–12.5% seed-only flips and 7.0–20.0% flips under sham cropping or noise fill, placing single-seed differences of 1–3 pairs within stochastic variance.

**Table 7.** Real-micrograph remediation on 67 AmalgaMatch Velox STEM overlay pairs across four scenes (five-seed mean ± SD for dense matchers; Torr GRIC, *τ* = 5.5 px).

| Matcher | Raw locks | Mask / crop / fill locks | 20 px successes (raw / mask / crop / fill) | Scene locks (32 / 16 / 18 / 1) |
|---|---:|---|---|---|
| MINIMA-SP+LG | 65 | 0 / 0 / 0 | 0 / 6 / 4 / 7 | 31 / 16 / 18 / 0 |
| MINIMA-LoFTR | 46 | 2 / 1 / 1 | 0 / 2 / 4 / 0 | 16 / 15 / 15 / 0 |
| MA-RoMa | 28.8 ± 3.3 | 0 / 0 / 0 | 4.6±0.55 / 10.6±0.89 / 12.4±0.55 / 12.4±1.82 | 9 / 4 / 12 / 0 (seed 0) |
| RoMa v2 | 7.2 ± 1.5 | 0 / 0 / 0 | 11.8±0.45 / 11.6±0.55 / 9.4±0.55 / 11.0±1.58 | 0 / 3 / 4 / 0 (seed 0) |
| MINIMA-RoMa | 7.4 ± 0.9 | 0 / 0 / 0 | 19.2±1.79 / 19.6±1.52 / 19.6±1.52 / 20.2±2.39 | 0 / 3 / 4 / 0 (seed 0) |

In the 40-pair synthetic multi-vendor suite (200 runs per style across the five matchers; Table 8; Fig. 2b), clean, blank, and independent-texture strips produced zero locks, whereas identical non-text texture produced 25 locks and all five vendor layouts produced 12–66 locks across both AmalgaMatch and external pairs. Interior scale bars plus corner logos produced 22 locks and bypassed edge-band detection (0/40). On the 24-pair, four-vendor remediation comparison (480 runs per treatment; Fig. 2c), banners caused 124 locks and cut accurate alignments from 176 to 136 (124 kept, 52 lost, 12 gained; cluster difference −8.3%, 95% CI −14.6% to −2.6%, sign-flip *p* = 0.014). Masking cut locks to 11 (178 accurate; *p* = 0.94 vs. clean), cropping to 0 (175 accurate; *p* = 1.00; median excess depth 0.5–2.0 px), and matched-noise fill to 0 (185 accurate; *p* = 0.47); differences among the three remedies sit within cluster variance.

**Figure 2.** Real STEM and synthetic multi-vendor remediation across the five matchers. **(a)** Locks on 67 real Velox overlay pairs (dense bars show five-seed mean ± SD) across raw, masking, cropping (+4 px), and matched-noise fill. **(b)** Locks on the 40-pair synthetic multi-vendor suite (200 runs/style; slate = AmalgaMatch, light blue = external) with pixel-band recall. **(c)** Four-way remediation on 24 pairs across four vendors (120 runs/vendor; dashed = clean baseline 44/120). **(d)** Falsely accepted locks using 15-scene disjoint Youden cutoffs, ordered identically to panel (b).

**Table 8.** Synthetic 40-pair multi-vendor controls (200 evaluations per style across five matchers) and strictly scene-disjoint Youden lock screening (15 disjoint AmalgaMatch scenes).

| Style (200 runs each) | Locks (AM / Ext) | Pixel-band detect | Scene-disjoint lock FPs (*S*~inl~ / *G*~8×8~ / *n*~inl,*g*~ / 2-stage) | Scene-disjoint TPs (*S*~inl~ / *n*~inl,*g*~ / 2-stage) |
|---|---:|---:|---|---|
| Clean unaltered | 0 (0 / 0) | 0/40 | 0 / 0 / 0 / 0 | 67 / 79 / 77 |
| Blank strip (6.6% control) | 0 (0 / 0) | 0/40 | 0 / 0 / 0 / 0 | 70 / 83 / 79 |
| Indep. texture (6.6% control) | 0 (0 / 0) | 0/40 | 0 / 0 / 0 / 0 | 66 / 82 / 77 |
| Shared texture (non-text) | 25 (16 / 9) | 0/40 | 11 / 1 / 1 / 1 | 65 / 74 / 72 |
| JEOL 1-line (5.2%, dark) | 12 (6 / 6) | 37/40 | 11 / 1 / 2 / 1 | 61 / 74 / 72 |
| Zeiss 2-line (7.5%, diff. text) | 30 (14 / 16) | 39/40 | 22 / 5 / 2 / 1 | 57 / 66 / 61 |
| Velox 2-line (6.6%, gray) | 40 (19 / 21) | 40/40 | 24 / 7 / 2 / 1 | 61 / 66 / 66 |
| Zeiss 2-line (7.5%, same text) | 53 (28 / 25) | 40/40 | 37 / 11 / 3 / 1 | 54 / 58 / 57 |
| TESCAN 3-line (9.5%, light) | 66 (38 / 28) | 39/40 | 46 / 11 / 3 / 2 | 53 / 54 / 54 |
| Interior bar + corner logo | 22 (14 / 8) | 0/40 | 12 / 3 / 8 / 11 | 63 / 76 / 77 |

**Table 9.** Pooled operating points across the five synthetic vendor-banner styles (1,000 runs, 351 accurate) using thresholds calibrated on 15 completely disjoint AmalgaMatch scenes.

| Detector | Youden TP (Rec.) | Youden Prec. | Youden FPs (lock / ord / tot) | 5%-FPR TP (Rec.) | 5%-FPR Prec. | 5%-FPR FPs (lock / ord / tot) |
|---|---:|---:|---|---:|---:|---|
| *S*~inl~ | 286 (81.5%) | 45.8% | 140 / 198 / 338 | 108 (30.8%) | 59.0% | 36 / 39 / 75 |
| *n*~inl~ | 316 (90.0%) | 47.4% | 147 / 204 / 351 | 153 (43.6%) | 43.6% | 104 / 94 / 198 |
| ΣConf | 310 (88.3%) | 47.9% | 144 / 193 / 337 | 155 (44.2%) | 41.8% | 112 / 104 / 216 |
| *G*~8×8~ | 288 (82.1%) | 72.4% | 35 / 75 / 110 | 138 (39.3%) | 92.0% | 6 / 6 / 12 |
| *n*~inl,*g*~ | 318 (90.6%) | 79.9% | 12 / 68 / 80 | 182 (51.8%) | 92.4% | 5 / 10 / 15 |
| *S*~g~ | 288 (82.1%) | 86.5% | 8 / 37 / 45 | 151 (43.0%) | **96.2%** | 5 / 1 / 6 |
| **2-stage (*f*~border~ ≤ 0.50, *n*~inl~)** | 310 (88.3%) | **87.6%** | **6 / 38 / 44** | 148 (42.2%) | 94.9% | **5 / 3 / 8** |

### 3.2 Generalization to Untouched Non-Velox Commercial Micrographs

Evaluating the pre-committed pipeline on 298 untouched micrographs exposed sharp differences among TIFF headers, pixel-band scanning, and CPU OCR (Table 10; Fig. 3a–b). TIFF header parsing missed all 113 non-Velox opaque banners (0%), including all 92 raw Zeiss SmartSEM TIFFs whose intact tag 34118 omits banner height. On AmalgaMatch's 132 Velox STEM TIFFs, FEI XML tag 34683 caught 96 images (48/66 pairs), but 36 large-FOV TIFFs (18/66 pairs) lost their FEI tags during GIMP re-export while keeping burned-in banners, and four bar-free NIST IN718 TIFFs triggered false mismatches.

Without code changes after download, pixel-band detection achieved 0.0 px median boundary error across 107 standard opaque banners (Zeiss GeminiSEM 360, Zeiss SUPRA, Zeiss Crossbeam, TESCAN LYRA3, JEOL solid) with 0 of 31 false positives on bar-free holdout controls (Table 10). However, it clipped all five tall TESCAN Vega banners (158 px, 17.0%) at its 14% cap (129 px), missed flat-band-free transparent text overlays (0/38 band; 20/38 corner), and flagged 3 band (7 total, 6.4%) dark-bordered External-58 micrographs. CPU RapidOCR detected 113 of 113 opaque banners (100%, including 158 px on TESCAN Vega), 6 of 6 corner-boxed bars, and 36 of 38 transparent overlays (94.7%: 3/3 Hitachi, 33/35 JEOL) with 0 of 141 (0.0%) false positives on bar-free images. Combining pixel-band scanning with OCR verification eliminated every dark-border false positive (0/141) while keeping exact row boundaries on standard banners and OCR fallback for tall or transparent overlays.

**Table 10.** Detector benchmark on 298 untouched micrographs (committed prior to download; no code changes after inspection).

| Holdout category | Images | TIFF header | Pixel-band (band / any) | CPU RapidOCR | Gated (band ∩ OCR) |
|---|---:|---:|---:|---:|---:|
| Opaque banners (Zeiss, TESCAN, JEOL, Hitachi) | 113 | 0 (0.0%) | 112 (99.1%) / 113 (100%) | 113 (100%) | 113 (100%) |
| Corner-boxed scale bars | 6 | 0 (0.0%) | 0 / 6 (100%) | 6 (100%) | 6 (100%) |
| Transparent text overlays (JEOL 35, Hitachi 3) | 38 | 0 (0.0%) | 0 / 20 (52.6%) | 36 (94.7%) | 20 (52.6%) |
| Bar-free holdout controls (Optical, JEOL, TESCAN) | 31 | 0 (0.0%) | 0 / 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Bar-free External-58 controls (Manch., Weimar, NIST) | 110 | 0 (0.0%) | 3 (2.7%) / 7 (6.4%) | 0 (0.0%) | 0 (0.0%) |

**Table 11.** GPU registration on 29 unmodified non-Velox pairs across five matchers (145 raw runs, committed pipeline).

| Unmodified non-Velox archive | Runs | Pixel-band detect | Raw locks (frame / border) | Mask border locks | Crop / fill border locks |
|---|---:|---:|---|---|---|
| Zeiss SUPRA [34] (6 pairs, 81 px bar) | 30 | 30/30 | 22 (73%) / 24 (80%) | 2 (7%) | 0 (0%) / 5 (17%) |
| TESCAN LYRA3 [36] (6 pairs, 90 px bar) | 30 | 30/30 | 19 (63%) / 20 (67%) | 2 (7%) | 2 (7%) / 2 (7%) |
| TESCAN Vega [37] (3 pairs, 158 px / 17% bar) | 15 | 15/15 (cap 129 px) | 15 (100%) / 10 (67%) | 0 (8 frame) | 7 (47%) / 1 (7 frame) |
| JEOL transparent text [38] (3 pairs) | 15 | 15/15 (corner) | 3 (20%) / 6 (40%) | 2 (13%) | 1 (7%) / 2 (13%) |
| Hitachi S4800 transparent [41] (3 pairs) | 15 | 0/15 | 0 (0%) / 4 (27%) | 4 (27%) | 6 (40%) / 4 (27%) |
| Zeiss Crossbeam Ni pillars [35] (8 deformed pairs) | 40 | 40/40 | 0 (0%) / 1 (2.5%) | 0 (0%) | 0 (0%) / 0 (0%) |

**Figure 3.** Untouched non-Velox micrographs and realistic asymmetric controls. **(a)** Real banner strips from Zeiss SUPRA, TESCAN LYRA3, TESCAN Vega (17% height), and transparent Hitachi S4800 with pixel-band (dashed orange) and RapidOCR (solid blue) boundaries. **(b)** Detection recall and false-positive rate across 298 untouched micrographs. **(c)** Lock rates across 29 unmodified non-Velox pairs (five matchers) under raw, masking, and cropping. **(d)** Realistic 40-pair asymmetric controls (200 runs each): fixed-pixel TESCAN (90 px) and Zeiss (81 px) across unequal resolutions, mismatched Zeiss + TESCAN, and single-sided Zeiss.

On the 29 unmodified non-Velox pairs across all five matchers (Table 11; Fig. 3c), real Zeiss and TESCAN banners locked whenever interior contrast was weak or views did not overlap: 24/30 (80%, median *f*~border~ = 0.983) on Zeiss SUPRA, 20/30 (67%, median 0.988) on TESCAN LYRA3, and 15/15 (100%) on TESCAN Vega. Pre-committed pixel-band cropping reduced Zeiss SUPRA and TESCAN LYRA3 locks to 0/30 and 2/30, and two-stage screening rejected all raw Zeiss SUPRA locks (0/30 accepted vs. 14/30 for *S*~inl~). On TESCAN Vega, clipping at the 14% cap left 29 px of text and 7/15 residual border locks under cropping, motivating OCR fallback above 14% height. Transparent overlays locked in 4/15 Hitachi and 6/15 JEOL runs (mainly MINIMA-LoFTR and MINIMA-SP+LG). On the 8 paired pre-/post-deformation Zeiss Crossbeam Ni micropillars (40 runs) and 32 same-modality real-banner pairs (160 runs), strong interior matches overcame banners in 195 of 200 raw runs (MINIMA-SP+LG locked on 4 Zeiss GeminiSEM 360 pairs and 1 Crossbeam pair, all restored to 100% by every remedy with zero penalty on the remaining 195 runs).

Realistic asymmetric controls on the 40-pair cohort (Fig. 3d) established two boundaries. First, mismatched-vendor (Zeiss + TESCAN) and single-sided Zeiss pairs produced 0 of 200 frame locks and 3 of 200 minor border failures (0 accepted by two-stage), confirming shared-vendor workflows as the primary risk setting. Second, fixed-pixel TESCAN (90 px) and Zeiss (81 px) banners across unequal resolutions produced 28 and 20 generalized border locks, of which equal-fraction **H**~frame~ caught only 2 and 1; the border check (*f*~border~ > 0.50) caught all 48, cutting lock false accepts from 21 (*S*~inl~) and 14 (*n*~inl~) to 0 (two-stage).

### 3.3 Post-Remediation Quality Control Versus Single-Pass, Appearance, and Two-Pass Baselines

Treating bar-cropped AmalgaMatch (*τ* = 5.5 px, Torr GRIC) as the primary benchmark clarifies what drives quality-control accuracy (Table 12, Panel A; Fig. 4a, c). Once bars are cropped, multiplicative spatial composites add no meaningful gain over geometric inlier count *n*~inl~ or the two-stage rule (*f*~border~ ≤ 0.50, then *n*~inl~). Two-stage AUROC ranged from 0.878 to 0.982, matching *n*~inl~ within +0.001, *G*~8×8~ within −0.010 to +0.011 (all 95% cluster CIs straddling zero), and *n*~inl,*g*~ within −0.008 to +0.002. On sparse and semi-dense matchers, *n*~inl~ outperformed *S*~inl~ after cropping (ΔAUROC +0.159, CI +0.061 to +0.270 on MINIMA-SP+LG; +0.155, CI +0.076 to +0.245 on MINIMA-LoFTR) because match counts vary widely across pairs. Finite-fit and planar-156 subsets preserved identical rankings (Table 12).

**Table 12.** Failure-detector AUROC on AmalgaMatch (187 pairs, 20 px tolerance, Torr GRIC, *τ* = 5.5 px; bold = row maximum) with AUPRC, finite-fit, and planar-156 sensitivity.

| Matcher (20 px / fin.) | *S*~inl~ | *n*~inl~ | ΣConf | −*R*~res~ | −*E*~7°~ (2×) | −*E*~90%~ (2×) | *G*~8×8~ | 2-stage | *S*~g~ | *n*~inl,*g*~ | AUPRC (*S*~inl~ / *n*~inl~ / 2-st / *n*~inl,*g*~) | 2-stage fin. / pln-156 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Panel A: Post-remediation bar-cropped micrographs (primary comparison)** | | | | | | | | | | | | |
| MINIMA-SP+LG (27 / 128) | 0.823 | 0.982 | 0.977 | 0.429 | 0.953 | 0.958 | 0.981 | 0.982 | 0.956 | **0.984** | 0.454 / 0.917 / 0.917 / 0.925 | 0.971 / 0.982 |
| MINIMA-LoFTR (34 / 181) | 0.790 | 0.944 | 0.947 | 0.231 | 0.920 | 0.902 | **0.955** | 0.945 | 0.905 | 0.949 | 0.522 / 0.871 / 0.871 / 0.878 | 0.942 / 0.940 |
| MA-RoMa (56 / 187) | 0.877 | 0.877 | 0.848 | 0.611 | 0.885 | 0.876 | 0.869 | 0.878 | 0.885 | **0.886** | 0.698 / 0.698 / 0.699 / 0.735 | 0.878 / 0.862 |
| RoMa v2 (25 / 187) | 0.961 | 0.961 | 0.948 | 0.464 | 0.914 | 0.954 | **0.967** | 0.961 | **0.967** | 0.965 | 0.792 / 0.792 / 0.792 / 0.801 | 0.961 / 0.956 |
| MINIMA-RoMa (57 / 187) | **0.913** | **0.913** | **0.913** | 0.630 | 0.881 | 0.893 | 0.902 | **0.913** | **0.913** | 0.911 | 0.761 / 0.761 / 0.761 / 0.760 | 0.913 / 0.891 |
| **Panel B: Unremediated raw micrographs (border-contaminated)** | | | | | | | | | | | | |
| MINIMA-SP+LG (23 / 129) | 0.612 | 0.709 | 0.682 | 0.383 | 0.845 | 0.984 | **0.999** | **0.999** | 0.994 | **0.999** | 0.281 / 0.415 / 0.993 / 0.994 | 0.998 / 0.999 |
| MINIMA-LoFTR (30 / 180) | 0.592 | 0.805 | 0.766 | 0.142 | 0.952 | 0.950 | **0.988** | **0.988** | 0.950 | 0.982 | 0.355 / 0.618 / 0.964 / 0.953 | 0.987 / 0.988 |
| MA-RoMa (49 / 187) | 0.848 | 0.848 | 0.778 | 0.458 | 0.909 | 0.913 | 0.927 | 0.939 | 0.943 | **0.945** | 0.653 / 0.653 / 0.824 / 0.843 | 0.939 / 0.934 |
| RoMa v2 (28 / 187) | 0.951 | 0.951 | 0.933 | 0.460 | 0.899 | 0.920 | **0.964** | 0.951 | 0.959 | 0.957 | 0.773 / 0.773 / 0.773 / 0.795 | 0.951 / 0.946 |
| MINIMA-RoMa (56 / 187) | 0.914 | 0.914 | 0.914 | 0.543 | 0.862 | 0.888 | 0.913 | 0.914 | **0.917** | 0.915 | 0.759 / 0.759 / 0.759 / 0.769 | 0.914 / 0.892 |

*Note:* Panel A reuses raw runs for the 120 bar-free pairs. Additional ablations (AURC, MI/NGF, −*C*~cyc~, *S*~sp~, *S*~bg~, stratified raw AUROCs, and MA-ELoFTR) appear in Table S3.

On unremediated raw micrographs (Table 12, Panel B; Fig. 4b), stratifying failures shows why the border gate matters: against shortcut locks alone, border-blind *S*~inl~ dropped to 0.209 on MINIMA-SP+LG, 0.296 on MINIMA-LoFTR, and 0.710 on MA-RoMa (*n*~inl~: 0.280, 0.564, 0.710), whereas the two-stage rule reached 1.000 against locks on all five matchers while matching *n*~inl~ on ordinary failures (0.909–0.994; Table S3). On the five-vendor suite using 15-scene disjoint cutoffs (Table 9; Fig. 4d), the two-stage rule beat every multiplicative composite at Youden's cutoff (87.6% precision, 88.3% recall, 6 lock and 44 total false accepts vs. 79.9% precision and 80 false accepts for *n*~inl,*g*~, and 47.4% precision and 351 false accepts for *n*~inl~) and reached 94.9% precision (5 lock, 3 ordinary false accepts) at 5% FPR.

**Figure 4.** Post-remediation primary quality-control benchmark on 187 AmalgaMatch pairs (*τ* = 5.5 px, Torr GRIC) and scene-disjoint operating points. **(a)** Cropped AUROC heatmap (orange boxes mark row maxima). **(b)** Raw AUROC heatmap. **(c)** Paired ΔAUROC of two-stage minus baselines on cropped micrographs (95% cluster CIs). **(d)** Scene-disjoint precision versus recall on the pooled five-vendor suite (1,000 runs) at Youden (filled) and 5%-FPR (open) cutoffs.

Both two-pass equivariance checks (+7° rotation and 90% crop) doubled L40S runtime (0.15–0.97 s to 0.30–1.94 s per pair) while trailing single-pass two-stage scoring on cropped sparse, semi-dense, RoMa v2, and MINIMA-RoMa runs (Table 12; Fig. 4c). Post-warp 1,024 px CLAHE NGF reached 0.671–0.930 cropped AUROC (MI 0.642–0.818; Table S3), 0.052–0.207 below two-stage. Residual ranking (−*R*~res~) failed because locked text aligned to sub-pixel precision (median 0.96 vs. 2.89 px on microstructure).

Across all 76 accurate cropped AmalgaMatch pairs (25 scenes) and 53 accurate external pairs, *f*~border~ > 0.50 rejected none (0/76, 0/53), and *G*~8×8~ < 0.15 rejected 3/76 and 0/53. Varying border width from 8% to 15% shifted raw *S*~g~ AUROC by < 0.005 (Fig. S1b). Stratified model selection favored affine on normal-incidence STEM/TEM (18 vs. 14 on MA-RoMa; 26 vs. 22 on MINIMA-RoMa) and homography/GRIC on 70°-tilted EBSD (Table S2). At 1,280 px input (30 pairs), 5/10 raw STEM pairs still locked on MA-RoMa (0 cropped) and 832 px two-stage cutoffs transferred directly (12/16 accurate on raw MA-RoMa; 13/18 on MINIMA-RoMa; Table S2). Widening MAGSAC++ *τ* from 5.5 px to 0.3% of diagonal (Fig. S2b; Table S2) raised cropped AmalgaMatch successes on four matchers (MA-RoMa 50 to 59; MINIMA-RoMa 58 to 67) but lowered quality-control AUROC on every matcher and score (MA-RoMa two-stage 0.901 to 0.873; MINIMA-RoMa 0.917 to 0.892), supporting *τ* = 5.5 px as default.

### 3.4 Physical Tolerances, Crystallographic Consequence, and External Transfer

Real EBSD maps translate pixel tolerances into physical grain fidelity (Fig. 5a). On Manchester Zr-4 (0.10 μm step), same-grain retention (< 5° misorientation; 85.4% same phase at 0.5 μm) fell from 77.0% at 0.5 μm to 63.8% at 1.37 μm (1% diagonal), 57.3% at 2.0 μm (20 px), 8.3% at 10 μm, and 0.0–0.4% at 20–30 μm. On additively manufactured NIST IN625 and IN718 (1.0 μm step), retention dropped from 71.8–84.8% at 1–2 μm to 34.2–50.3% at 5 μm and 2.1% (IN718) to 10.6% (IN625) at 19.8 μm (1% diagonal). Thus 1% of diagonal serves as a coarse global initialization target prior to local non-rigid refinement rather than a grain-level tolerance, whereas shortcut locks (100–600 px) destroy grain assignment and exit local capture basins.

Leave-one-out (LOO) landmark uncertainty explains why fixed 20 px tolerances fail on large mosaics (Table 4; Fig. 5b). Median LOO noise stayed low on NIST BSE (4.5 px) and Manchester (3.0 px, max 35.1 px) but reached 19.9 px on Weimar and 20.1 px on NTNU, making 20 px labels ambiguous on two or three Weimar pairs. At 1% of diagonal (16.1–66.1 px, or 6–12 coarse EBSD pixels on Weimar/NTNU), median LOO noise stayed well below tolerance at all four laboratories.

**Figure 5.** Physical grain-assignment consequence, landmark noise, and external transfer (98 bar-free pairs). **(a)** Same-grain retention (< 5° misorientation) versus shift on Manchester Zr-4, NIST IN625, and IN718 EBSD maps. **(b)** Median and maximum LOO landmark noise versus 20 px and 1%-diagonal tolerances. **(c)** CrossModal-17 accepted accuracy (1% diagonal, 15 clusters) comparing base rate against AmalgaMatch *S*~inl~ and two-stage cutoffs (95% cluster CIs). **(d)** NIST optical-to-BSE (40 pairs, 6 clusters) comparing base rate against two-stage screening on chained homographies (95% cluster CIs) and independent manual landmarks.

Table 13 separates external transfer across NIST BSE–BSE (41 pairs, 12 clusters), CrossModal-17 (17 pairs, 15 clusters), and NIST optical-to-BSE (40 pairs, 6 clusters). On NIST BSE–BSE, all five matchers solved 38–41/41 pairs and AmalgaMatch two-stage cutoffs achieved 100% accepted accuracy (36/36 to 41/41 across 12 clusters). On CrossModal-17 at 1% diagonal (Fig. 5c), two-stage AUROC reached 0.944–1.000 and matched *n*~inl~ and *n*~inl,*g*~ identically at the AmalgaMatch cutoff (81.8–84.6% accepted accuracy; cluster 95% CIs 40–100% to 62–100% across 5–11 clusters). At 20 px, only 1–7/17 cross-modal pairs succeeded (Table 13, Panel A).

**Table 13.** Cross-laboratory external transfer separated by cohort with finite-fit base rates, matched-coverage risk, accepted cluster counts (*c*), and cluster-bootstrap 95% CIs (*τ* = 5.5 px, Torr GRIC).

| Matcher | Base (fin. base) | AUROC (*S*~inl~ / *G*~8×8~ / 2-st / *n*~inl,*g*~) | Risk@50% / 70% (2-stage) | AM *S*~inl~ cutoff (*c*) | AM 2-stage cutoff (*c*) [cluster 95% CI] | NIST BSE–BSE / Manual check |
|---|---|---|---|---|---|---|
| **Panel A: CrossModal-17 at 20 px (17 pairs, 15 clusters; cutoffs calibrated on cropped AmalgaMatch at 20 px)** | | | | | | |
| MINIMA-SP+LG | 1/17 (12.5%) | N/A (1 pos) | 0.875 / 0.875 | 1/3 (3) | 1/6 (5) [0–50%] | 40/40 (12) |
| MINIMA-LoFTR | 2/17 (11.8%) | 0.667 / 0.800 / 0.833 / 0.833 | 0.750 / 0.833 | 1/1 (1) | 1/5 (5) [0–60%] | 32/32 (12) |
| MA-RoMa | 7/17 (41.2%) | 0.900 / 0.871 / 0.900 / 0.957 | 0.250 / 0.417 | 7/12 (10) | 7/12 (10) [31–86%] | 38/38 (12) |
| RoMa v2 | 3/17 (17.6%) | 1.000 / 0.976 / 1.000 / 1.000 | 0.625 / 0.750 | 3/3 (3) | 3/3 (3) [100–100%] | 41/41 (12) |
| MINIMA-RoMa | 7/17 (41.2%) | 0.800 / 0.743 / 0.800 / 0.871 | 0.375 / 0.417 | 6/10 (9) | 6/10 (9) [30–90%] | 36/36 (12) |
| **Panel B: CrossModal-17 at 1% diagonal (17 pairs, 15 clusters; cutoffs calibrated on cropped AmalgaMatch at 1% diag)** | | | | | | |
| MINIMA-SP+LG | 5/17 (62.5%) | 0.800 / 0.967 / 0.950 / 0.967 | 0.375 / 0.375 | 5/8 (6) | 5/6 (5) [40–100%] | 40/40 (12) |
| MINIMA-LoFTR | 5/17 (29.4%) | 0.800 / 1.000 / 1.000 / 1.000 | 0.375 / 0.583 | 1/1 (1) | 5/6 (5) [40–100%] | 41/41 (12) |
| MA-RoMa | 11/17 (64.7%) | 0.970 / 0.939 / 0.970 / 1.000 | 0.000 / 0.083 | 11/13 (11) | 11/13 (11) [62–100%] | 38/38 (12) |
| RoMa v2 | 5/17 (29.4%) | 0.983 / 1.000 / 0.983 / 1.000 | 0.375 / 0.583 | 5/6 (5) | 5/6 (5) [40–100%] | 41/41 (12) |
| MINIMA-RoMa | 9/17 (52.9%) | 0.944 / 0.917 / 0.944 / 0.972 | 0.125 / 0.250 | 9/11 (10) | 9/11 (10) [55–100%] | 37/37 (12) |
| **Panel C: NIST Optical-to-BSE at 1% diagonal (40 pairs, 6 clusters; manual landmark verification on 8 pairs)** | | | | | | |
| MINIMA-SP+LG | 19/40 (73.1%) | 0.852 / 0.972 / 0.970 / 0.970 | N/A | 16/21 (6) | 17/22 (6) [60–92%] | Manual: 4/4 (100%) |
| MINIMA-LoFTR | 13/40 (32.5%) | 0.960 / 0.994 / 0.983 / 0.992 | N/A | 10/10 (4) | 12/13 (4) [80–100%] | Manual: 4/4 (100%) |
| MA-RoMa | 27/40 (67.5%) | 0.974 / 0.969 / 0.974 / 0.977 | N/A | 26/30 (6) | 26/30 (6) [76–100%] | Manual: 6/6 (100%) |
| RoMa v2 | 24/40 (60.0%) | 0.997 / 0.997 / 0.997 / 1.000 | N/A | 24/36 (6) | 24/36 (6) [63–74%] | Manual: 5/7 (71%) |
| MINIMA-RoMa | 24/40 (60.0%) | 0.961 / 0.935 / 0.961 / 0.953 | N/A | 22/24 (6) | 22/24 (6) [84–100%] | Manual: 5/6 (83%) |

*Note:* *c* = distinct accepted specimen clusters. On CrossModal-17 at 1% diagonal, *n*~inl~ and *n*~inl,*g*~ cutoffs match 2-stage identically on all five matchers.

On all 40 NIST optical-to-BSE pairs (Table 13, Panel C; Fig. 5d), two-stage AUROC reached 0.961–0.997. AmalgaMatch cutoffs lifted accepted accuracy from 32.5–67.5% unfiltered base rates to 77.3–92.3% across four matchers (83–100% on manual landmarks), while exposing threshold shift on RoMa v2 (AUROC 0.997, yet 24/36 = 66.7% accepted because its AmalgaMatch 1%-diagonal cutoff was permissive for optical-to-BSE inlier counts). Manual landmarks also quantified chained-homography bias: on slice s350 (BSE2–OM), MA-RoMa achieved 26.9 px manual error versus 94.7 px chained, and on s475 (BSE1–OM) 3.2 px manual versus 18.1 px chained.

Finally, the pre-registered leave-one-group-out LTT test at 20 px (*α* = 0.10, *δ* = 0.05) failed under workflow shift: five matchers abstained and MINIMA-RoMa accepted 26/187 pairs at 46.2% held-out error (Table 2; descriptive 1%-diagonal and scene-split LTT results in Table S4 and Fig. S2a).

---

## 4. Discussion

### 4.1 Mechanisms, Remediation Trade-Offs, and Practical Quality Control

Two patterns govern when data bars corrupt automated registration. First, banner locks reflect competition between interior microstructural matches and shared border graphics. When same-modality pairs share strong texture (such as pre-/post-deformation Zeiss Crossbeam Ni micropillars or warped single-modality micrographs), interior inliers overwhelm banners in 98% of runs. When interior matching weakens under cross-modal contrast shifts (STEM dislocation contrast or SEM–EBSD) or non-overlapping batch views (Zeiss SUPRA, TESCAN LYRA3, TESCAN Vega), shared banners capture the estimator across all architectures. Even differing acquisition text triggers locks because static labels, dividing lines, and glyph geometry still align. Second, mismatched-vendor and single-sided controls confirm that shared-vendor workflows (serial sectioning, multi-detector SEM, and in-situ deformation series on one instrument) pose the primary risk.

Comparing metadata, pixel-band, and OCR detectors shows how laboratories should screen archives. Storing metadata outside the raster prevents locks at acquisition, yet existing archives cannot rely on TIFF headers: Zeiss SmartSEM burns datazones without recording strip height in tag 34118 (0/92 detected), and re-exporting Velox TIFFs strips tag 34683 while leaving banners intact (18/66 STEM pairs). Pixel-band scanning gives 0.0 px error on standard banners (< 14% height) but clips tall four-line bars (TESCAN Vega, 17%) and misses transparent overlays (Hitachi, JEOL). Pairing pixel-band scanning with CPU RapidOCR resolves both limits: OCR detects 100% of opaque banners (recovering TESCAN Vega's 158 px boundary) and 95% of transparent overlays with 0 of 141 false positives on bar-free micrographs.

Among remedies, correspondence masking leaves pixels untouched and cleared dense and sparse locks, whereas cropping (+4 px) and matched-noise fill eliminated locks across all five matchers on Velox and synthetic banners with statistically indistinguishable accuracy (*p* ≥ 0.47). For banners taller than 14% or transparent text, cropping to the OCR bounding box is safer than pixel-band noise fill, which left unmasked rows on TESCAN Vega.

Making post-remediation micrographs the primary benchmark also clarifies quality-control design: comparing border-aware scores against border-blind baselines on contaminated images exaggerates score complexity. After bar removal, plain *n*~inl~ matches multiplicative composites (*S*~g~, *n*~inl,*g*~) within 0.011 AUROC while beating *S*~inl~ on sparse/semi-dense matchers and matching or exceeding two-pass equivariance checks at half the GPU cost. Placing the zero-cost guard (*f*~border~ ≤ 0.50) ahead of *n*~inl~ catches fixed-pixel locks missed by **H**~frame~ (48/48 on fixed-pixel Zeiss/TESCAN), rejects zero accurate interior pairs (0/76 AmalgaMatch, 0/53 external), and yields the highest Youden precision (87.6%) on scene-disjoint multi-vendor runs.

### 4.2 Recommended Quality-Control Workflow

Box 1 summarizes a four-step workflow grounded in these benchmarks.

> **Box 1. Recommended Workflow for Automated Correlative Microscopy Registration**
> 1. **Detect and remediate burned-in overlays before fitting.** Do not rely on TIFF headers alone. Pair pixel-band scanning with lightweight CPU OCR (RapidOCR) to catch tall (> 14%) banners and transparent text without dark-border false positives. Apply correspondence masking on dense or sparse matchers when pixels must remain unaltered, or per-image cropping (+4 px margin) or matched-noise fill across mixed archives.
> 2. **Estimate planar transforms with MAGSAC++ and Torr's GRIC.** Fit affine and homography models at *τ* = 5.5 native pixels and select by Torr's GRIC [15] over all shared correspondences. Widening *τ* to 0.3% of diagonal can lift recall on large mosaics but lowers quality-control AUROC across all matchers.
> 3. **Screen alignments in one pass with the two-stage border-guarded rule.** Reject or route to manual inspection any alignment with *f*~border~ > 0.50 (or low spread *G*~8×8~ < 0.15), and threshold remaining alignments by inlier count *n*~inl~. Caution: specimens whose informative features lie legitimately along image edges (coatings, cross-sections, free edges, or crack lips) can trigger *f*~border~ > 0.50 falsely and should be inspected before rejection.
> 4. **Calibrate thresholds on the target instrument, modality, and physical tolerance.** Fixed AmalgaMatch cutoffs give an initial baseline, but workflow shifts can misalign thresholds even near AUROC 1.0 (RoMa v2 optical-to-BSE) and break formal risk-control guarantees. Express acceptable error in physical micrometers relative to grain or feature size.

### 4.3 Limitations

Although Phase 5 confirmed real locks across Zeiss, TESCAN, JEOL, and Hitachi archives, the 29 unmodified non-Velox pairs lack independent landmarks, so non-Velox accuracy was measured via same-modality warps and fixed-pixel controls rather than cross-modal non-Velox ground truth. Floating interior scale bars and detached corner logos bypass edge-band scanning and remain only partially caught by border-fraction checks (11/22 locks accepted at Youden's cutoff), requiring OCR-based interior masking. On the 31 AmalgaMatch pairs whose directly optimized homography residuals exceed 20 px, global planar models require subsequent non-rigid local registration. Dense matchers exhibit 2.5–12.5% run-to-run variance on hard micrographs, limiting single-seed 1–3 pair comparisons. Finally, external cross-modal benchmarks remain modest in specimen cluster count (15 CrossModal-17 and 6 NIST optical–BSE clusters), so laboratories should verify operating cutoffs on local specimen batches.

---

## 5. Conclusions

Shared burned-in microscope data bars induce reproducible shortcut locks across real Velox STEM, Zeiss, and TESCAN micrographs that defeat standard inlier-fraction, residual, and cycle-consistency checks, whereas mismatched-vendor and single-sided pairs rarely lock. Because vendor TIFF headers fail on unmodified Zeiss SmartSEM files and re-exported Velox TIFFs, laboratories should combine pixel-band detection with lightweight CPU OCR before masking, cropping, or noise-filling banners. After banner remediation, a single-pass two-stage check (rejecting alignments with more than half of geometric inliers in the outer 12% border and otherwise thresholding geometric inlier count) matches complex spatial composites and outperforms two-pass equivariance checks, provided operating thresholds are calibrated to the target imaging workflow and physical microstructural tolerance.

---

## Declarations

### Funding

This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

### Conflict of Interest

The author declares no competing financial or non-financial interests.

### Ethical Approval

Not applicable; this study analyzes exclusively public materials-microscopy image datasets.

### AI-Use Disclosure

Large language model tools assisted with software scripting, figure layout, and manuscript copy-editing under the author's supervision. The author designed all experiments, checked every number and code path, and takes full responsibility for the work.

### Data and Code Availability

All protocols, detection and quality-control code, per-run CSVs, and figure scripts are public on GitHub [14] and prepared for Zenodo DOI archival upon publication. No third-party micrographs or GPL scripts are redistributed; scripts rebuild every cohort from public archives: AmalgaMatch (CC BY 4.0 [3]), Manchester DefDAP (CC BY 4.0 [21–26]), Weimar refodat.86 (CC BY 4.0 [27]), NTNU Al–Mn (CC BY 4.0 [28, 29]), NIST AM Bench 2022 (NIST Open Data [30, 31]), and ten open-access Zenodo SEM archives [33–42].

---

## References

1. Durmaz AR, Lamb JD, Zaripova K, Vailhe M, Pürstl JT, Schulte J, Ackermann M, Echlin MP, Pollock TM (2026) A correlative microscopy dataset for multimodal data fusion and image matching in materials science. *Scientific Data* 13:1734. https://doi.org/10.1038/s41597-026-07961-2
2. Durmaz AR, Lamb JD, Echlin MP, Pollock TM (2026) Foundation models for multimodal image data fusion in materials science. *Frontiers in Materials* 13:1815017. https://doi.org/10.3389/fmats.2026.1815017
3. Durmaz AR (2026) AmalgaMatch: A correlative microscopy dataset for multimodal data fusion and image matching in materials science (Version 1.0.0). Fordatis, Fraunhofer-Gesellschaft. https://doi.org/10.24406/fordatis/436
4. Edstedt J, Sun Q, Bökman G, Wadenbäck M, Felsberg M (2024) RoMa: Robust dense feature matching. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 19790–19800. https://doi.org/10.1109/CVPR52733.2024.01871
5. He X, Yu H, Peng S, Tan D, Shen Z, Bao H, Zhou X (2025) MatchAnything: Universal cross-modality image matching with large-scale pre-training. arXiv preprint arXiv:2501.07556. https://doi.org/10.48550/arXiv.2501.07556
6. Edstedt J, Nordström D, Zhang Y, Bökman G, Wadenbäck M, Felsberg M (2025) RoMa v2: Harder better faster denser feature matching. arXiv preprint arXiv:2511.15706. https://doi.org/10.48550/arXiv.2511.15706
7. Ren J, Jiang X, Li Z, Liang D, Zhou X, Bai X (2025) MINIMA: Modality invariant image matching. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 23059–23068. https://doi.org/10.1109/CVPR52734.2025.02147
8. Cai F (2026) Image tiling does not solve field-of-view mismatch in correlative microscopy registration. Manuscript under review (supplied for editorial overlap review).
9. Geirhos R, Jacobsen JH, Michaelis C, Zemel R, Brendel W, Bethge M, Wichmann FA (2020) Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2(11):665–673. https://doi.org/10.1038/s42256-020-00257-z
10. Barath D, Noskova J, Ivashechkin M, Matas J (2020) MAGSAC++, a fast, reliable and accurate robust estimator. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 1301–1309. https://doi.org/10.1109/CVPR42600.2020.00138
11. Weyand T, Tsai CY, Leibe B (2015) Fixing WTFs: Detecting image matches caused by watermarks, timestamps, and frames in internet photos. In: *Proceedings of the IEEE Winter Conference on Applications of Computer Vision (WACV)*, pp 1185–1192. https://doi.org/10.1109/WACV.2015.162
12. Chum O, Werner T, Matas J (2005) Two-view geometry estimation unaffected by a dominant plane. In: *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, vol 1, pp 772–779. https://doi.org/10.1109/CVPR.2005.354
13. Schönberger JL, Frahm JM (2016) Structure-from-motion revisited. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 4104–4113. https://doi.org/10.1109/CVPR.2016.445
14. Cai F (2026) Code, archived protocols, and benchmark tables for correlative microscopy registration quality control. GitHub. https://github.com/fronkt/correlative-microscopy-alignment
15. Torr PHS (1998) Geometric motion segmentation and model selection. *Philosophical Transactions of the Royal Society of London. Series A* 356(1740):1321–1340. https://doi.org/10.1098/rsta.1998.0224
16. DeTone D, Malisiewicz T, Rabinovich A (2018) SuperPoint: Self-supervised interest point detection and description. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, pp 337–349. https://doi.org/10.1109/CVPRW.2018.00060
17. Lindenberger P, Sarlin PE, Pollefeys M (2023) LightGlue: Local feature matching at light speed. In: *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp 17581–17592. https://doi.org/10.1109/ICCV51070.2023.01616
18. Sun J, Shen Z, Wang Y, Bao H, Zhou X (2021) LoFTR: Detector-free local feature matching with transformers. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 8918–8927. https://doi.org/10.1109/CVPR46437.2021.00881
19. Wang Y, He X, Peng S, Tan D, Zhou X (2024) Efficient LoFTR: Semi-dense local feature matching with sparse-like speed. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 21666–21675. https://doi.org/10.1109/CVPR52733.2024.02047
20. Atkinson MD, Thomas R, Crowther P, Fullwood D, Quinta da Fonseca J, Harte A (2023) MechMicroMan/DefDAP: v0.93.6. Zenodo. https://doi.org/10.5281/zenodo.10160238
21. Thomas R (2023) Dataset for: The role of hydrides and precipitates on the strain localisation behaviour in a zirconium alloy. Zenodo. https://doi.org/10.5281/zenodo.8383311
22. Hu D (2024) HRDIC and EBSD data for the study of early stage plasticity of a Ni-base superalloy. Zenodo. https://doi.org/10.5281/zenodo.13755208
23. Thomas R, Lunt D, Smith A, Donoghue J, Cao S (2024) Dataset: The effect of a keyhole defect on strain localisation in an additive manufactured titanium alloy. Zenodo. https://doi.org/10.5281/zenodo.14245480
24. Yang B, Xu X, Lunt D, Zhang F, Atkinson MD, Li Y, Llorca J, Zhou X (2024) Dataset used in the publication entitled "Grain size dependence of microscopic strain distribution in a high entropy alloy at the onset of plastic deformation". Zenodo. https://doi.org/10.5281/zenodo.14532401
25. Smith A, Lunt D, Thomas R, Taylor M, Davis A, Martinez F, Candeias A, Gholinia A, Preuss M, Donoghue J (2025) Dataset for "A new approach to SEM in-situ thermomechanical experiments through automation". Zenodo. https://doi.org/10.5281/zenodo.16633511
26. Thomas R, Lunt D (2026) Dataset for: The effect of loading direction on slip and twinning in an irradiated zirconium alloy. Zenodo. https://doi.org/10.5281/zenodo.21218524
27. Kleiner F (2026) BSE and EBSD measurements of 7d hydrated alite. refodat. https://doi.org/10.71758/refodat.86
28. Ånes HW, van Helvoort ATJ, Marthinsen K (2022) Correlated subgrain and particle analysis of a recovered Al–Mn alloy by directly combining EBSD and backscatter electron imaging. *Materials Characterization* 193:112228. https://doi.org/10.1016/j.matchar.2022.112228
29. Ånes HW, van Helvoort ATJ, Marthinsen K (2022) Electron backscatter diffraction data and backscatter electron images from a cold-rolled and recovered Al–Mn alloy. Zenodo. https://doi.org/10.5281/zenodo.6470217
30. Schwalbach EJ, Chapman MG, Shah MN, Uchic MD, Levine LE, Hrabe N, Kafka O, Moser N, Carson R, Belak J (2023) AM Bench 2022 IN625 3D microstructure reconstructions (Version 1.1.1). National Institute of Standards and Technology. https://doi.org/10.18434/mds2-2765
31. Schwalbach EJ, Chapman MG, Shah MN, Uchic MD, Levine LE, Hrabe N, Kafka O, Moser N, Lane B, Carson R, Belak J (2024) AM Bench 2022: IN718 serial sectioning and X-ray computed tomography measurement data (Version 1.2.1). National Institute of Standards and Technology. https://doi.org/10.18434/mds2-2767
32. Levine L, Lane B, Becker C, Belak J, Carson R, Deisenroth D, Glaessgen E, Gnaupel-Herold T, Gorelik M, Greene G, Habib S, Higgins C, Hill M, Hrabe N, Killgore J, Kim JW, Lemson G, Migler K, Moylan S, Pagan D, Phan T, Praniewicz M, Rowenhorst D, Schwalbach E, Seppala J, Simonds B, Stoudt M, Weaver J, Yeung H, Zhang F (2024) Outcomes and conclusions from the 2022 AM Bench measurements, challenge problems, modeling submissions, and conference. *Integrating Materials and Manufacturing Innovation* 13(3):598–621. https://doi.org/10.1007/s40192-024-00372-4
33. Ceballos R, Alveal JP, Pérez A, Fernández N (2026) Data and code for: Antennal sensilla of *Leptoglossus chilensis* (Zeiss GeminiSEM 360 raw micrographs). Zenodo. https://doi.org/10.5281/zenodo.24064689
34. Zouari M, Hribernik S, Schwarzkopf M, DeVallance DB (2023) Properties and formaldehyde removal efficiency of biocarbon-MnO~2~ particles (Zeiss SUPRA SEM micrographs). Zenodo. https://doi.org/10.5281/zenodo.10214401
35. Bandla DS, Lee S, Kirchlechner C (2025) Dataset: High-temperature micropillar compression data for Nickel bicrystals with a high-angle grain boundary (Zeiss Crossbeam). Zenodo. https://doi.org/10.5281/zenodo.17725223
36. Mouralová K (2023) Mikrostruktura materiálů Ampcoloy 940 a Albromet W130 (TESCAN LYRA3 and optical micrographs). Zenodo. https://doi.org/10.5281/zenodo.7953246
37. Studenovska H, Souigbui M, Cimrová V, Hodan J (2026) Dataset for structure-guided modulation of ultrathin poly(γ-benzyl-L-glutamate) membranes (TESCAN Vega micrographs). Zenodo. https://doi.org/10.5281/zenodo.22704383
38. Orefice M, Xu X, Žužek Rožman K, Šturm S (2020) Image analysis data for the study of the reactivity of the phases in Nd-Fe-B magnets (JEOL SEM micrographs). Zenodo. https://doi.org/10.5281/zenodo.3753084
39. Tian C, Rejiba K (2026) Data from micromechanical response of an electrodeposited NiP metallic glass by pillar compression (Hitachi S4800). Zenodo. https://doi.org/10.5281/zenodo.21722972
40. Strauch A, Altmann ML, Tönjes A (2025) Experimental data on Ti-6Al-4V and Cu powder blends for additive manufacturing. Zenodo. https://doi.org/10.5281/zenodo.17037765
41. Chow E (2014) Hitachi S4800 multi-voltage micrographs. Zenodo. https://doi.org/10.5281/zenodo.4952210
42. Hickman-Lewis K (2026) Optical microscopy, SEM, and EDS datasets from stromatolites. Zenodo. https://doi.org/10.5281/zenodo.19290357
43. Maes F, Collignon A, Vandermeulen D, Marchal G, Suetens P (1997) Multimodality image registration by maximization of mutual information. *IEEE Transactions on Medical Imaging* 16(2):187–198. https://doi.org/10.1109/42.563664
44. Haber E, Modersitzki J (2007) Intensity gradient based registration and fusion of multi-modal images. *Methods of Information in Medicine* 46(3):292–299. https://doi.org/10.1160/ME9046
45. Zuiderveld K (1994) Contrast limited adaptive histogram equalization. In: Heckbert PS (ed) *Graphics Gems IV*, Academic Press, pp 474–485. https://doi.org/10.1016/B978-0-12-336156-1.50061-6
46. Hanley JA, McNeil BJ (1982) The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology* 143(1):29–36. https://doi.org/10.1148/radiology.143.1.7063747
47. Geifman Y, El-Yaniv R (2017) Selective classification for deep neural networks. In: *Advances in Neural Information Processing Systems (NeurIPS)*, vol 30, pp 4878–4887.
48. Efron B, Tibshirani RJ (1993) *An Introduction to the Bootstrap*. Chapman & Hall/CRC. https://doi.org/10.1201/9780429246593
49. McNemar Q (1947) Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika* 12(2):153–157. https://doi.org/10.1007/BF02295996
50. Youden WJ (1950) Index for rating diagnostic tests. *Cancer* 3(1):32–35. https://doi.org/10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3
51. Bates S, Angelopoulos AN, Lei L, Malik J, Jordan MI (2021) Distribution-free, risk-controlling prediction sets. *Journal of the ACM* 68(6):1–34. https://doi.org/10.1145/3478535
52. Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L (2025) Learn then test: Calibrating predictive algorithms to achieve risk control. *The Annals of Applied Statistics* 19(2):1641–1662. https://doi.org/10.1214/24-AOAS1998
