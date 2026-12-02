---
title: "Burned-In Instrument Data Bars and Matching Locks in Correlative Electron Microscopy"
article_type: "Technical Article"
running_head: "Data-Bar Matching Locks in Correlative Microscopy"
---

# Burned-In Instrument Data Bars and Matching Locks in Correlative Electron Microscopy

**Frank Cai**

Purdue University, West Lafayette, IN, USA

Correspondence: Frank Cai (frankyc11223@gmail.com). ORCID: 0009-0003-0041-1459

**Article type:** Technical Article

**Running head:** Data-Bar Matching Locks in Correlative Microscopy

**Keywords:** correlative microscopy; image registration; data-bar artifacts; quality control; registration failure detection; optical character recognition

---

## Abstract

Pretrained neural matchers accelerate correlative electron microscopy registration, yet planar fitting returns a transform whenever correspondences align any shared high-contrast structure, including burned-in commercial instrument data bars. In same-instrument workflows where both micrographs carry vendor overlays, shared banner text induces geometric matching locks across neural and classical matchers alike. Across 498 micrographs spanning five commercial ecosystems (FEI/Thermo Fisher, Zeiss, TESCAN, JEOL, and Hitachi), vendor TIFF headers missed all raw Zeiss SmartSEM banners and re-exported Velox or TESCAN files, whereas an optical character recognition (OCR) hybrid detector with conditional native-resolution edge tiling located 100% of opaque banners (1.0 px median error) and 89.5% of transparent overlays with zero bar-free false positives. Unmodified banners locked two-thirds of non-overlapping four-vendor controls and dominated overlapping series. Tiled OCR-hybrid cropping eliminated all opaque-banner locks across real and synthetic suites while preserving more specimen area than blind bottom crops up to 20%, and matched or exceeded fixed-crop accuracy on AmalgaMatch. After banner removal, an outer-border gate never fired on accurate AmalgaMatch or external fits while falsely rejecting 69.5% of accurate edge-localized fits, leaving plain geometric inlier count as the preferred single-pass score. Local threshold calibration requires target-batch validation matched to grain-scale tolerances, as small-sample calibration succeeded on high-yield intra-modal batches but failed on heterogeneous low-yield workflows.

---

## 1. Introduction

Correlative microscopy combines crystallographic, compositional, and topographic measurements acquired across separate instruments from a single specimen region [1, 2], linking electron backscatter diffraction (EBSD) maps with high-resolution digital image correlation (HR-DIC) strain fields or registering backscattered electron (BSE) images against secondary electron (SE), optical, and scanning transmission electron microscopy (STEM) frames [1, 2]. Because manual landmarking scales poorly to multi-slice datasets, laboratories increasingly adopt pretrained neural matchers [1–7].

Recent architectures span dense RoMa regressors [4]—MatchAnything-RoMa (MA-RoMa) [5], RoMa v2 [6], and MINIMA-RoMa [7]—semi-dense transformers such as MatchAnything-ELoFTR (MA-ELoFTR) [5] and MINIMA-LoFTR [7], and sparse MINIMA SuperPoint+LightGlue (MINIMA-SP+LG) [7]. On AmalgaMatch [1, 3], single-pass alignment within 20 source pixels succeeds on roughly 13%–32% of remediated pairs across dense models [2, 8]. Because robust fitting returns a homography from any four non-collinear correspondences regardless of microstructural validity, batch pipelines require automated artifact handling and registration quality control (QC).

Durmaz et al. [2] introduced retained-inlier fraction *S*~inl~ for QC on bar-free SameSlice and SerialSectioning subsets of AmalgaMatch and noted qualitatively that embedded overlays can divert matchers. Several AmalgaMatch workflows still contain unmodified commercial banners, notably 66 Thermo Fisher Velox STEM pairs across three MoTaTiZrHf subclasses. Although visually analogous to deep shortcut learning [9], this failure is a geometric degeneracy affecting both classical and neural matchers: when *S*~inl~ ≥ 0.1711 was transferred from bar-free workflows to the remaining groups, all 42 false acceptances occurred in those Velox STEM frames because aligned banner typography produced a near-identity transform accepted by MAGSAC++ [10] despite 50–600 px specimen offsets.

Adjacent fields encounter related border artifacts. Medical-imaging pipelines detect burned-in DICOM patient text using OCR rules [11], scene-text detectors such as EAST [12] and CRAFT [13] localize arbitrary typography, and internet photo matching removes false watermark locks [14] alongside geometric degeneracy checks in structure-from-motion [15, 16]. Materials workflows traditionally rely on manual landmarking as in DefDAP [17] or intensity-based mutual-information registration such as elastix [18]. Yet no systematic materials-microscopy study has quantified commercial data-bar locks across vendors, benchmarked header parsing against pixel and OCR detectors on locked archive holdouts, compared automated remediation against aggressive fixed crops with paired cluster CIs, or separated post-remediation screening from contaminated inputs.

We address those four gaps within a defined operational scope: asymmetric controls show that matching locks arise primarily in same-instrument dual-banner workflows (multi-detector SEM, serial sectioning, and in-situ series), whereas single-sided or mismatched cross-instrument overlays rarely lock. A companion study by the same author [8] examines field-of-view scale mismatch and image tiling on AmalgaMatch and shares no experiments, figures, tables, or claims with this article.

---

## 2. Materials and Methods

### 2.1 Registration Pipeline and Geometric Model Selection

All neural registrations ran in isolated GPU processes (NVIDIA L40S, L4, and A10G) using archived public code [19]. Each pair mapped target to source coordinates with MAGSAC++ [10] at 0.999 confidence and inlier threshold *τ* = 5.5 native source pixels (10,000 iterations on main single-seed and five-seed dense AmalgaMatch runs; 3,000 iterations on earlier five-seed Velox and four-vendor sweeps in Tables S2a and S3a). Runs yielding fewer than four correspondences or no finite transform received infinite error and score −∞.

Both 6-DoF affine and 8-DoF homography models were fitted on every correspondence set, choosing whichever minimized an adapted geometric robust information criterion (GRIC) [20] over all *N* correspondences:

$$ GRIC = ∑~*i*=1..*N*~ min(*e*~*i*~² / *σ*², *λ*~3~(*r*~dim~ − *m*)) + *λ*~1~ *m* *N* + *λ*~2~ *k* $$ (1)

Here *e*~*i*~ = ‖proj(**H**, *p*~*i*,tgt~) − *p*~*i*,src~‖~2~ is one-way transfer residual in native source pixels, *r*~dim~ = 4, *m* = 2, *λ*~1~ = ln 4, *λ*~2~ = ln(4*N*), *λ*~3~ = 2, *k* ∈ {6, 8}, and *σ* = *τ* / 2. Because Eq. (1) normalizes a one-way residual by a scalar variance rather than full correspondence-space covariance or Sampson error in ℝ^4^, it acts as an adapted heuristic. Its modest complexity gap 2 ln(4*N*) (12.0 at *N* = 100 to 21.2 at *N* = 10,000) lets dense matchers favor homography on normal-incidence STEM pairs where 6-DoF affine retains 0–4 more fits, while aiding 70°-tilted EBSD scans by 0–6 fits (Section S4).

Table 1 lists the six neural matchers and two classical local-feature baselines, SIFT [21] and AKAZE [22], evaluated at mutual descriptor ratio 0.80. Because dense regressors emit fixed sample counts, *S*~inl~ = *n*~inl~ / *n*~matches~ is a scalar multiple of *n*~inl~ and induces identical dense rankings. Across cohorts, MA-ELoFTR stayed near the performance floor (5/187 AmalgaMatch, 0/17 CrossModal-17, 0/20 NIST IN718 at 2.47× scale), traced in Table S2a to Efficient LoFTR's ~2× scale-gap ceiling; we report all-six totals alongside a five-active-matcher sensitivity subset excluding MA-ELoFTR. Fixing *τ* = 5.5 native pixels under an 832 px input cap varies effective matcher-pixel stringency by ~3× across resolutions; decoupled thresholds and 1,280 px inputs (30 pairs) are analyzed in Section S4.

**Table 1.** Neural matchers and classical baselines evaluated in the registration pipeline.

| Matcher | Paradigm | Input sizing | Correspondence cap |
|---|---|---|---|
| MINIMA-SP+LG [7, 23, 24] | Sparse keypoint graph | Aspect-preserving cap 832 px | Up to 2,048 keypoints |
| MA-ELoFTR [5, 25]^a^ | Semi-dense transformer | Fixed 832 × 832 resize | Confidence ≥ 0.20 |
| MINIMA-LoFTR [7, 26] | Semi-dense transformer | Aspect-preserving cap 832 px | Up to 2,048 matches |
| MA-RoMa [5] | Dense warp regressor | Aspect-preserving cap 832 px | 10,000 warp samples |
| RoMa v2 [6] | Dense warp regressor | Aspect-preserving cap 832 px | 5,000 warp samples |
| MINIMA-RoMa [4, 7] | Dense warp regressor | Aspect-preserving cap 832 px | 10,000 warp samples |
| SIFT [21] (classical) | DoG local descriptors | Native resolution | Mutual Lowe ratio 0.80 |
| AKAZE [22] (classical) | Nonlinear binary features | Native resolution | Mutual Hamming ratio 0.80 |

*Note:* Coordinates mapped back to native pixels before MAGSAC++. ^a^MA-ELoFTR passed translation controls (100% ≤ 5 px) but failed across > 2× scale gaps; sensitivity totals excluding MA-ELoFTR are denoted as the five active matchers.

### 2.2 Datasets, Controls, and Ground-Truth Verification

AmalgaMatch [1, 3] comprises 187 multimodal pairs across six workflows, 156 unique files, and **35 fine scenes nested inside 19 specimen subclasses** (Table S1c; manifest amalgamatch_187_inventory.csv). By overlay class, the 187 pairs partition into 66 Velox bottom-banner STEM pairs (3 MoTaTiZrHf subclasses), 6 C103 corner scale-bar pairs (1 pair shares corners on both images), 1 Ti~3~AlC~2~ STEM pair with an undocumented 200 nm scale bar (WBDF2-1-10_Ti3AlC2.tif), and 114 bar-free pairs (66 + 6 + 1 + 114 = 187). Registration error *ε* is mean Euclidean landmark distance in native source pixels, scored at 20 px and 1.0% source diagonal. Direct nonlinear optimization confirmed planar feasibility (≤ 20 px) on 156 pairs and non-planar floors (> 20 px; median 28.1 px, max 51.3 px) on 31 curved-foil STEM and serial-section pairs.

External cross-laboratory validation comprised 58 bar-free pairs across four laboratories and 27 clusters (Table 2): 17 cross-modal pairs from Manchester DefDAP [17, 27–32], Weimar hydrated alite [33], and NTNU Al–Mn [34, 35] (CrossModal-17, 15 clusters), plus 41 NIST AM Bench 2022 IN625/IN718 serial-section BSE pairs [36–38] (12 clusters). Forty NIST optical-to-BSE pairs whose chained homographies diverged from manual landmarks by 12.5–25.4 target pixels were excluded; 8 manually landmarked optical–BSE pairs (2 clusters) appear separately in Table S6a. Leave-one-out (LOO) residuals across homography, 12-DoF quadratic warps, and thin-plate splines (TPS) [39] quantified non-planar distortion. On NIST BSE, independent manual checks across 17 slices differed from volume-projected landmarks by 4.0–4.9 target pixels, establishing a source-coordinate uncertainty floor of **1.37–1.69 µm** (2.00–2.45 source px on 0.500× IN625; 1.00–1.23 source px on 0.250× IN718).

**Table 2.** External cross-laboratory benchmarks (58 primary bar-free pairs across four laboratories, plus 8 manual NIST optical–BSE pairs).

| Laboratory and workflow | Material and modalities | Pairs (clusters) | Native width × height (px) | 1% diagonal tol. (px / µm) | LOO med. (px): Hom. / Quad. / TPS |
|---|---|---|---|---|---|
| Manchester DefDAP [17, 27–32] | Zr-4, Ni, Ti-6Al-4V, HEA; EBSD and HR-DIC | 11 (11) | W: 336–2,503; H: 280–1,940 | 16.1 / 3.3 | 3.06 / 2.35 / 3.60 |
| Weimar refodat [33] | Hydrated alite (C~3~S); SEM-BSE and EBSD | 3 (1) | W: 4,935–6,917; H: 3,999–5,525 | 66.1 / 12.5 | 18.13 / 21.21 / 15.77 |
| NTNU Ånes [34, 35] | Cold-rolled Al–Mn (AA3103); BSE and EBSD | 3 (3) | W: 3,100–3,600; H: 3,460–3,858 | 52.1 / uncal. | 18.24 / 11.83 / 5.20 |
| NIST AM Bench [36–38]^a^ | IN625 (21), IN718 (20); BSE FOV1 and FOV2 | 41 (12) | 2,048 × 2,048 | 29.0 / 19.8 | 0.00 / 0.00 / 0.01 |
| NIST OM–BSE check [37] | IN718; Optical mosaic and BSE (6-pt GCPs) | 8 (2) | 1,724 × 1,668 | 24.0–29.0 / — | Manual 6-pt GCPs (exploratory) |

*Note:* GCP denotes ground-control point; uncal. denotes uncalibrated PNG exports. ^a^Independent manual checks across 17 NIST slices differed by 4.0–4.9 target px (1.37–1.69 µm in source coordinates).

For vendor banner detection, we assembled **498 unique micrographs** from 15 open-access Zenodo and Dryad SEM archives [40–54] plus AmalgaMatch and External-58, split into **266 development files** and **232 locked-holdout files** downloaded after locking detection code (449 materials, 44 biological Zeiss GeminiSEM 360 sensilla [40], and 5 geological bar-free JEOL stromatolite controls [49]; Section S1). Single-annotator visual inspection established ground-truth banner boundaries (186 opaque + 38 transparent + 14 corner boxes + 1 discovered Ti~3~AlC~2~ scale bar + 259 bar-free = 498).

Four GPU cohorts tested locks and false rejections: (i) **Real 3-vendor overlapping (19 pairs):** Zeiss Crossbeam Ni micropillars (8 [42]), FEI DualBeam cement/C~3~S frames (8 [51, 52]), and Hitachi S4800 multi-kV transparent frames (3 [48]), with interior drift checked via CLAHE-ECC on cropped interiors; (ii) **Real 4-vendor non-overlapping controls (24 pairs):** disjoint fields within Zeiss SUPRA (6 [41]), TESCAN LYRA3 (6 [43]), TESCAN Vega 17% bars (3 [44]), JEOL transparent (3 [45]) and solid (3 [53]) bars, and FEI Helios Mg (3 [50]); (iii) **Contrast-perturbed 5-vendor GT (35 pairs):** real vendor interiors (6 each FEI, Zeiss, LYRA3, Vega, JEOL + 5 Hitachi 120 px solid bars on bar-free SEM [46, 49]) warped by exact similarity transforms (*dx* ∈ [−115, +120], *dy* ∈ [−75, +80] px, scale 0.82–1.18, rotation −4.5° to +5.0°) under inverted gamma (1 − *I*^0.85^), blurred gamma (*σ* = 1.8 px, *I*^1.65^), or folded contrast (1.6|*I* − 0.5|) plus noise (*σ* = 0.05–0.06), appending unwarped real vendor banners with 25 interior landmarks; and (iv) **Bar-free edge-localized controls (24 pairs):** NIST, Manchester (18), and bar-stripped HDPE crack-lip SEM textures (6 [54]) confined to an 11% wavy edge strip (1.5% amplitude, 12 px feather) against simulated resin (median × 0.35 clamped between 25 and 70, *σ* = 2.5), shifted ±35 px longitudinally and ±6 px transversely (±1.5°, 18 edge landmarks).

Synthetic controls appended non-text strips, five synthetic vendor banners (Velox, Zeiss same/diff, JEOL, TESCAN 3-line), floating interior scale bars plus corner logos, and asymmetric controls onto 40 bar-free pairs (20 AmalgaMatch scenes, CrossModal-17, 3 NIST slices), plus a five-seed 24-pair × 4-vendor dense subset. EBSD grain segmentation followed ASTM E2627-13(2019) [55] (< 5° misorientation with full 6/mmm hexagonal or m-3m cubic symmetry, ≥ 10-pixel minimum grain size) on Manchester Zr-4 (0.1 µm step) and NIST IN718/IN625 (1.0 µm step), reporting grain-ID retention versus shift normalized by area-weighted median equivalent diameter *d*~50,area~. Multi-scale ECC refinement [56] tested capture basins on 12 NIST BSE and 8 Manchester EBSD–DIC pairs.

### 2.3 Banner Detection and Remediation Algorithms

Five automated detectors were benchmarked across all 498 micrographs using the exact parameters in Table 3: (1) a **vendor metadata parser** inspecting FEI/Thermo TIFF tags 34682/34683 (with an orientation guard preventing false flags on 90°-rotated TIFFs), Zeiss tag 34118, TESCAN tag 50431, and JEOL/Hitachi .txt sidecars; (2) a **capped 14% pixel-band detector** combining 32-bin modal row scanning with a separate 30% corner-caption search (Table 6 splits Band and Any triggers); (3) an **adaptive 24% pixel-band detector** lifting the height ceiling to catch 17% TESCAN Vega bars while rejecting dark resin via internal stroke-gradient and interior-texture checks; (4) **standalone RapidOCR** (CPU PP-OCRv4 ONNX) scanning 640-px downscaled outer 22% top and bottom strips for microscopy text boxes; and (5) **tiled OCR-hybrid**, which runs the 640-px pass first and triggers overlapping ≤ 1,280-px horizontal edge tiles only when nothing is found on micrographs wider or taller than 2,400 px, then refines opaque banner boundaries inward to *h*~band~ + 4 px (falling back to the OCR strip margin on transparent overlays).

GPU remediation compared four strategies: (i) **edge cropping** removing detected top or bottom strips per image with exact re-projection **H**~orig~ = **T**(+**off**~src~)**H**~crop~**T**(−**off**~tgt~); (ii) **zero-edit correspondence masking** discarding matches inside detected strips before MAGSAC++; (iii) **matched-noise fill** replacing removed rows with independent blurred Gaussian noise matched to adjacent interior statistics across a ≤ 6 px cosine seam to preserve aspect ratio; and (iv) **blind bottom cropping** removing fixed 15%, 18%, or 20% bottom strips unconditionally.

**Table 3.** Algorithmic parameters for banner detectors and remediation baselines.

| Method | Borders scanned | Key thresholds and termination rules | Margin / cap |
|---|---|---|---|
| Vendor metadata parser | Header / sidecar | FEI 34682/34683 (orientation guard), Zeiss 34118, TESCAN 50431, JEOL/Hitachi .txt | Exact tag height |
| Capped pixel-band | 4 edges + 30% corners | 32-bin modal band, flatness ≥ 0.50, anchor ≥ 0.90, ≥ 20 glyphs (±40% height, ≤ 2 lines) | +4 px / 14% H |
| Adaptive pixel-band | Top and bottom | Outer flatness ≥ 0.72, row flatness ≥ 0.45 (gap ≤ 5), \|*I* − *I*~bg~\| ≥ 64 (≥ 0.5%), \|Δ~*x*~*I*\| ≥ 48 (≥ 0.3%), interior flatness < 0.55 | +4 px / 24% H |
| Standalone RapidOCR | Outer 22% top/bottom | PP-OCRv4 ONNX (640 px width), conf ≥ 0.60, ≥ 2 alnum; ≥ 2 boxes or ≥ 1 unit regex match | +max(12 px, 1.8% H) / 25% H |
| Tiled OCR-hybrid | Outer 22% top/bottom | 640 px OCR + conditional ≤ 1,280 px tiles (15% overlap, 800 px cap) if max(*H*, *W*) > 2,400 px; inward opaque-band refinement (flatness ≥ 0.45, gap ≤ 5) or OCR fallback | +4 px refined (or OCR margin) / 25% H |
| Matched-noise fill | Detected top/bottom | Adjacent-*k* mean/SD (≥ 0.015), 3 × 3 (*σ* = 0.8) Gaussian noise, ≤ 6 px cosine seam | Exact *W × H* preserved |

### 2.4 Lock Endpoints, Quality-Control Scores, and Statistical Analysis

Lock endpoints were defined independently of border QC gates. With **H**~frame~ mapping target to source borders, a **frame lock** flags an inaccurate (*ε* > 20 px) or disjoint fit within 20 source pixels of **H**~frame~ across a 5 × 5 grid when ground truth lies > 40 px away (bare **H**~frame~ met 20 px on 2/187 AmalgaMatch and 0/58 external pairs). A **banner-mask lock (BML)** flags any inaccurate fit with ≥ 50% of MAGSAC++ inliers inside ground-truth banner masks on both images (*f*~inl,gtbar~ ≥ 0.50), applied uniformly across real and synthetic cohorts. **Union locks** denote Frame ∪ BML. On the 19 unlandmarked overlapping pairs, runs with *f*~inl,gtbar~ ≥ 0.50 are reported as **banner-dominated fits** and stationary interior fits (*f*~inl,gtbar~ < 0.50, frame error ≤ 20 px) in a separate near-identity column.

Table 4 lists all post-remediation QC scores (higher denotes better alignment). Mutual information (MI) [57] and normalized gradient fields (NGF) [58] followed CLAHE [59] over overlapping pixels; inlier collinearity flagged covariance eigenvalue ratio *λ*~min~ / *λ*~max~ < 0.04; physical-scale checking flagged |log~2~(*s* / *s*~gt~)| > 0.25 where calibrated headers existed.

**Table 4.** Post-remediation quality-control scores (higher values indicate better alignment).

| Symbol | Definition | GPU passes | Extra compute |
|---|---|---|---|
| *S*~inl~ | Retained-inlier fraction *n*~inl~ / *n*~matches~ [2] | 1× | None |
| *n*~inl~ | Count of MAGSAC++ geometric inliers | 1× | None |
| ΣConf | Sum of matcher certainty across MAGSAC++ inliers | 1× | None |
| *R*~res~, *R*~res,DoF~ | Negated mean inlier residual (px) and DoF-weighted by *n*~inl~ / max(*n*~inl~ − 4, 1) | 1× | None |
| MI, NGF | Post-warp CLAHE mutual information [57] and normalized gradient fields [58] | 1× | CPU warp |
| *C*~cyc~ | Negated mean round-trip error ‖**H**~st~(**H**~ts~(*p*)) − *p*‖~2~ / target diagonal | 2× | ≈ 2× GPU |
| *E*~7°~, *E*~90%~ | Negated diagonal discrepancy under +7° rotation or 90% crop | 2× | ≈ 2× GPU |
| *G*~8×8~ | Symmetric max fraction of occupied 8 × 8 grid cells | 1× | None |
| 2-stage | Reject if *f*~border,12~ > 0.50 (assign −∞); else score by *n*~inl~ | 1× | None |
| *S*~g~ | Multiplicative normalized score *S*~inl~ × √(*A*~hull~) × (1 − *f*~border,12~) | 1× | None |
| *n*~inl,*g*~ | Multiplicative count-aware score *n*~inl~ × √(*G*~8×8~) × (1 − *f*~border,12~) | 1× | None |
| *f*~b~ + *n*~inl,*g*~ | Reject if *f*~border,12~ > 0.50; else score by *n*~inl,*g*~ | 1× | None |

*Note:* *A*~hull~ is target convex-hull area fraction; *f*~border,*w*~ is the max over four edges of the inlier fraction with both endpoints in the outer *w*% strip.

**Statistical analysis.** Pre-specified endpoints (Table S1b) were Velox remediation, six-matcher lock removal, *S*~g~, cross-group Learn-Then-Test (LTT) transfer [60, 61] at *α* = 0.10, and holdout banner detection; tiled OCR-hybrid, adaptive pixel-band, blind 18%–20% crops, post-remediation score contrasts, held-out 5%-FPR operating points, and cluster-disjoint calibration are **exploratory**. Discrimination used AUROC [62] and risk–coverage curves [63]. Intervals used 3,000-replicate cluster-block bootstrap [64] (jointly with five dense seeds where applicable), using exact cluster-level Clopper–Pearson 95% CIs whenever fewer than 8 clusters were accepted or precision hit 0% or 100%. Two-stage versus *n*~inl~ contrasts report numerical 95% CIs and gate activations rather than bare equivalence labels [65]. Held-out AmalgaMatch screening calibrated Youden [66] and 5%-FPR cutoffs on 10 training subclasses (121 pairs, 50 Velox) and tested on 9 disjoint subclasses (66 pairs, 16 Velox; zero shared paths); synthetic 40 × 5 screening used the 93 AmalgaMatch pairs from the 7 subclasses disjoint from all 20 synthetic scenes. Cluster-disjoint calibration selected the lowest threshold meeting precision ≥ *P*~target~ and abstained otherwise.

---

## 3. Results

### 3.1 Commercial Data Bars Induce Matching Locks Across Neural and Classical Matchers

Shared commercial data bars captured every neural and classical matcher whenever interior contrast weakened or fields did not overlap. On the raw STEM target of Figure 1a, all 1,857 MA-RoMa inliers landed on the 144 px (6.6% height) Velox bar (*ε* = 186.1 px), whereas cropping and matched-noise fill restored interior alignment (*ε* = 14.1 and 9.7 px; Fig. 1b–c). Appending a 6.6% synthetic Velox bar to bar-free CoNi SEM shifted all 209 MINIMA-SP+LG inliers onto text glyphs (*ε* = 101.2 px), which cropping reversed (*ε* = 5.7 px; Fig. 1d–f).

**Figure 1.** Representative matching locks and remediation on real STEM and synthetic SEM pairs. **Row 1 (MoTaTiZrHf STEM, MA-RoMa, 2,048 × 2,192 px, scale bar 500 nm [1, 3]):** **(a)** Raw target with all 1,857 inliers inside the 144 px (6.6%) Velox bar (*ε* = 186.1 px; 280-pt subsample; magnified strip shows an independent 200-pt subsample across the 2,048 × 144 px bar); **(b)** automated crop (*ε* = 14.1 px); **(c)** matched-noise fill (*ε* = 9.7 px; dashed orange boundary). **Row 2 (CoNi SEM, MINIMA-SP+LG, 1,536 × 1,024 px, scale bar 300 µm; all inliers plotted):** **(d)** Bar-free (*ε* = 7.1 px); **(e)** synthetic 6.6% Velox bar pulls all 209 inliers (*ε* = 101.2 px); **(f)** automated crop (*ε* = 5.7 px).

Across the 67 real AmalgaMatch overlay pairs (66 Velox STEM + 1 shared-corner C103; Fig. 2a; Table S2a), raw bars induced 46–65 locks on sparse/semi-dense matchers and five-seed means of 7.2–28.8 on dense matchers. Classical SIFT and AKAZE frame-locked on all 66/66 raw Velox pairs and dropped to 0/187 frame locks after cropping while solving only 4 and 2 cropped AmalgaMatch pairs (Table S5b; three bar-free SIFT failures with 3–9 matches also triggered *f*~border,12~ > 0.50).

Multi-vendor locks depended on overlap status and architecture (Table 5; per-matcher breakdown in Table S3c). On the 19 overlapping pairs, banners dominated 15/114 runs (13.2%), exclusively on sparse/semi-dense matchers (6/19 MINIMA-SP+LG, 6/19 MA-ELoFTR, 3/19 MINIMA-LoFTR vs. 0/57 dense); interior CLAHE-ECC showed > 20 px drift on 12/19 pairs, including 48.0 px drift on FEI C~3~S pair 3 (interior NCC 0.165 to 0.821) where MINIMA-SP+LG and MA-ELoFTR locked onto the stationary 70 px bar. On the 24 non-overlapping negative controls, all six matchers locked heavily (96/144 union locks: 20–21/24 sparse/semi-dense, 9–13/24 dense, 18/18 on 17% TESCAN Vega). On Contrast-GT 35, raw banners caused 62/210 union locks (27/175 across the five active matchers; 69.0% accuracy). On the 40-pair synthetic controls (Fig. 2b), blank and independent-texture strips gave 0/240 frame locks, shared texture gave 92 union locks, and the five synthetic vendor styles caused 92–156 union locks of 240 runs each (641/1,200 total: 628 BML, 299 frame). Asymmetric mismatched and single-sided controls produced 0/200 frame locks and 3/200 outer-12% triggers (Table S3b); this result confirms that matching locks primarily threaten same-instrument dual-banner acquisitions.

**Figure 2.** Real Velox and synthetic multi-vendor locks and five-seed dense remediation. **(a)** Locks on 67 real AmalgaMatch overlay pairs across six matchers (five-seed dense mean ± SD; 0/0/0 denotes zero locks for masking, cropping, and fill). **(b)** Frame and exact-mask union locks across synthetic 40-pair styles (240 runs per style). **(c)** Five-seed paired dense remediation on 24 pairs × 4 vendors (mean ± SD accurate runs of 96; mean union locks in parentheses).

**Table 5.** Merged phenomenon and end-to-end remediation across six neural matchers, reporting retained area, near-identity interior fits, exact-mask locks, accuracy, and cluster-bootstrap paired differences versus tiled OCR-hybrid.

| Cohort and remediation | Runs | Ret. area | Near-ID int. | Frame locks | Banner-mask locks | Union locks | Accurate (≤ 20 px) | Paired Δ vs. tiled OCR-hybrid [95% CI]^a^ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Real 3-vendor overlapping (19 pairs)^b^** | | | | | | | | |
| Raw (unmodified) | 114 | 100.0% | 13 | — | 15 | 15 | N/A | — |
| OCR-hybrid crop | 114 | 92.3% | 12 | — | 0 | 0 | N/A | — |
| Standalone OCR crop | 114 | 91.6% | 17 | — | 0 | 0 | N/A | — |
| Blind bottom-15% crop | 114 | 85.0% | 18 | — | 0 | 0 | N/A | — |
| **Real 4-vendor non-overlapping (24 pairs)** | | | | | | | | |
| Raw (unmodified) | 144 | 100.0% | — | 88 | 93 | 96 | N/A | — |
| Tiled OCR-hybrid | 144 | 90.1% | — | 2 | 0 | 2 | N/A | — |
| Standalone OCR | 144 | 89.5% | — | 2 | 0 | 2 | N/A | — |
| Adaptive pixel-band (24%) | 144 | 90.3% | — | 3 | 0 | 3 | N/A | — |
| Blind bottom-15% | 144 | 85.0% | — | 1 | 5 | 5 | N/A | — |
| Blind bottom-18% | 144 | 82.0% | — | 0 | 0 | 0 | N/A | — |
| Blind bottom-20% | 144 | 80.0% | — | 0 | 0 | 0 | N/A | — |
| **Contrast-perturbed 5-vendor GT (35 pairs)^c^** | | | | | | | | |
| Raw (unmodified) | 210 | 100.0% | — | 59 | 62 | 62 | 145/210 (69.0%) | +12.4 pp [+6.7, +18.6] |
| Tiled OCR-hybrid | 210 | 88.5% | — | 0 | 0 | 0 | 171/210 (81.4%) | Reference |
| Standalone OCR | 210 | 88.1% | — | 0 | 0 | 0 | 168/210 (80.0%) | +1.4 pp [−1.4, +4.3] |
| Adaptive pixel-band (24%) | 210 | 88.5% | — | 0 | 0 | 0 | 171/210 (81.4%) | +0.0 pp [0.0, 0.0] |
| Blind bottom-15% | 210 | 85.0% | — | 0 | 0 | 0 | 168/210 (80.0%) | +1.4 pp [−1.4, +3.8] |
| Blind bottom-18% | 210 | 82.0% | — | 0 | 0 | 0 | 167/210 (79.5%) | +1.9 pp [−0.9, +5.2] |
| Blind bottom-20% | 210 | 80.0% | — | 0 | 0 | 0 | 165/210 (78.6%) | +2.9 pp [−0.5, +6.2] |
| **AmalgaMatch-187 (automated, all 187 pairs)^c^** | | | | | | | | |
| Tiled OCR-hybrid | 1,122 | 97.4% | — | 0 | 0 | 0 | 209/1,122 (18.6%) | Reference |
| Standalone OCR | 1,122 | 96.9% | — | 0 | 0 | 0 | 205/1,122 (18.3%) | +0.4 pp [0.0, +1.2] |
| Adaptive pixel-band (24%) | 1,122 | 97.0% | — | 0 | 0 | 0 | 198/1,122 (17.6%) | +1.0 pp [0.0, +2.8] |
| Blind bottom-15% | 1,122 | 85.0% | — | 1 | 0 | 1 | 193/1,122 (17.2%) | +1.4 pp [−0.1, +2.8] |
| Blind bottom-18% | 1,122 | 82.0% | — | 0 | 0 | 0 | 189/1,122 (16.8%) | +1.8 pp [+0.1, +3.4] |
| Blind bottom-20% | 1,122 | 80.0% | — | 0 | 0 | 0 | 194/1,122 (17.3%) | +1.3 pp [−0.2, +3.0] |
| **Synthetic 40 × 5 vendors (exact GT mask)^c^** | | | | | | | | |
| Raw (unmodified) | 1,200 | 100.0% | — | 299 | 628 | 641 | 294/1,200 (24.5%) | +6.2 pp [+2.6, +10.2] |
| Untiled OCR-hybrid (640 px) | 1,200 | 92.2% | — | 20 | 69 | 70 | 340/1,200 (28.3%) | +2.3 pp [0.0, +5.4] |
| Tiled OCR-hybrid | 1,200 | 91.4% | — | 1 | 0 | 1 | 368/1,200 (30.7%) | Reference |
| Standalone OCR | 1,200 | 92.3% | — | 22 | 70 | 71 | 340/1,200 (28.3%) | +2.3 pp [−0.2, +5.4] |
| Adaptive pixel-band (24%) | 1,200 | 93.6% | — | 19 | 24 | 29 | 377/1,200 (31.4%) | −0.8 pp [−2.1, +0.8] |
| Blind bottom-15% | 1,200 | 85.0% | — | 0 | 0 | 0 | 366/1,200 (30.5%) | +0.2 pp [−1.9, +2.5] |
| Blind bottom-18% | 1,200 | 82.0% | — | 2 | 0 | 2 | 366/1,200 (30.5%) | +0.2 pp [−1.8, +2.2] |
| Blind bottom-20% | 1,200 | 80.0% | — | 4 | 0 | 4 | 362/1,200 (30.2%) | +0.5 pp [−1.5, +2.6] |

*Note:* ^a^Paired Δ = Tiled OCR-hybrid minus comparator (pair-cluster 95% CIs on Contrast-GT and Synthetic; 19-subclass CIs on AmalgaMatch). ^b^Overlapping runs report banner-mask locks only; all 15 raw BMLs came from sparse/semi-dense matchers (0/57 dense). ^c^Five-active-matcher sensitivity totals: Contrast-GT raw 145/175 (82.9%, 27 locks) vs. tiled 164/175 (93.7%, 0 locks); AmalgaMatch tiled 203/935 (21.7%, 0 locks); Synthetic raw 289/1,000 (28.9%, 462 locks) vs. tiled 363/1,000 (36.3%, 0 BML, 1 frame lock).

### 3.2 Vendor File Headers Miss Commercial Overlays That Tiled OCR-Hybrid Detects With Zero False Positives

File-header parsing failed across major ecosystems on the 498-micrograph benchmark (Table 6; Fig. 3a–b). Metadata tags caught intact FEI SEM TIFFs (31/31) and JEOL .txt sidecars (13/13), fell to 20/29 on edited Velox STEM TIFFs, and missed all 92 raw Zeiss SmartSEM TIFFs (which overwrite bottom raster rows), all 5 stripped TESCAN Vega TIFFs, and all 15 PNG/BMP banners.

Pixel-only detectors exhibited a sharp sensitivity–specificity tradeoff (Table 6). The capped 14% detector clipped all 5 TESCAN Vega 17% bars, missed 38/38 transparent overlays (Band recall), and yielded 3 Band (7 Any) false positives on bar-free controls. When the height cap was raised to 24% in the adaptive pixel-band detector, opaque recall reached 186/186 (1.0 px median error) without clipping, yet transparent recall remained 0/38 and bar-free false positives jumped to 22/259 (8.5%) on dark mounting resin (0/31 on holdout).

Unlike pixel-band rules, tiled OCR-hybrid achieved 186/186 (100.0%) opaque recall (1.0 px median raw error vs. 13.0 px for standalone OCR; Fig. 3a), 34/38 (89.5%) transparent recall, 14/14 corner-box recall, 1/1 on the discovered Ti~3~AlC~2~ scale bar, and 0/259 (0.00%) bar-free false positives (0/101 on micrographs > 2,400 px). On the 232 locked-holdout files alone, tiled OCR-hybrid located 157/157 opaque banners (max error 8.0 px), 34/38 transparent overlays, and 6/6 corner boxes with 0/31 bar-free false positives. Across 20 wide panoramas (4,096–11,165 px), edge tiling detected 100/100 injected five-vendor banners at 1.0 px median error with 0/20 bar-free false positives. Median Linux CPU latency per image pair was 1.5–1.6 s on standard vendor pairs (2.6 s median, 5.2 s P90 on AmalgaMatch where wide bar-free frames trigger tiling) for tiled OCR-hybrid versus 1.5–6.6 ms for adaptive pixel-band and 1.3–1.6 s for standalone OCR.

**Table 6.** Banner detection benchmark across 498 unique micrographs partitioned by overlay type (266 development and 232 locked holdout; 449 materials, 44 biological, and 5 geological files).

| File cohort | Files (TIFF / Other) | Vendor headers | Capped band (14%): Band | Capped band (14%): Any | Adaptive band (24%) | Standalone OCR | Tiled OCR-hybrid (Ref. / FB) | Tiled err med / max (px) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FEI/Thermo SEM TIFFs (tag 34682) | 31 (31 / 0) | 31/31 | 31/31 | 31/31 | 31/31 | 31/31 | 31/31 (31 / 0) | 5.0 / 6.0 |
| FEI/Thermo Velox STEM TIFFs (tag 34683) | 29 (29 / 0) | 20/29 | 29/29 | 29/29 | 29/29 | 29/29 | 29/29 (29 / 0) | 6.0 / 6.0 |
| JEOL JSM Cathode TIFFs + .txt sidecar | 13 (13 / 0) | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 | 13/13 (13 / 0) | 0.0 / 6.0 |
| Zeiss SmartSEM TIFFs (tag 34118, overwrite) | 92 (92 / 0) | 0/92 | 92/92 | 92/92 | 92/92 | 92/92 | 92/92 (92 / 0) | 1.0 / 6.0 |
| TESCAN Vega TIFFs (IrfanView-stripped) | 5 (5 / 0) | 0/5 | 5/5 (5 clipped) | 5/5 | 5/5 | 5/5 | 5/5 (5 / 0) | 2.0 / 8.0 |
| Hitachi solid TIFF (no vendor tag) | 1 (1 / 0) | 0/1 | 0/1 | 1/1 | 1/1 | 1/1 | 1/1 (1 / 0) | 8.0 / 8.0 |
| Non-TIFF opaque banners (PNG/BMP) | 15 (0 / 15) | 0/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 (15 / 0) | 0.0 / 6.0 |
| Transparent overlays (JEOL and Hitachi) | 38 (25 / 13) | 0/38 | 0/38 | 20/38 | 0/38 | 34/38 | 34/38 (1 / 33) | — |
| Overlaid corner scale-bar boxes (Holdout and C103) | 14 (8 / 6) | 3/14 | 3/14 | 14/14 | 3/14 | 14/14 | 14/14 (7 / 7) | — |
| Discovered undocumented scale bar (WBDF2-1-10_Ti3AlC2.tif)^a^ | 1 (1 / 0) | 0/1 | 0/1 | 0/1 | 0/1 | 1/1 | 1/1 (0 / 1) | — |
| Bar-free controls (AM, Ext-58, Holdout, 1 clean C103)^b^ | 259 (124 / 135) | 0/259 | 3/259 | 7/259 | 22/259 | 0/259 | 0/259 (0 / 0) | — |

*Note:* Rows sum to 498 files. Ref. / FB denotes band-refined vs. OCR-fallback cuts. ^a^Audit-discovered label error excluded from bar-free FPR. ^b^Locked-holdout bar-free FPR is 0/31 for every detector.

**Figure 3.** Five-vendor banner detection and end-to-end remediation across six neural matchers. **(a)** Real vendor strips comparing capped 14% pixel-band (dashed orange) and tiled OCR-hybrid (solid blue) cuts. **(b)** True band recall and bar-free FPR across 498 micrographs. **(c)** Lock removal across real and synthetic multi-vendor cohorts. **(d)** Accuracy (≤ 20 px) comparing raw inputs, tiled OCR-hybrid, adaptive pixel-band, and blind bottom-18% and bottom-20% crops.

### 3.3 End-to-End Remediation Comparisons Across Detector and Blind-Crop Baselines

Conditional edge tiling resolved the wide-panorama failure mode while exposing a clear area-preservation versus fixed-crop tradeoff (Table 5; Fig. 3c–d). On Synthetic 40 × 5, untiled 640-px OCR-hybrid left 70/1,200 union locks (69 BML), concentrated on the 5 wide AF9628 panoramas (69/150 locks). Tiled OCR-hybrid eliminated all 69 AF9628 locks (0/150 locks; AF9628 accuracy 42.0% to 60.7%) and cut full-suite locks from 641/1,200 (raw) to 0/1,200 BML and 1/1,200 union lock (a single 23.2 px near-identity interior fit on Ti-6Al-4V with 0.0% banner inliers), lifting accuracy from 24.5% to 30.7% (+6.2 pp [+2.6, +10.2] over raw). Adaptive 24% pixel-band still left 29/1,200 synthetic locks (24 BML), whereas blind bottom-18% and bottom-20% eliminated every opaque-banner lock plus the 2/144 faint transparent JEOL locks missed by OCR on the non-overlapping controls and the 5/144 TESCAN Vega locks missed by blind bottom-15%.

Paired accuracy intervals clarify where tiled OCR-hybrid outperforms fixed crops and where methods overlap (Table 5). On AmalgaMatch-187, tiled OCR-hybrid left all 114 bar-free pairs uncropped (97.4% retained area vs. 82.0% and 80.0% for blind-18% and blind-20%) and beat blind bottom-18% across six matchers (+1.8 pp, 19-subclass 95% CI [+0.1, +3.4]; five-seed dense means also favored tiled OCR-hybrid by +1.5 to +3.4 pp, with individual dense CIs including zero). On Contrast-GT 35 (+1.9 pp [−0.9, +5.2] vs. blind-18%; +2.9 pp [−0.5, +6.2] vs. blind-20%) and Synthetic 40 × 5 (+0.2 pp [−1.8, +2.2] and +0.5 pp [−1.5, +2.6]; non-AF9628 subset +0.7 pp [−1.1, +2.8]), all paired CIs versus blind-18%, blind-20%, and adaptive pixel-band included zero. Calibrating 5%-FPR cutoffs on the 93 AmalgaMatch pairs from the 7 subclasses disjoint from all 20 synthetic scenes (Fig. 4c), the five active matchers reached 88.4% screened precision (205/232 accurate, pair-cluster 95% CI [75.6, 96.0%], 56.5% recall, 0 lock false acceptances; all six 88.6%) under tiled OCR-hybrid versus 85.8% ([71.4, 95.0%], 55.6% recall) under blind-18% and 86.4% under blind-20%.

Failure audits explain every edge case: the 2/144 residual non-overlapping OCR-hybrid locks were faint transparent JEOL pairs (pairs 2 and 3) below OCR confidence; stationary FEI cement frames (drift 1.4–6.8 px) drove near-identity increases under blind-15%; floating interior bars with corner logos left 27/31 frame locks under text-only OCR masking (Section S6); and on Velox-67 (Fig. 2a; Table S2a), correspondence masking left 11 MA-ELoFTR and 2 MINIMA-LoFTR locks via cross-attention, whereas cropping and noise fill left 0 locks on five matchers (1 on MINIMA-LoFTR) within −3.0 to +1.5 pp across five dense seeds (Fig. 2c; Table S3a, all CIs including zero).

### 3.4 Post-Remediation Screening Simplifies to Inlier Count While Dense Failures Inflate Inliers

After banner removal, outer-border gating almost never fires on interior-textured micrographs, so plain *n*~inl~ matches two-stage screening across every evaluable matcher (Table 7; Fig. 4a–b). Across five-seed AmalgaMatch-187 runs, *f*~border,12~ > 0.50 fired on 0/761 accurate fits and 116/3,366 failures (3.4%); on External-58, it fired on 0/821 accurate fits and 1/1,044 total runs. Paired ΔAUROC therefore stayed within +0.000 to +0.002 (excluding the 31 non-planar AmalgaMatch pairs shifted dense AUROCs by −0.023 to −0.027 without changing rankings). On the 24 bar-free edge-localized controls (118/144 accurate; Fig. S1b), tiled OCR-hybrid had 0/144 false triggers whereas *f*~border,12~ > 0.50 rejected 82/118 accurate fits (69.5%, 23/24 pairs), *f*~border,18~ rejected 89/118 (75.4%), and collinearity (< 0.04) rejected 48/118 (40.7%).

**Table 7.** Post-remediation screening AUROC across all six matchers (five-seed dense means and seed × cluster 95% CIs; *τ* = 5.5 px, adapted GRIC), paired ΔAUROC versus *n*~inl~, and border-gate activations.

| Matcher (seeds) | Accurate (mean) | *n*~inl~ [95% CI] | 2-Stage [95% CI] | *S*~g~ | *n*~inl,*g*~ | Δ(2-Stage − *n*~inl~) [95% CI] | Gate active (total / acc.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **AmalgaMatch-187 (remediated)** | | | | | | | |
| MINIMA-SP+LG (1) | 29.0/187 | 0.990 [0.964–1.000] | 0.990 [0.964–1.000] | 0.969 | 0.991 | +0.000 [0.000, +0.000] | 1/187 (0/29) |
| MA-ELoFTR (1)^a^ | 5.0/187 | 0.988 [0.929–1.000] | 0.989 [0.940–1.000] | 0.940 | 0.988 | +0.001 [0.000, +0.011] | 7/187 (0/5) |
| MINIMA-LoFTR (1) | 35.0/187 | 0.940 [0.816–0.998] | 0.942 [0.821–0.998] | 0.916 | 0.947 | +0.002 [0.000, +0.007] | 10/187 (0/35) |
| MA-RoMa (5) | 55.4/187 | 0.894 [0.738–0.986] | 0.894 [0.738–0.986] | 0.898 | 0.899 | +0.000 [0.000, +0.001] | 28/935 (0/277) |
| RoMa v2 (5) | 23.4/187 | 0.958 [0.919–0.994] | 0.958 [0.919–0.994] | 0.961 | 0.959 | +0.000 [0.000, +0.000] | 37/935 (0/117) |
| MINIMA-RoMa (5) | 59.6/187 | 0.913 [0.761–0.995] | 0.913 [0.761–0.995] | 0.914 | 0.912 | +0.000 [0.000, +0.000] | 33/935 (0/298) |
| **External-58 (4 labs)** | | | | | | | |
| MINIMA-SP+LG (1) | 46.0/58 | 1.000 [1.000–1.000] | 1.000 [1.000–1.000] | 0.987 | 1.000 | +0.000 [0.000, +0.000] | 0/58 (0/46) |
| MA-ELoFTR (1)^a^ | 12.0/58 | 0.982 [0.946–1.000] | 0.982 [0.946–1.000] | 0.949 | 0.984 | +0.000 [0.000, +0.000] | 0/58 (0/12) |
| MINIMA-LoFTR (1) | 46.0/58 | 0.996 [0.981–1.000] | 0.996 [0.981–1.000] | 1.000 | 0.998 | +0.000 [0.000, +0.000] | 1/58 (0/46) |
| MA-RoMa (5) | 49.6/58 | 0.989 [0.966–1.000] | 0.989 [0.966–1.000] | 0.988 | 0.988 | +0.000 [0.000, +0.000] | 0/290 (0/248) |
| RoMa v2 (5) | 45.8/58 | 0.999 [0.991–1.000] | 0.999 [0.991–1.000] | 1.000 | 1.000 | +0.000 [0.000, +0.000] | 0/290 (0/229) |
| MINIMA-RoMa (5) | 48.0/58 | 0.978 [0.930–1.000] | 0.978 [0.930–1.000] | 0.974 | 0.977 | +0.000 [0.000, +0.000] | 0/290 (0/240) |
| **CrossModal-17 (3 labs)** | | | | | | | |
| MINIMA-SP+LG (1) | 6.0/17 | 1.000 [1.000–1.000] | 1.000 [1.000–1.000] | 0.894 | 1.000 | +0.000 [0.000, +0.000] | 0/17 (0/6) |
| MA-ELoFTR (1)^a^ | 0.0/17 | — | — | — | — | — | 0/17 (0/0) |
| MINIMA-LoFTR (1) | 5.0/17 | 1.000 [1.000–1.000] | 1.000 [1.000–1.000] | 1.000 | 1.000 | +0.000 [0.000, +0.000] | 0/17 (0/5) |
| MA-RoMa (5) | 11.0/17 | 0.973 [0.885–1.000] | 0.973 [0.885–1.000] | 0.997 | 0.997 | +0.000 [0.000, +0.000] | 0/85 (0/55) |
| RoMa v2 (5) | 4.8/17 | 0.987 [0.911–1.000] | 0.987 [0.911–1.000] | 0.997 | 0.997 | +0.000 [0.000, +0.000] | 0/85 (0/24) |
| MINIMA-RoMa (5) | 9.0/17 | 0.939 [0.796–1.000] | 0.939 [0.796–1.000] | 0.931 | 0.942 | +0.000 [0.000, +0.000] | 0/85 (0/45) |

*Note:* ^a^Failed scale-gap configuration (0/17 on CrossModal-17). *f*~b~ + *n*~inl,*g*~ matched *n*~inl,*g*~ within 0.000 across all rows.

Among secondary comparators (Fig. 4a; Table S5a), *n*~inl~ beat *S*~inl~ by +0.129 to +0.153 AUROC on sparse/semi-dense matchers, ΣConf reached 0.837–0.990, DoF-normalized *R*~res,DoF~ improved over *R*~res~ (0.288–0.661 vs. 0.108–0.648) yet still trailed *n*~inl~ by 0.23–0.68, two-pass checks and CLAHE MI/NGF failed to outperform *n*~inl~, and physical-scale checking missed 66/66 same-magnification Velox pairs (Table S5b). Multi-matcher selection by raw *S*~g~ lifted AmalgaMatch 20 px yield from 57/187 to 65/187 (Table S7b).

**Figure 4.** Post-remediation screening AUROC and held-out per-matcher operating points. **(a)** AmalgaMatch-187 AUROC across six matchers and 12 scores (orange boxes mark row maxima; *n* = 187). **(b)** Five-seed paired ΔAUROC of two-stage screening minus comparators across the five active matchers (*n* = 187). **(c)** Held-out AmalgaMatch precision (cluster 95% CIs, five-seed dense; *n* = 66 in 9 subclasses) and recall alongside 7-subclass-disjoint 40 × 5 screening (*n* = 1,000 runs across the five active matchers).

Held-out screening on the 9 AmalgaMatch test subclasses exposed a sharp precision–yield split (Table 8; Fig. 4c). At 5% calibration FPR, sparse MINIMA-SP+LG retained 20.0/21.0 (95.2%) positives at 90.9% precision and semi-dense MINIMA-LoFTR retained 22.0/26.0 (84.6%) at 100.0% precision, whereas dense MA-RoMa and MINIMA-RoMa retained only 11.2/32.6 (34.4%) and 14.6/34.0 (42.9%) at 91.8% and 100.0% precision (Linux A10G medians 0.16–0.35 s sparse/semi-dense vs. 1.01–1.50 s dense). Pre-specified cross-group LTT at *α* = 0.10 and 20 px failed across all six matchers (Fig. S2a; Table S7a): five abstained below the *n* ≥ 29 Clopper–Pearson floor (prefixes 1–25), while MINIMA-RoMa cleared *n* ≥ 29 only holding out DislocationCharacterization (*S*~g~ ≥ 0.240, 31/31) and suffered 46.2% error (12/26) on held-out STEM failures reaching *S*~g~ = 0.843. Out-of-sample decoupled thresholds (*τ*~fit~ = 0.3% diagonal, *τ*~QC~ = 2 matcher px; Table S4b) replicated this gap: MINIMA-SP+LG and MINIMA-LoFTR retained 16/24 and 16/30 positives at 100% precision, whereas dense models abstained because bar-free failures exceeded 8,000 inliers.

**Table 8.** Per-matcher held-out AmalgaMatch operating points (five-seed propagated on dense matchers, 9 test subclasses at 5% calibration FPR), External-58 transfer, continuous errors, and Linux GPU runtime.

| Matcher (seeds) | AM test prec. [cluster 95% CI]^a^ | AM cov. (±SD) / ret. pos. | AM acc. subcl. | AM ach. FPR | Ext-58 prec. [cluster 95% CI] | Ext-58 med. / P90 err. (µm) | GPU med. (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| MINIMA-SP+LG (1) | 90.9% [81.8–100.0%] | 33.3% / 20.0/21.0 | 4.0/9 | 4.4% | 100.0% [80.5–100.0%] | 0.97 / 2.16 | 0.16 |
| MA-ELoFTR (1)^b^ | 57.1% [0.0–66.7%] | 10.6% / 4.0/4.0 | 3.0/9 | 4.8% | 68.8% [41.3–89.0%] | 4.65 / 17.52 | 0.34 |
| MINIMA-LoFTR (1) | 100.0% [47.8–100.0%] | 33.3% / 22.0/26.0 | 5.0/9 | 0.0% | 100.0% [78.2–100.0%] | 0.86 / 2.72 | 0.35 |
| MA-RoMa (5) | 91.8% [42.1–99.6%] | 18.5% ± 1.7% / 11.2/32.6 | 6.6/9 | 3.0% | 98.0% [93.0–100.0%] | 0.71 / 2.28 | 1.26 |
| RoMa v2 (5) | 100.0% [29.2–100.0%] | 14.2% ± 0.8% / 9.4/12.0 | 3.0/9 | 0.0% | 100.0% [76.8–100.0%] | 0.67 / 1.60 | 1.50 |
| MINIMA-RoMa (5) | 100.0% [47.8–100.0%] | 22.1% ± 0.8% / 14.6/34.0 | 5.0/9 | 0.0% | 95.7% [88.4–100.0%] | 0.64 / 1.47 | 1.01 |

*Note:* ^a^Cluster-level 95% CIs (exact Clopper–Pearson when accepted clusters < 8 or boundary precision). ^b^Failed scale-gap configuration. GPU medians measure forward pass plus MAGSAC++ on Linux NVIDIA A10G.

### 3.5 Microstructural Grain-ID Tolerances, Non-Planar Distortion, and Cluster-Disjoint Calibration

ASTM E2627 segmentation collapsed all three EBSD alloys onto a single master curve of *ε* / *d*~50,area~ (Fig. 5a), with area-weighted median grain diameters *d*~50,area~ of 9.08 µm for Zr-4 (2,366 grains; uncleaned number-weighted median 0.58 µm), 11.17 µm for IN718 (9,095 grains), and 17.98 µm for IN625 (4,822 grains). Retaining ≥ 80% grain-ID accuracy required *ε* ≤ 0.05–0.10 × *d*~50,area~ (79.6% Zr-4 at 0.5 µm; 82.7% IN718 and 86.9% IN625 at 1.0 µm; anisotropy ±2%–4%), whereas 1.0% diagonal retention fell to 45.2% on Zr-4 (3.31 µm), 8.4% on IN625 (19.8 µm), and 1.3% on IN718 (19.8 µm). Multi-scale ECC converged 12/12 times to 0.91 px median error on intra-modal NIST BSE from ≤ 1.0% diagonal offsets (0/12 from 150 px) but 0/8 on cross-modal EBSD–DIC, establishing 1% diagonal as an intra-modal refinement basin only.

Four-laboratory LOO analysis separated planar fidelity (NIST and Manchester 0.00–3.60 px) from non-planar EBSD scan distortion (Table 2; Fig. 5b): NTNU Al–Mn median residual fell 72% from 18.24 px (homography) to 11.83 px (quadratic) and 5.20 px (TPS), while Weimar stayed at 15.77–21.21 px across all models (distortion vs. landmark scatter unresolved without replicate picks).

**Figure 5.** Grain-scale tolerances, distortion residuals, classical versus neural accuracy, and cluster-disjoint calibration. **(a)** ASTM E2627 grain-ID retention versus *ε* / *d*~50,area~ across three alloys (circles mark 1% diagonal; inset shows ECC convergence). **(b)** Median LOO residuals across homography, quadratic warp, and TPS (*n* = 58). **(c)** External-58 1%-diagonal accuracy for SIFT, AKAZE, and six neural matchers (*n* = 58). **(d)** Cluster-disjoint calibration curves contrasting External-58 (27 clusters) and AmalgaMatch-187 (19 subclasses), showing median precision and P10 lower tails.

On External-58 (Fig. 5c; Table 8), SIFT and AKAZE matched active neural matchers on all 41 intra-modal NIST BSE pairs (neural minus classical −5.9 to 0.0 pp, all CIs including zero) but reached only 0/17 and 4/17 on CrossModal-17, where all five active neural matchers beat SIFT (+28.2 to +64.7 pp, all CIs excluding zero) and MA-RoMa (+47.1 pp [+23.5, +73.3]) and MINIMA-RoMa (+35.3 pp [+5.3, +66.7]) beat AKAZE. Active neural median errors (0.64–0.97 µm) sat within NIST's 1.37–1.69 µm manual uncertainty. Modality-stratified CrossModal-17 risk at 50% coverage spanned 0.000 (MA-RoMa) to 0.444 (MINIMA-LoFTR, RoMa v2; Table S6a).

Cluster-disjoint calibration (Fig. 5d; Table S6b) depended strongly on batch yield and heterogeneity. On high-yield External-58 (79%–86% base accuracy), *N* = 15 labeled pairs achieved 94.4%–100.0% median precision (P10 83.8%–97.1%, *P*(≥ 90%) = 73%–100%). On CrossModal-17, *N* = 8 achieved 100% median precision on sparse/semi-dense models (*P*(≥ 85%) = 88%–90%) but 50%–67% P10 on dense models. On low-yield heterogeneous AmalgaMatch-187 (12%–32% base accuracy), small-sample calibration failed: at *N* = 20 pairs, abstention reached 26%–47%, P10 precision fell to 28.6%–52.3%, and *P*(≥ 85%) stayed 4.0%–26.1% (15.6%–43.7% even at *N* = 60).

---

## 4. Discussion

Data-bar matching locks reflect geometric degeneracy rather than an exclusively deep-learning shortcut [9]: SIFT and AKAZE locked on all 66 raw Velox pairs through the same mechanism that captures neural matchers, as identical border text captures MAGSAC++ consensus [10, 14–16] whenever interior contrast weakens or views are disjoint. Asymmetric controls narrow this risk to same-instrument dual-banner series (multi-detector SEM, serial sectioning, in-situ sequences), whereas single-sided or mismatched pairs rarely lock.

Archive hygiene cannot rely on file headers or unverified fixed crops. Avoiding burned-in bars during acquisition [2] cannot fix archived repositories where SmartSEM overwrites raster rows or editors strip TIFF tags. Pure pixel-band rules either clip 17% TESCAN bars (capped 14%) or trigger 8.5% dark-resin false positives (adaptive 24%) while missing transparent overlays. Edge tiling resolves wide-panorama OCR misses at 0/259 bar-free false positives. Blind bottom-18% and bottom-20% crops also clear opaque banners and catch the two faint transparent JEOL controls at zero latency with overlapping multi-vendor accuracy CIs, yet sacrifice 15–17 percentage points more area on mixed archives (lowering six-matcher AmalgaMatch accuracy by 1.8 pp [+0.1, +3.4] at 18%), whereas tiled OCR-hybrid leaves bar-free frames uncropped at 1.5–2.6 s Linux CPU cost per pair.

Once banners are removed, post-remediation screening reduces to an inlier-count threshold, consistent with geometric verification in structure-from-motion [15, 16]. On cleaned interior-textured specimens, the border gate rarely fires (explaining the near-zero ΔAUROC vs. *n*~inl~) while falsely rejecting 69.5% of accurate edge-localized fits; border gating belongs only on uncleaned archives and must stay disabled on coatings, cross-sections, or crack lips.

A central practical finding is the precision–yield tradeoff driven by **dense-failure inlier inflation**. On remediated AmalgaMatch failures (*ε* > 20 px), MA-RoMa reached a median of 584, P90 of 4,229, and max of 9,798 inliers (exceeding its accurate median of 4,103) and MINIMA-RoMa reached 723, 3,195, and 9,712 (accurate median 4,778), versus failure medians of 4 and 13 for MINIMA-SP+LG and MINIMA-LoFTR. Strict 5%-FPR cutoffs above 5,700–8,900 inliers therefore discard roughly two-thirds of accurate dense alignments (Table 8; Table S2b), making sparse or semi-dense matchers (or multi-matcher *S*~g~ selection at 65/187) preferable when conservative automated yield matters most.

Finally, cross-workflow threshold transfer failed because exchangeability breaks across imaging modalities [60, 61], as bar-free STEM failures outscored every SEM/EBSD negative. Small-sample calibration works on high-yield homogeneous batches but fails on low-yield multimodal archives, while tolerances must scale with *d*~50,area~ (≤ 0.05–0.10 × *d*~50,area~ for grain-level EBSD vs. 1% diagonal as an intra-modal ECC basin [56]).

> **Box 1. Practical Workflow for Same-Instrument Correlative Microscopy Archives**
> **Overlay removal.** On same-instrument dual-banner batches, run CPU tiled OCR-hybrid before matching (do not rely on TIFF headers) and crop opaque bands (+4 px) and transparent overlays; matched-noise fill preserves aspect ratio with comparable accuracy on RoMa v2. Single-sided or mismatched cross-instrument pairs rarely require banner cropping.
> **Model selection.** Use 6-DoF affine for normal-incidence STEM/TEM and 8-DoF homography (or adapted GRIC) for 70°-tilted EBSD.
> **Post-remediation screening.** Rank cleaned fits by *n*~inl~ (sparse/semi-dense for higher screened yield) or *S*~inl~ (dense, accounting for failure inlier inflation). Reserve *f*~border,18~ ≤ 0.50 for uncleaned archives only, and disable border gating on coatings, cross-sections, or crack lips.
> **Tolerances and calibration.** Scale tolerances to *d*~50,area~ (≤ 0.05–0.10 × *d*~50,area~ for ≥ 80% EBSD grain-ID retention; ≤ 1% diagonal as an intra-modal ECC basin) and calibrate cutoffs on specimen-disjoint target pairs, adding broader validation or human review on low-yield multimodal batches.

### 4.1 Limitations

The 19 overlapping and 24 non-overlapping real pairs lack manual landmarks, so non-Velox accuracy relies on 35 semi-synthetic contrast-perturbed warps and synthetic suites. Fixing *τ* = 5.5 native pixels under an 832 px cap induces ~3× effective stringency variation across resolutions; our 1,280 px check covers 30 pairs. Floating interior bars with unannotated graphic logos bypassed text-only OCR masking (27/31 locks), requiring visual logo detectors, and the 498-file ground truth relied on a single annotator. Finally, planar homographies leave > 20 px residuals on 31 curved-foil AmalgaMatch pairs and 18.2 px on NTNU EBSD scans; cross-modal EBSD–DIC requires modality-invariant non-rigid refinement beyond this study.

---

## 5. Conclusions

Burned-in commercial data bars induce geometric matching locks across neural and classical matchers in same-instrument electron microscopy workflows, and vendor TIFF headers miss raw Zeiss SmartSEM and re-exported Velox or TESCAN banners. Tiled OCR-hybrid detection locates all 186 opaque banners across five commercial ecosystems with 0/259 bar-free false positives, eliminating wide-panorama text misses while preserving more specimen area than aggressive blind cropping. After overlay removal, single-pass geometric inlier counts suffice for interior-textured workflows without border gating, provided pipelines account for dense-failure inlier inflation, calibrate thresholds on cluster-disjoint target pairs, and scale tolerances to *d*~50,area~.

---

## Declarations

### Funding

This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

### Conflict of Interest

The author declares no competing financial or non-financial interests.

### Ethical Approval

Not applicable; this study analyzes public open-access microscopy archives spanning materials, biological, and geological SEM datasets [3, 17, 27–37, 40–54].

### AI-Use Disclosure

Large language model tools assisted with software scripting, figure formatting, and manuscript drafting and editing under the author's direct supervision. The author conceived the study, designed all experiments, verified all code and numerical outputs against raw evaluation logs, and takes full responsibility for the content of this article.

### Data and Code Availability

All protocols, code (archived pre-inspection core package at GitHub commit ef69de6), pair-level manifests (amalgamatch_187_inventory.csv and the 498-file detector benchmark CSV), per-run evaluation CSVs, and figure scripts are publicly available on GitHub [19] and prepared for permanent Zenodo DOI archival upon acceptance. No third-party micrographs or copyleft source code are redistributed; scripts reconstruct every cohort from public CC BY 4.0 and open-data archives: AmalgaMatch [3], Manchester DefDAP [17, 27–32], Weimar refodat [33], NTNU Al–Mn [34, 35], NIST AM Bench 2022 [36, 37], and 15 open-access Zenodo and Dryad SEM archives [40–54].

---

## References

1. Durmaz AR, Lamb JD, Zaripova K, Vailhe M, Pürstl JT, Schulte J, Ackermann M, Echlin MP, Pollock TM (2026) A correlative microscopy dataset for multimodal data fusion and image matching in materials science. *Scientific Data* 13:1734. https://doi.org/10.1038/s41597-026-07961-2
2. Durmaz AR, Lamb JD, Echlin MP, Pollock TM (2026) Foundation models for multimodal image data fusion in materials science. *Frontiers in Materials* 13:1815017. https://doi.org/10.3389/fmats.2026.1815017
3. Durmaz AR (2026) AmalgaMatch: A correlative microscopy dataset for multimodal data fusion and image matching in materials science (Version 1.0.0). Fordatis, Fraunhofer-Gesellschaft. https://doi.org/10.24406/fordatis/436
4. Edstedt J, Sun Q, Bökman G, Wadenbäck M, Felsberg M (2024) RoMa: Robust dense feature matching. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 19790–19800. https://doi.org/10.1109/CVPR52733.2024.01871
5. He X, Yu H, Peng S, Tan D, Shen Z, Bao H, Zhou X (2025) MatchAnything: Universal cross-modality image matching with large-scale pre-training. arXiv preprint arXiv:2501.07556. https://doi.org/10.48550/arXiv.2501.07556
6. Edstedt J, Nordström D, Zhang Y, Bökman G, Wadenbäck M, Felsberg M (2025) RoMa v2: Harder better faster denser feature matching. arXiv preprint arXiv:2511.15706. https://doi.org/10.48550/arXiv.2511.15706
7. Ren J, Jiang X, Li Z, Liang D, Zhou X, Bai X (2025) MINIMA: Modality invariant image matching. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 23059–23068. https://doi.org/10.1109/CVPR52734.2025.02147
8. Cai F (2026) Image tiling does not solve field-of-view mismatch in correlative microscopy registration. Manuscript under review.
9. Geirhos R, Jacobsen JH, Michaelis C, Zemel R, Brendel W, Bethge M, Wichmann FA (2020) Shortcut learning in deep neural networks. *Nature Machine Intelligence* 2(11):665–673. https://doi.org/10.1038/s42256-020-00257-z
10. Barath D, Noskova J, Ivashechkin M, Matas J (2020) MAGSAC++, a fast, reliable and accurate robust estimator. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 1301–1309. https://doi.org/10.1109/CVPR42600.2020.00138
11. Vcelak P, Kryl M, Kratochvil M, Kleckova J (2019) Identification and classification of DICOM files with burned-in text content. *International Journal of Medical Informatics* 126:128–137. https://doi.org/10.1016/j.ijmedinf.2019.02.011
12. Zhou X, Yao C, Wen H, Wang Y, Zhou S, He W, Liang J (2017) EAST: An efficient and accurate scene text detector. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 2642–2651. https://doi.org/10.1109/CVPR.2017.283
13. Baek Y, Lee B, Han D, Yun S, Lee H (2019) Character region awareness for text detection. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 9357–9366. https://doi.org/10.1109/CVPR.2019.00959
14. Weyand T, Tsai CY, Leibe B (2015) Fixing WTFs: Detecting image matches caused by watermarks, timestamps, and frames in internet photos. In: *Proceedings of the IEEE Winter Conference on Applications of Computer Vision (WACV)*, pp 1185–1192. https://doi.org/10.1109/WACV.2015.162
15. Chum O, Werner T, Matas J (2005) Two-view geometry estimation unaffected by a dominant plane. In: *Proceedings of the IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, vol 1, pp 772–779. https://doi.org/10.1109/CVPR.2005.354
16. Schönberger JL, Frahm JM (2016) Structure-from-motion revisited. In: *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 4104–4113. https://doi.org/10.1109/CVPR.2016.445
17. Atkinson MD, Thomas R, Crowther P, Fullwood D, Quinta da Fonseca J, Harte A (2023) MechMicroMan/DefDAP: v0.93.6. Zenodo. https://doi.org/10.5281/zenodo.10160238
18. Klein S, Staring M, Murphy K, Viergever MA, Pluim JPW (2010) elastix: A toolbox for intensity-based medical image registration. *IEEE Transactions on Medical Imaging* 29(1):196–205. https://doi.org/10.1109/TMI.2009.2035616
19. Cai F (2026) Code, archived protocols, and benchmark tables for correlative microscopy registration quality control. GitHub. https://github.com/fronkt/correlative-microscopy-alignment
20. Torr PHS (1998) Geometric motion segmentation and model selection. *Philosophical Transactions of the Royal Society of London. Series A* 356(1740):1321–1340. https://doi.org/10.1098/rsta.1998.0224
21. Lowe DG (2004) Distinctive image features from scale-invariant keypoints. *International Journal of Computer Vision* 60(2):91–110. https://doi.org/10.1023/B:VISI.0000029664.99615.94
22. Alcantarilla PF, Nuevo J, Bartoli A (2013) Fast explicit diffusion for accelerated features in nonlinear scale spaces. In: *Proceedings of the British Machine Vision Conference (BMVC)*, pp 13.1–13.11. https://doi.org/10.5244/C.27.13
23. DeTone D, Malisiewicz T, Rabinovich A (2018) SuperPoint: Self-supervised interest point detection and description. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW)*, pp 337–349. https://doi.org/10.1109/CVPRW.2018.00060
24. Lindenberger P, Sarlin PE, Pollefeys M (2023) LightGlue: Local feature matching at light speed. In: *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp 17581–17592. https://doi.org/10.1109/ICCV51070.2023.01616
25. Wang Y, He X, Peng S, Tan D, Zhou X (2024) Efficient LoFTR: Semi-dense local feature matching with sparse-like speed. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 21666–21675. https://doi.org/10.1109/CVPR52733.2024.02047
26. Sun J, Shen Z, Wang Y, Bao H, Zhou X (2021) LoFTR: Detector-free local feature matching with transformers. In: *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pp 8918–8927. https://doi.org/10.1109/CVPR46437.2021.00881
27. Thomas R (2023) Dataset for: The role of hydrides and precipitates on the strain localisation behaviour in a zirconium alloy. Zenodo. https://doi.org/10.5281/zenodo.8383311
28. Hu D (2024) HRDIC and EBSD data for the study of early stage plasticity of a Ni-base superalloy. Zenodo. https://doi.org/10.5281/zenodo.13755208
29. Thomas R, Lunt D, Smith A, Donoghue J, Cao S (2024) Dataset: The effect of a keyhole defect on strain localisation in an additive manufactured titanium alloy. Zenodo. https://doi.org/10.5281/zenodo.14245480
30. Yang B, Xu X, Lunt D, Zhang F, Atkinson MD, Li Y, Llorca J, Zhou X (2024) Dataset used in the publication entitled "Grain size dependence of microscopic strain distribution in a high entropy alloy at the onset of plastic deformation". Zenodo. https://doi.org/10.5281/zenodo.14532401
31. Smith A, Lunt D, Thomas R, Taylor M, Davis A, Martinez F, Candeias A, Gholinia A, Preuss M, Donoghue J (2025) Dataset for "A new approach to SEM in-situ thermomechanical experiments through automation". Zenodo. https://doi.org/10.5281/zenodo.16633511
32. Thomas R, Lunt D (2026) Dataset for: The effect of loading direction on slip and twinning in an irradiated zirconium alloy. Zenodo. https://doi.org/10.5281/zenodo.21218524
33. Kleiner F (2026) BSE and EBSD measurements of 7d hydrated alite. refodat. https://doi.org/10.71758/refodat.86
34. Ånes HW, van Helvoort ATJ, Marthinsen K (2022) Correlated subgrain and particle analysis of a recovered Al–Mn alloy by directly combining EBSD and backscatter electron imaging. *Materials Characterization* 193:112228. https://doi.org/10.1016/j.matchar.2022.112228
35. Ånes HW, van Helvoort ATJ, Marthinsen K (2022) Electron backscatter diffraction data and backscatter electron images from a cold-rolled and recovered Al–Mn alloy. Zenodo. https://doi.org/10.5281/zenodo.6470217
36. Schwalbach EJ, Chapman MG, Shah MN, Uchic MD, Levine LE, Hrabe N, Kafka O, Moser N, Carson R, Belak J (2023) AM Bench 2022 IN625 3D microstructure reconstructions (Version 1.1.1). National Institute of Standards and Technology. https://doi.org/10.18434/mds2-2765
37. Schwalbach EJ, Chapman MG, Shah MN, Uchic MD, Levine LE, Hrabe N, Kafka O, Moser N, Lane B, Carson R, Belak J (2024) AM Bench 2022: IN718 serial sectioning and X-ray computed tomography measurement data (Version 1.2.1). National Institute of Standards and Technology. https://doi.org/10.18434/mds2-2767
38. Levine L, Lane B, Becker C, Belak J, Carson R, Deisenroth D, Glaessgen E, Gnaupel-Herold T, Gorelik M, Greene G, Habib S, Higgins C, Hill M, Hrabe N, Killgore J, Kim JW, Lemson G, Migler K, Moylan S, Pagan D, Phan T, Praniewicz M, Rowenhorst D, Schwalbach E, Seppala J, Simonds B, Stoudt M, Weaver J, Yeung H, Zhang F (2024) Outcomes and conclusions from the 2022 AM Bench measurements, challenge problems, modeling submissions, and conference. *Integrating Materials and Manufacturing Innovation* 13(3):598–621. https://doi.org/10.1007/s40192-024-00372-4
39. Bookstein FL (1989) Principal warps: Thin-plate splines and the decomposition of deformations. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 11(6):567–585. https://doi.org/10.1109/34.24792
40. Ceballos R, Alveal JP, Pérez A, Fernández N (2026) Data and code for: Antennal sensilla of *Leptoglossus chilensis* (Zeiss GeminiSEM 360 raw micrographs). Zenodo. https://doi.org/10.5281/zenodo.24064689
41. Zouari M, Hribernik S, Schwarzkopf M, DeVallance DB (2023) Properties and formaldehyde removal efficiency of biocarbon-MnO~2~ particles (Zeiss SUPRA SEM micrographs). Zenodo. https://doi.org/10.5281/zenodo.10214401
42. Bandla DS, Lee S, Kirchlechner C (2025) Dataset: High-temperature micropillar compression data for Nickel bicrystals with a high-angle grain boundary (Zeiss Crossbeam). Zenodo. https://doi.org/10.5281/zenodo.17725223
43. Mouralová K (2023) Mikrostruktura materiálů Ampcoloy 940 a Albromet W130 (TESCAN LYRA3 and optical micrographs). Zenodo. https://doi.org/10.5281/zenodo.7953246
44. Studenovska H, Souigbui M, Cimrová V, Hodan J (2026) Dataset for structure-guided modulation of ultrathin poly(γ-benzyl-L-glutamate) membranes (TESCAN Vega micrographs). Zenodo. https://doi.org/10.5281/zenodo.22704383
45. Orefice M, Xu X, Žužek Rožman K, Šturm S (2020) Image analysis data for the study of the reactivity of the phases in Nd-Fe-B magnets (JEOL SEM micrographs). Zenodo. https://doi.org/10.5281/zenodo.3753084
46. Tian C, Rejiba K (2026) Data from micromechanical response of an electrodeposited NiP metallic glass by pillar compression (Hitachi S4800). Zenodo. https://doi.org/10.5281/zenodo.21722972
47. Strauch A, Altmann ML, Tönjes A (2025) Experimental data on Ti-6Al-4V and Cu powder blends for additive manufacturing. Zenodo. https://doi.org/10.5281/zenodo.17037765
48. Chow E (2014) Hitachi S4800 multi-voltage micrographs. Dryad. https://doi.org/10.15146/R3RP4S
49. Hickman-Lewis K (2026) Optical microscopy, SEM, and EDS datasets from stromatolites. Zenodo. https://doi.org/10.5281/zenodo.19290357
50. Wang H, Rejiba K (2026) Collection of SEM micrographs showing FIB-fabricated Magnesium micropillars after compression (FEI Helios). Zenodo. https://doi.org/10.5281/zenodo.20342808
51. Kleiner F (2021) Animation to visualize the effects of laser ablation on unhydrated cement clinker (FEI DualBeam). Zenodo. https://doi.org/10.5281/zenodo.5679545
52. Kleiner F (2021) Animation to visualize the electron beam damage induced in calcium silicate hydrate phases (FEI DualBeam). Zenodo. https://doi.org/10.5281/zenodo.5215574
53. Naji M (2025) Raw SEM dataset for Na~2~Ni~*x*~Mn~2−*x*~Fe(PO~4~)~3~ compositions (JEOL JSM-IT500HR). Zenodo. https://doi.org/10.5281/zenodo.16934234
54. Rondinella A, Capurso G, Zanocco M, Basso F, Calligaro C, Menotti D, Agnoletti A, Fedrizzi L (2024) Study of the failure mechanism of a HDPE liner in a Type IV high-pressure storage tank. Zenodo. https://doi.org/10.5281/zenodo.10624669
55. ASTM International (2019) ASTM E2627-13(2019): Standard practice for determining average grain size using electron backscatter diffraction (EBSD) in fully recrystallized polycrystalline materials. ASTM International, West Conshohocken, PA. https://doi.org/10.1520/E2627-13R19
56. Evangelidis GD, Psarakis EZ (2008) Parametric image alignment using enhanced correlation coefficient maximization. *IEEE Transactions on Pattern Analysis and Machine Intelligence* 30(10):1858–1865. https://doi.org/10.1109/TPAMI.2008.113
57. Maes F, Collignon A, Vandermeulen D, Marchal G, Suetens P (1997) Multimodality image registration by maximization of mutual information. *IEEE Transactions on Medical Imaging* 16(2):187–198. https://doi.org/10.1109/42.563664
58. Haber E, Modersitzki J (2007) Intensity gradient based registration and fusion of multi-modal images. *Methods of Information in Medicine* 46(3):292–299. https://doi.org/10.1160/ME9046
59. Zuiderveld K (1994) Contrast limited adaptive histogram equalization. In: Heckbert PS (ed) *Graphics Gems IV*, Academic Press, pp 474–485. https://doi.org/10.1016/B978-0-12-336156-1.50061-6
60. Bates S, Angelopoulos AN, Lei L, Malik J, Jordan MI (2021) Distribution-free, risk-controlling prediction sets. *Journal of the ACM* 68(6):1–34. https://doi.org/10.1145/3478535
61. Angelopoulos AN, Bates S, Candès EJ, Jordan MI, Lei L (2025) Learn then test: Calibrating predictive algorithms to achieve risk control. *The Annals of Applied Statistics* 19(2):1641–1662. https://doi.org/10.1214/24-AOAS1998
62. Hanley JA, McNeil BJ (1982) The meaning and use of the area under a receiver operating characteristic (ROC) curve. *Radiology* 143(1):29–36. https://doi.org/10.1148/radiology.143.1.7063747
63. Geifman Y, El-Yaniv R (2017) Selective classification for deep neural networks. In: *Advances in Neural Information Processing Systems (NeurIPS)*, vol 30, pp 4878–4887.
64. Efron B, Tibshirani RJ (1993) *An Introduction to the Bootstrap*. Chapman & Hall/CRC. https://doi.org/10.1201/9780429246593
65. Schuirmann DJ (1987) A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *Journal of Pharmacokinetics and Biopharmaceutics* 15(6):657–680. https://doi.org/10.1007/BF01068419
66. Youden WJ (1950) Index for rating diagnostic tests. *Cancer* 3(1):32–35. https://doi.org/10.1002/1097-0142(1950)3:1<32::AID-CNCR2820030106>3.0.CO;2-3
