Dr. Taylor D. Sparks
Editor-in-Chief
*Integrating Materials and Manufacturing Innovation*

Dear Dr. Sparks,

Please consider our Technical Article, **"Burned-In Instrument Data Bars and Border-Guarded Quality Control for Correlative Microscopy Registration,"** for publication in *Integrating Materials and Manufacturing Innovation* (IMMI).

Automated correlative microscopy pipelines linking electron backscatter diffraction (EBSD), high-resolution digital image correlation (HR-DIC), backscattered and secondary electron imaging (BSE/SE), optical microscopy (OM), and scanning transmission electron microscopy (STEM) increasingly rely on pretrained neural image matchers. Yet whenever a matcher returns correspondences and robust geometric fitting finds an inlier set, the pipeline emits a planar transform without assuring microstructural accuracy, and high-throughput characterization batches cannot be inspected manually pair by pair.

We report a five-phase empirical study spanning 187 pairs from the public AmalgaMatch benchmark, 98 external pairs from four independent laboratories (including 41 NIST AM Bench 2022 IN625 and IN718 serial-section BSE pairs previously featured in *IMMI*, 40 NIST optical-to-BSE pairs checked against independent manual landmarks, Manchester HR-DIC/EBSD datasets, Weimar BSE/EBSD cement micrographs, and NTNU Al–Mn EBSD/BSE data), and 298 untouched micrographs from ten open-access repositories covering four commercial scanning electron microscope vendors (Zeiss, TESCAN, JEOL, and Hitachi), evaluated across six modern neural matchers. Our main findings provide concrete guidance for materials characterization laboratories:

1. **Real-micrograph and untouched multi-vendor shortcut locks:** Shared burned-in microscope data bars cause shortcut locks across all five active matchers on real Velox STEM overlay pairs (7–65 of 67 pairs across three scenes) and on unmodified commercial Zeiss and TESCAN archives (67–100% of runs), whereas mismatched-vendor and single-sided controls rarely lock (0–2% of runs) and fixed-pixel banners on different-sized images produce shifted border locks that standard frame-identity tests miss. Correspondence masking, edge cropping, and matched-noise fill remove 85–100% of Velox locks, converting most into rejected failures rather than accurate alignments.
2. **Metadata headers versus pixel-band detection versus optical character recognition:** On 298 untouched micrographs evaluated after locking all pipeline code prior to archive inspection, TIFF headers detected none of 113 non-Velox opaque banners (0 of 92 raw Zeiss SmartSEM files carried readable strip dimensions in tag 34118) and were stripped by routine image editors on 36 of 132 Velox TIFFs. Pixel-band detection caught 112 of 113 opaque banners at band level (clipping oversized 17% TESCAN Vega bars at its 14% height cap) and none of 38 transparent text overlays, whereas off-the-shelf CPU optical character recognition (RapidOCR) detected 113 of 113 opaque banners (with zero median height error on TESCAN Vega) and 36 of 38 transparent overlays with 0 of 141 false positives on bar-free controls.
3. **Border-guarded quality control and external transfer:** Once bars are removed, plain geometric inlier count matches multiplicative spatial composites within 0.011 AUROC. Pairing bar remediation with a simple two-stage rule (rejecting alignments with more than 50% of inliers inside the outer 12% image border, then thresholding geometric inlier count) eliminates 100% of raw AmalgaMatch shortcut locks (AUROC 1.000 vs. locks across all five matchers), achieves 87.6% precision at 88.3% recall on scene-disjoint multi-vendor evaluations (94.9% precision at the 5%-FPR cutoff), and matches or exceeds two-pass equivariance checks (+7° rotation and 90% crop) without doubling GPU cost. On external datasets at matched tolerance, AmalgaMatch-calibrated cutoffs achieve 100% accepted accuracy on all 41 NIST serial-section BSE pairs, 81.8–84.6% on the 17 cross-modal pairs, and 66.7–92.3% on the 40 NIST optical-to-BSE pairs, while revealing real crystallographic misorientation sensitivity (~57% same-grain retention at 20 px on Manchester Zr-4 and 2–11% at 1% of the diagonal on NIST alloys) that motivates task-specific physical tolerances.

**Scope separation from related work:** A separate companion manuscript by the same author (manuscript MAM-26-277, currently under review at *Microscopy and Microanalysis*) addresses a distinct problem—field-of-view scale mismatch and image tiling—and does not investigate data-bar shortcut locks, multi-vendor banner detection or remediation, Torr GRIC model selection, border-guarded quality control, or cross-laboratory transfer. That companion work is cited explicitly with zero overlap in figures, tables, or claims; a copy is provided for editorial overlap verification. All protocols, code, raw per-evaluation tables, and analysis scripts are publicly available on GitHub and prepared for permanent Zenodo DOI archival upon acceptance.

**Suggested reviewers (optional):**
1. **Dr. Ali Riza Durmaz** (Fraunhofer IWM, Freiburg, Germany) — Lead author of the AmalgaMatch correlative microscopy benchmark (*Scientific Data* 2026; *Frontiers in Materials* 2026) and expert in multimodal materials registration.
2. **Dr. McLean P. Echlin** (University of California, Santa Barbara, USA) — Expert in 3D serial sectioning, TriBeam correlative characterization, and multimodal data fusion.
3. **Dr. Håkon Wiik Ånes** (Norwegian University of Science and Technology, NTNU, Norway) — Developer of open-source EBSD/BSE correlative analysis workflows and microstructural registration methods.
4. **Dr. Edwin J. Schwalbach** (Air Force Research Laboratory / NIST AM Bench collaboration) — Lead contributor to the AM Bench 2022 3D multimodal microstructure reconstruction datasets.
5. **Dr. David Lunt** (University of Manchester, UK) — Expert in HR-DIC and EBSD correlative strain–microstructure mapping (DefDAP ecosystem).

This manuscript has not been published previously and is not under consideration elsewhere. I confirm that all ethical, data availability, and conflict-of-interest declarations are complete.

Sincerely,

**Frank Cai**  
Purdue University, West Lafayette, IN, USA  
ORCID: 0009-0003-0041-1459
