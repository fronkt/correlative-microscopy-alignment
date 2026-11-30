# Pre-Execution Protocol: Arm 5 — Real Non-Velox Multi-Vendor Holdout, Realistic Asymmetric Controls, and Cross-Modal Expansion

**Status:** Frozen BEFORE downloading or inspecting any pixel of the candidate Zenodo holdout records listed below. All pipeline parameters (`cma.overlay.analyze_v2`, `cma.overlay.exact_crop_rule`, `cma.estimators.consensus.fit_all_models` with Torr GRIC at `tau = 5.5 px`, and AmalgaMatch-calibrated QC cutoffs) are locked at this commit and will not be retuned after inspecting holdout micrographs.

---

## 1. Frozen Pipeline Parameters (Locked Prior to Holdout Download)

- **Edge-band detector:** `cma.overlay.analyze_v2` and `cma.overlay.exact_crop_rule` (commit `45647b1`, zero edits permitted after download): outer 14% top/bottom scan, modal background fixed from outer 6 rows, `|I - median| > 45`, `>= 10` glyphs, `<= 4` lines, component width `<= 12%` of image width, foreground fraction `0.5–45%`, corner caption check enabled, per-image exact depth `+ 4 px` margin.
- **Geometric estimation:** MAGSAC++ (`10,000` iterations, `0.999` confidence, `tau = 5.5` native px) selecting between 6-DoF affine and 8-DoF homography via Torr (1998) GRIC (`m = 2`, `r_dim = 4`, `sigma = tau / 2`, `lambda_1 = ln 4`, `lambda_2 = ln(4N)`, `lambda_3 = 2`).
- **Active matchers (5):** `MINIMA-SP+LG`, `MINIMA-LoFTR`, `MA-RoMa`, `RoMa v2`, `MINIMA-RoMa` (`MA-ELoFTR` excluded from primary QC comparisons based on its pre-established `<= 2x` scale-gap collapse, verified via synthetic same-scale positive control: 100.0% recovery within 5 px on square and non-square shifts, 9/21 on 2.0x NIST IN625 vs 0/20 on 2.88x NIST IN718).
- **Frozen QC cutoffs (calibrated on exact-cropped AmalgaMatch 187 pairs, Torr GRIC `tau = 5.5 px`; Youden / 5%-FPR):**
  - Primary recommended rule — Two-stage border-guarded inlier count (`f_border <= 0.50`, then `n_inl`):
    - `20 px`: SP+LG `14 / 27`, LoFTR `86 / 107`, MA-RoMa `2221 / 6640`, RoMa v2 `1756 / 1721`, MINIMA-RoMa `2446 / 5712`
    - `1% diag`: SP+LG `6 / 13`, LoFTR `40 / 54`, MA-RoMa `1282 / 2148`, RoMa v2 `469 / 1202`, MINIMA-RoMa `1722 / 2145`
  - Comparators (`S_inl`, `n_inl`, `G_{8x8}`, `S_g`, `n_inl,g`, and `sum_conf = n_inl * mean_conf_inliers`) use the exact matching AmalgaMatch Youden and 5%-FPR cutoffs computed identically from `results/arm4/arm4_*_4a.csv`.

---

## 2. Candidate Open-Access Zenodo Holdout Archives (Selected by Text Metadata Only; Zero Pixels Inspected)

Candidate open-access records selected strictly from Zenodo REST API metadata (no images downloaded prior to this commit):
- **Zeiss:** Zenodo `10214401` (Carl Zeiss SUPRA, CC-BY 4.0), `7953246` (Zeiss + TESCAN Cu alloys, CC-BY 4.0), `5007367` (BAM raw SEM TIFFs, CC-BY 4.0), `14163786` (Zeiss alloy TIFFs, CC-BY 4.0).
- **TESCAN:** Zenodo `7953246` (TESCAN + Zeiss Cu alloys, CC-BY 4.0), `17037765` (TESCAN + JEOL Ti64+Cu AM, CC-BY-SA 4.0), `22704383` (TESCAN SEM, CC-BY 4.0).
- **JEOL:** Zenodo `3753084` (JEOL Nd-Fe-B magnets, CC-BY-NC 4.0), `19290357` (JEOL SEM+OM, CC-BY 4.0), `17037765` (JEOL + TESCAN, CC-BY-SA 4.0).
- **Hitachi:** Zenodo `4952210` (Hitachi S4800 5/10/15 kV same-specimen series, CC0), `21722972` (Hitachi S4800 NiP pillar, CC-BY 4.0).
- **Paired deformation / databar archives:** Zenodo `17725223` (Ni bicrystal undeformed vs deformed micropillars, CC-BY 4.0), `13370975` (Al-Co-Cu SEM+TEM raw TIFFs, CC-BY 4.0), `24064689` (`sem_images_databar.zip`, CC-BY 4.0).

---

## 3. Pre-Specified Arm 5 Evaluations

1. **Arm 5A — Out-of-Sample Multi-Vendor Detector & Non-Heuristic Baselines (CPU):**
   - Audit all downloaded archives to assemble a genuine multi-vendor holdout set spanning **>= 3 non-Velox commercial vendors** with verified burned-in data bars plus genuine bar-free micrographs from the same archives.
   - Benchmark **frozen `v2`** (zero edits) against `v1`, **vendor TIFF header parsing** (FEI 34682/34683, Zeiss SmartSEM 34118, TESCAN ImageDescription/50431, JEOL/Hitachi tags), and **off-the-shelf CPU OCR text localization** (`rapidocr-onnxruntime` scanning outer 15% edge bands).
   - Report per-vendor Recall, Single-Image FPR, and Bar-Height Error (px) on completely unseen real micrographs.
2. **Arm 5B — Genuine Non-Velox Banner Shortcut Locks & Remediation (GPU):**
   - Construct two real-banner evaluation cohorts from the verified non-Velox vendor archives (spanning >= 3 non-Velox vendors: Zeiss, TESCAN, JEOL, Hitachi):
     - **(i) Real paired micrographs with unmodified burned-in vendor banners** (paired same-vendor acquisitions from the downloaded archives, e.g., multi-kV Hitachi S4800, pre-/post-compression pairs, and distinct-field same-session pairs with verified non-identity displacement) to measure real shortcut lock prevalence under raw inputs vs frozen `v2` cropping, correspondence masking, and matched-noise fill, plus lock rejection by frozen AmalgaMatch QC cutoffs.
     - **(ii) Real vendor-banner controlled-displacement pairs (exact known GT)** taking real bar-bearing micrographs from each vendor and pairing two cropped interior views with known non-identity geometric offset/scale while retaining each vendor's **genuine untouched burned-in banner bytes** (same-banner and real differing-text pairs from two micrographs of the same vendor).
3. **Arm 5C — Realistic Asymmetric, Fixed-Pixel-Height, and Mismatched-Vendor Controls (GPU):**
   - On the 40-pair multi-vendor evaluation set (20 AmalgaMatch + 20 External across all 5 active matchers), evaluate four realistic laboratory regimes:
     - `fixed_px_zeiss`: fixed `128 px` Zeiss banner appended to both images regardless of native resolution (testing unequal fractional heights on multiscale pairs).
     - `fixed_px_tescan`: fixed `180 px` TESCAN 3-line banner appended to both images regardless of native resolution.
     - `single_sided_zeiss`: Zeiss banner appended ONLY to the source image (target clean) — measuring lock rate and testing paired-gate vs single-image `v2` remediation.
     - `mismatched_zeiss_tescan`: Zeiss banner appended to source + TESCAN 3-line banner appended to target — testing cross-instrument mismatched-vendor pairs.
4. **Arm 5D — Cross-Modal External Expansion (NIST `IN718-BSE1-vs-OM`, 20 pairs, GPU):**
   - Run all 5 active matchers on the 20 `IN718-BSE1-vs-OM` optical-to-BSE pairs (manual click-check median error `7.77` source px `< 1%` source diagonal `24.0 px`) as a pre-specified cross-modal sensitivity analysis (reported both on all 20 pairs at `1%` diag and on the 4 manually landmarked pairs using independent manual clicks).
5. **Arm 5E — End-to-End `tau = 0.3% diag` vs `tau = 5.5 px` QC Verification (GPU):**
   - Compute full QC metrics (`S_inl`, `n_inl`, `G_{8x8}`, `2-stage`, `S_g`, `n_inl,g`) on exact-cropped AmalgaMatch and External-58 at `tau = 0.3% diag` alongside `tau = 5.5 px` to verify whether resolution-scaled `tau` degrades or improves QC across all 5 active matchers.
