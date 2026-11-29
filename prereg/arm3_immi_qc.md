# Pre-registration, Arm 3 (IMMI Technical Article): Label-Free Quality Control, Data-Bar Double-Dissociation, and Multi-Matcher Transfer

**Status:** BINDING from the git commit that pushes this file on branch `immi-qc`, strictly before any Arm-3 GPU execution. The commit hash is the immutable timestamp.

## 1. Scientific Scope & Why This Is Confirmatory

Prior work in this repository established three verified findings:
- **Part 1 (CJSJ baseline, `results/triage/candidates.csv`, 187 AmalgaMatch pairs × 25 configs):** Retained-inlier fraction $S_1 = N_{\mathrm{in}}/N_{\mathrm{match}}$ separates registration success from failure (MA-RoMa AUROC 0.85 at 20 px, 0.90 at 10 px, 0.93 at 8 px; RoMa 0.94), whereas multi-candidate agreement ($S_2$), seed disagreement ($D$), and per-pair candidate selection fail or remain fragile. Cross-group transfer collapses on `DislocationCharacterization` (precision 71% → 31%, 42/42 held-out false accepts in MoTaTiZrHf STEM).
- **Part 2 (Arm 1 causal crop, `results/arm1/arm1.csv`, 708 runs):** Cropping burned-in bottom data bars eliminates near-identity locks (110 → 0, $p = 7.7\times10^{-34}$), lifts MA-RoMa direct SR@20 (6/67 → 16/67, $p = 0.006$), and cuts false accepts (42 → 14, $p = 1.2\times10^{-7}$), with a null sham-crop control (8.8% changed, $p = 0.45$).
- **Part 3 (Arm 2 external transfer, `results/arm2/candidates.csv`, 55 gate-passing pairs):** Unretuned $S_1 \ge 0.1711$ transfers with AUROC 0.983 `[0.950, 1.000]` and +10.1 pp `[+2.8, +20.8]` accepted SR lift (cross-modal 14-pair subset AUROC 0.959).

Four scientific questions remain untested on unobserved outcomes and are pre-registered here:
1. **3A — Multi-matcher generality & aspect-preserving inpaint control:** Do burned-in data bars hijack *all* major matcher paradigms (dense DINOv2/DINOv3, semi-dense transformers, and sparse keypoint+GNN matchers — including 2025 modality-invariant MINIMA and RoMa v2)? Does aspect-preserving stochastic inpainting (`inpaint_overlay`, exact `(H, W)` unchanged) eliminate the lock identically to cropping, ruling out image-dimension/resize explanations?
2. **3B — Causal double-dissociation (breaking the `TEM == overlay` confound):** Does appending a realistic microscopy data bar onto truly bar-free *non-TEM* micrographs (SEM-SE, SEM-BSE, EBSD, LOM/OM, touching zero micrograph pixels and zero GT points) induce frame-boundary locks, degrade registration accuracy, and fool standard verifiers — and does automated `cma.overlay` cropping restore performance?
3. **3C — Systematic 6-detector failure-detection benchmark:** How do six label-free detector families — (D1) retained-inlier fraction $S_1$, (D2) mean correspondence certainty, (D3) MAGSAC++ fit residual & BIC, (D4) forward–backward cycle consistency, (D5) exact 90° transformation equivariance (Tian et al., 2025), and (D6) spatial inlier spread & border concentration (`hull_area_tgt_frac`, `border_inlier_frac`, `s1_spatial`, `s1_border_guard`) — perform across all 6 matchers before and after bar mitigation?
4. **3D — Calibrated selective risk control & expanded cross-laboratory transfer:** Does Clopper–Pearson upper-confidence-bound (UCB) selective risk control hold under leave-one-group-out evaluation once bars are guarded/stripped, and does it transfer unretuned across all 6 matchers to an expanded 58-pair external materials pool (adding 3 visually verified NTNU Al-Mn AA3103 EBSD–BSE pairs to Arm 2's frozen 55-pair set)?

None of the six matchers has been run under Arm 3's `inpaint_overlay`, `synth_bar`, `rev`/`rot90` multi-pass detector protocol, or on the new `B_anes` pairs; `romav2`, `minima_roma`, `minima_loftr`, and `minima_sp_lg` have never been run on any AmalgaMatch or external pair in this study.

---

## 2. Frozen Inputs & Software Definitions

- **Frozen code at this commit:**
  - `src/cma/overlay.py`: Arm-1 frozen detector and `overlay_rule` / `sham_rule` / `crop_overlay` / `uncrop_homography` (byte-identical to Arm 1), plus Arm-3 `inpaint_overlay` (interior-matched independent stochastic texture fill preserving exact `(H, W)` and dtype) and `inject_synthetic_bar` (appends a realistic `bar_frac = 0.066` Thermo Fisher / Velox-style two-line metadata bar below the image with zero micrograph pixels overwritten).
  - `src/cma/detectors.py`: All 6 detector families, `frame_lock_diagnostics`, `clopper_pearson_ucb`, `select_rc_threshold`, and `logo_selective_eval`.
  - `src/cma/matchers/vismatch_wrappers.py`: `RoMaV2Matcher` and `MinimaMatcher` (`skip_ransac = True`, `max_long_side = 832`).
  - `scripts/run_arm3.py`: Single-backbone-per-process resumable runner storing full detector metrics plus compressed forward inlier coordinates (`<= 2,000` inliers/run).
- **Six matchers (all sharing identical `cma.estimators.fit_transform(..., family="auto", ransac_threshold_px=5.5)`):**
  1. `ma_roma` — MatchAnything-RoMa (cross-modal dense, DINOv2; `RoMaMatcher(variant="ma_outdoor")`)
  2. `matchanything` — MatchAnything-ELoFTR (cross-modal semi-dense transformer; `zju-community/matchanything_eloftr`)
  3. `romav2` — RoMa v2 (generalist dense, DINOv3; `vismatch` `"romav2"`, `max_num_keypoints=5000`)
  4. `minima_roma` — MINIMA-RoMa (modality-invariant dense, CVPR 2025; `vismatch` `"minima-roma"` large)
  5. `minima_loftr` — MINIMA-LoFTR (modality-invariant semi-dense transformer, CVPR 2025; `vismatch` `"minima-loftr"`)
  6. `minima_sp_lg` — MINIMA-SuperPoint+LightGlue (modality-invariant sparse keypoint + GNN, CVPR 2025; `vismatch` `"minima-superpoint-lightglue"`)
- **Frozen pair lists:**
  - **AmalgaMatch full eval (`187` pairs, `33` scenes, `6` task groups):** all evaluation pairs loaded by `AmalgaMatchLoader`.
  - **Overlay set (`results/arm1/pairs_overlay.txt`, `67` pairs):** 66 MoTaTiZrHf STEM pairs + 1 C103 caption pair.
  - **Sham set (`results/arm1/pairs_sham.txt`, `20` pairs):** Arm-1 frozen non-TEM overlay-free draw.
  - **Synthetic-bar set (`results/arm3/pairs_synth_bar.txt`, `28` pairs, `17` unique scenes):** deterministic non-TEM subset (`SameSlice`: 16, `SerialSectioning`: 9, `Multiscale`: 3) satisfying: (i) non-TEM (`group != "DislocationCharacterization"`), (ii) neither image triggers frozen `cma.overlay.analyze`, (iii) baseline `ma_roma` direct `mu_ed <= 20 px`, and (iv) trivial frame-boundary error `> 40 px`. Verified 28/28 (100%) detected by frozen `overlay_rule` after `inject_synthetic_bar`.
  - **External validation pool (`arm3_external.tar.gz`, `sha256 = 6016f8e125076cec768b3fb843ddcff37c0f4c6e4bf2b52d411d71a90cfce8f2`, `58` pairs):**
    - Frozen Arm-2 primary gate-passing set (`55` pairs, `24` clusters): `11` DefDAP HR-DIC/EBSD (`A`), `3` Weimar refodat.86 BSE/EBSD (`D`), `41` NIST AM Bench IN625/IN718 BSE2/BSE1 (`NIST`).
    - Arm-3 NTNU addition (`3` pairs, `3` ROI clusters / `1` specimen cluster): Ånes et al. (*Mater. Charact.* 2022, DOI `10.1016/j.matchar.2022.111991`; Zenodo `6470217` CC BY 4.0 + GPL-3.0 workflow control points evaluated locally only and not redistributed), Al-Mn AA3103 BSE vs EBSD (`82–95` hand points, homography residual `0.34–0.60%` of source diagonal, visually verified).
- **Per-backbone work queue (`475` rows × `3` passes = `1,425` forward passes per matcher; `2,850` rows / `8,550` passes total across 6 matchers):**
  1. `amalgamatch_kept`: `187` pairs (`treatment = kept`)
  2. `amalgamatch_crop`: `67` overlay (`overlay_crop`) + `20` sham (`sham_crop`) = `87` rows
  3. `amalgamatch_inpaint`: `67` overlay (`overlay_inpaint`) + `20` sham (`sham_inpaint`) = `87` rows
  4. `amalgamatch_synth`: `28` pairs × `{synth_bar, synth_bar_crop}` = `56` rows
  5. `external_kept`: `58` external pairs (`treatment = kept`)
- **Metric & event definitions:**
  - **Accuracy thresholds:**
    - `20 px` (`mu_ed <= 20.0` in original source pixels): **primary** on AmalgaMatch and on the frozen 55-pair Arm-2 parity analysis; reported alongside `1%-diag`.
    - `1% of source diagonal` (`mu_ed <= 0.01 * hypot(h_s, w_s)`): **primary** on the expanded 58-pair cross-resolution external set (where native 3,769×3,600 Ånes ROI 1 has GT-homography residual 31.2 px = 0.60% diag, so fixed 20 px is stricter than the GT ceiling); reported alongside `20 px`.
  - **Frame-boundary shortcut lock:** `frame_lock_err_px < 20.0` (mean distance over a 5×5 effective-target grid from fitted $H_{\mathrm{eff}}$ to $H_{\mathrm{frame}} = \mathrm{diag}(w_{s,\mathrm{eff}}/w_{t,\mathrm{eff}}, h_{s,\mathrm{eff}}/h_{t,\mathrm{eff}}, 1)$) AND `mu_ed > 20.0` AND GT distance to $H_{\mathrm{frame}} > 40.0$ px. On equal-sized pairs ($h_s=h_t, w_s=w_t$), this reduces identically to Arm 1's near-identity lock.
  - **Six label-free detector scores (higher = predicted success):**
    - `D1_s1`: `s1 = n_inliers / n_matches`
    - `D2_conf`: `mean_conf_inliers` (secondary: `mean_conf_all`)
    - `D3_fit`: `-mean_inlier_residual` (secondary: `neg_bic_per_inlier`)
    - `D4_cycle`: `-cycle_err_diag` (from forward + reverse passes)
    - `D5_equiv`: `-equiv_err_diag` (from forward + exact `rot90` target rotation pass; Tian et al. 2025)
    - `D6_spatial`: `s1_border_guard = s1 * (1 - border_inlier_frac)` and `s1_spatial = s1 * sqrt(hull_area_tgt_frac)` (plus standalone `hull_area_tgt_frac` and `1 - border_inlier_frac`)
  - **Failed runs:** Forward runs with `error_kind == "matcher_insufficient"` (`<4` correspondences or MAGSAC++ no-model) count as registration failures with detector score `-inf` (`s1 = 0`, `cycle_err = inf`, `equiv_err = inf`). Any row with `error_kind == "infrastructure"` (CUDA/OOM/IO) is rerun once; if it fails twice, it is logged and counted as a failure.

---

## 3. Pre-Registered Hypotheses & Statistical Tests ($\alpha = 0.05$)

All directional hypotheses are **one-sided** in the predicted direction; two-sided p-values are printed alongside for transparency. Within each multi-matcher family, Holm–Bonferroni correction is applied across the 6 matchers. Cluster-level reporting (per-scene on AmalgaMatch, per-cluster on External) accompanies all pair-level tests.

### Family 3A — Multi-matcher generality & aspect-preserving inpaint control (67 overlay pairs)
- **H3A-1 (Shortcut locks generalize across matcher paradigms):** `overlay_crop` reduces frame-boundary locks relative to `kept`, tested pooled across the 5 newly evaluated matchers (`matchanything`, `romav2`, `minima_roma`, `minima_loftr`, `minima_sp_lg`, $n=335$ paired runs) and individually for each of the 6 matchers (exact one-sided McNemar, Holm-corrected).
- **H3A-2 (Aspect-preserving inpainting eliminates locks identically to cropping):** `overlay_inpaint` (exact `(H, W)` preserved) reduces frame-boundary locks relative to `kept`, tested pooled across all 6 matchers ($n=402$ paired runs) and per matcher (exact one-sided McNemar, Holm-corrected).
- **H3A-3 (Accuracy lift & false-accept reduction under both crop and inpaint):** Pooled across all 6 matchers (and per matcher, Holm-corrected), both `overlay_crop` and `overlay_inpaint` reduce confident false accepts at `S1 >= 0.1711` and increase SR@20 relative to `kept` (exact one-sided McNemar).
- **Sham validity gate (two-sided, reported for `sham_crop` and `sham_inpaint` on 20 sham pairs × 6 matchers = 120 runs each):** Report changed-outcome fraction and two-sided McNemar $p$. Flag if $>10\%$ of sham runs change outcome.

### Family 3B — Synthetic data-bar double-dissociation (28 truly bar-free non-TEM pairs)
- **H3B-1 (Synthetic bar induces locks & degrades accuracy independent of TEM):** `synth_bar` increases frame-boundary locks and decreases SR@20 relative to `kept` (`clean`), tested pooled across all 6 matchers ($n=168$ paired runs) and per matcher with Holm correction (exact one-sided McNemar).
- **H3B-2 (Standard verifiers are fooled; border concentration flags the lock):** Descriptive & paired Wilcoxon/Mann–Whitney test comparing `synth_bar` locked failures against `kept` true successes across `D1_s1`, `D2_conf`, `D3_fit`, `D4_cycle`, `D5_equiv`, `border_inlier_frac`, and `s1_border_guard`. Prediction: `border_inlier_frac` is sharply higher (and `s1_border_guard` sharply lower) on locked failures than on true successes, whereas `D1`–`D4` retain high false-accept rates.
- **H3B-3 (Automated end-to-end recovery):** `synth_bar_crop` (detected automatically by frozen `overlay_rule`) eliminates the induced frame-boundary locks and increases SR@20 relative to `synth_bar` (exact one-sided McNemar, pooled and per matcher with Holm correction).

### Family 3C — Six-detector benchmark (187 AmalgaMatch pairs × 6 matchers)
- Evaluated on: (i) **raw** (`kept` on all 187 pairs), (ii) **crop-mitigated** (`overlay_crop` on 67 overlay pairs + `kept` on 120 bar-free pairs), and (iii) **inpaint-mitigated** (`overlay_inpaint` on 67 overlay pairs + `kept` on 120 bar-free pairs).
- Scene-clustered bootstrap ($B = 10,000$ over the 33 scenes, `seed = 20261129`) yields 95% percentile CIs for AUROC, AURC, and paired differences $\Delta\mathrm{AUROC}$, $\Delta\mathrm{AURC}$.
- **H3C-1 (Single-pass border guard rescues raw-data discrimination):** On raw 187 pairs, `s1_border_guard` improves AUROC ($\Delta\mathrm{AUROC} > 0$) and reduces AURC ($\Delta\mathrm{AURC} < 0$) relative to plain `S1` across bar-susceptible matchers (paired scene-clustered bootstrap 95% CI excluding 0, plus pooled mean difference).
- **H3C-2 (Single-pass vs 2×-compute multi-pass detectors after bar mitigation):** On crop-mitigated 187 pairs, compare single-pass `D1_s1`, `s1_border_guard`, `s1_spatial`, `D2_conf`, `D3_fit` against 2×-compute `D4_cycle` and `D5_equiv` via paired scene-clustered bootstrap 95% CIs on $\Delta\mathrm{AUROC}$ and $\Delta\mathrm{AURC}$ (reporting both effectiveness and wall-clock cost).

### Family 3D — Calibrated selective risk control & external cross-lab transfer
- **LOGO selective risk control on AmalgaMatch (6 task groups):** Evaluate `logo_selective_eval` with Clopper–Pearson UCB ($\alpha \in \{0.05, 0.10, 0.20\}$, $\delta = 0.05$) and empirical-risk control for `D1_s1` (raw vs crop-mitigated) and `s1_border_guard` (raw and crop-mitigated) across all 6 matchers, reporting held-out pooled coverage, held-out empirical risk, and per-group breakdown (specifically `DislocationCharacterization`).
- **H3D-1 (Multi-matcher external discrimination):** Transfer all 6 detectors unchanged to the external benchmark across all 6 matchers, reporting specimen-clustered bootstrap 95% CIs ($B = 10,000$) whenever a matcher has $\ge 5$ successes and $\ge 5$ failures (else descriptive point estimate only, matching Arm 2's untestability rule). Always report **four views**:
  1. Frozen 55-pair Arm-2 primary set at `20 px` (exact Arm-2 continuity) and `1%-diag`
  2. Expanded 58-pair external set at `1%-diag` (primary) and `20 px`
  3. **Cross-modal 17-pair subset alone** (`11` DefDAP + `3` Weimar refodat + `3` NTNU Ånes)
  4. **NIST 41-pair BSE–BSE subset alone**
- **H3D-2 (Unretuned threshold transfer):** Apply the AmalgaMatch crop-mitigated Youden threshold and Clopper–Pearson UCB ($\alpha = 0.10$, $\delta = 0.05$) threshold for `S1` and `s1_border_guard` unchanged to the external benchmark; report accepted SR lift, empirical risk, and coverage across all 6 matchers.

---

## 4. Honest Priors (Written Before Any Arm-3 GPU Run)

- **3A (Multi-matcher bar locks & inpainting):** High confidence that dense (`ma_roma`, `romav2`, `minima_roma`) and semi-dense (`matchanything`, `minima_loftr`) matchers lock onto the burned-in STEM data bars and lose those locks under both `overlay_crop` and `overlay_inpaint`. Uncertain for sparse `minima_sp_lg` (SuperPoint keypoints may cluster heavily on high-contrast white glyph corners — potentially locking *even harder* than dense matchers!).
- **3B (Synthetic bar injection on non-TEM):** Moderate-to-high confidence on pairs with moderate/hard cross-modal contrast (SEM–EBSD, OM–SEM), where the crisp identical synthetic bar provides a much easier matching surface than the cross-modal microstructure. On easy same-modality pairs (e.g., SEM-SE vs SEM-BSE with high visual similarity), strong matchers may resist the synthetic bar because interior inliers outnumber bar inliers — an informative heterogeneity we will inspect by group and contrast gap.
- **3C (`D4_cycle` and `D5_equiv`):** Expect `D4_cycle` to be thoroughly fooled by data bars (symmetric bar locks in both directions yield near-zero round-trip error). For `D5_equiv` (`rot90`), genuinely uncertain: rotation-sensitive matchers may break the bar lock at 90° (catching some bar locks) *at the cost* of false rejections on hard cross-modal true successes where 90° rotation degrades matching.
- **3D (External transfer):** Expect strong AUROC (`> 0.90`) across dense/semi-dense matchers on the 58-pair external set and clean separation on the 17-pair cross-modal subset, while sparse `minima_sp_lg` may exhibit lower overall SR on EBSD–DIC strain maps.

---

## 5. Compute Budget & Execution Safeguards

- **Backend:** AWS `g6e.xlarge` (1× NVIDIA L40S, 48 GB VRAM, `us-east-1`, $1.861/h on-demand, `--profile 83sciences-research`).
- **Expected workload:** `8,550` matcher forward passes across 6 backbones (~40–75 min GPU compute + ~15 min environment & data setup ≈ 1.5 h wall-clock, est. ~$3–$6).
- **Hard safeguards:** `--cap-usd 18` (~9.5 h absolute auto-shutdown via EC2 user-data + `--instance-initiated-shutdown-behavior terminate`), per-backbone incremental SCP pulls, strict unit + 2-pair GPU gate before launching the full sweep, and immediate teardown + zero-resource verification on completion.
