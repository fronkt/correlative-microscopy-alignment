# Arm 3 Confirmatory Report (IMMI Quality Control Study)

## Row & Failure Audit
| Backbone | Unique | OK | Failed | Matcher <4 | Infra |
|---|---:|---:|---:|---:|---:|
| ma_roma | 475 | 475 | 0 | 0 | 0 |
| matchanything | 475 | 457 | 18 | 18 | 0 |
| romav2 | 475 | 475 | 0 | 0 | 0 |
| minima_roma | 475 | 475 | 0 | 0 | 0 |
| minima_loftr | 475 | 464 | 11 | 11 | 0 |
| minima_sp_lg | 475 | 371 | 104 | 104 | 0 |

## 3A. Overlay 3-Way Ablation (67 overlay pairs)
| Backbone | Locks (kept / crop / inpaint) | SR@20 (kept / crop / inpaint) | FA@0.1711 (kept / BG / crop / inpaint) | Holm p (lock crop / inpaint) |
|---|---|---|---|---|
| ma_roma | 30 / 0 / 0 | 5 / 13 / 15 | 44 / 9 / 14 / 16 | 2.79e-09 / 2.79e-09 |
| matchanything | 65 / 0 / 0 | 0 / 0 / 0 | 58 / 0 / 1 / 1 | 1.36e-19 / 1.36e-19 |
| romav2 | 9 / 0 / 0 | 11 / 8 / 9 | 20 / 19 / 19 / 18 | 3.91e-03 / 3.91e-03 |
| minima_roma | 7 / 0 / 0 | 19 / 18 / 20 | 20 / 18 / 18 / 18 | 7.81e-03 / 7.81e-03 |
| minima_loftr | 49 / 0 / 0 | 0 / 5 / 3 | 66 / 0 / 16 / 12 | 7.11e-15 / 7.11e-15 |
| minima_sp_lg | 66 / 0 / 0 | 0 / 2 / 5 | 66 / 0 / 29 / 27 | 8.13e-20 / 8.13e-20 |
- **Sham crop (120 runs):** 3 changed (2.5%, two-sided p=1.000)
- **Sham inpaint (120 runs):** 8 changed (6.7%, two-sided p=1.000)

## 3B. Synthetic Data-Bar Injection Control (28 non-TEM bar-free pairs)
| Backbone | Locks (clean / synth / crop) | SR@20 (clean / synth / crop) | Holm p (SR drop / SR recover) |
|---|---|---|---|
| ma_roma | 0 / 6 / 0 | 25 / 18 / 23 | 1.17e-01 / 5.47e-01 |
| matchanything | 0 / 15 / 0 | 1 / 0 / 0 | 1.00e+00 / 1.00e+00 |
| romav2 | 0 / 8 / 0 | 10 / 11 / 8 | 1.00e+00 / 1.00e+00 |
| minima_roma | 0 / 0 / 0 | 25 / 24 / 22 | 1.00e+00 / 1.00e+00 |
| minima_loftr | 0 / 2 / 0 | 20 / 17 / 21 | 7.50e-01 / 5.47e-01 |
| minima_sp_lg | 0 / 9 / 0 | 12 / 8 / 17 | 3.12e-01 / 1.17e-02 |
- **Verifier fooling on synthetic-bar locked failures (n=40):** FA at S1>=0.1711 = 29/40, vs s1_border_guard>=0.1711 = 0/40; median border_inlier_frac = 0.999 (vs 0.084 on clean successes).

## 3C. Six-Detector Benchmark on 187 AmalgaMatch Pairs (AUROC, 20 px)
| Backbone | Regime | S1 | Conf | -Res | -Cycle | -Equiv90 | S1_spatial | S1_border_guard |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ma_roma | raw | 0.852 | 0.640 | 0.474 | 0.815 | 0.588 | 0.889 | 0.944 |
| ma_roma | crop | 0.902 | 0.724 | 0.593 | 0.844 | 0.636 | 0.906 | 0.904 |
| matchanything | raw | 0.671 | 0.598 | 0.065 | 0.640 | 0.554 | 0.898 | 0.905 |
| matchanything | crop | 0.900 | 0.860 | 0.076 | 0.970 | 0.573 | 0.968 | 0.902 |
| romav2 | raw | 0.945 | 0.876 | 0.519 | 0.904 | 0.781 | 0.948 | 0.941 |
| romav2 | crop | 0.956 | 0.869 | 0.485 | 0.918 | 0.779 | 0.956 | 0.957 |
| minima_roma | raw | 0.918 | 0.677 | 0.505 | 0.852 | 0.474 | 0.927 | 0.916 |
| minima_roma | crop | 0.924 | 0.628 | 0.599 | 0.866 | 0.492 | 0.927 | 0.921 |
| minima_loftr | raw | 0.616 | 0.556 | 0.148 | 0.833 | 0.609 | 0.781 | 0.890 |
| minima_loftr | crop | 0.824 | 0.876 | 0.231 | 0.917 | 0.596 | 0.923 | 0.825 |
| minima_sp_lg | raw | 0.640 | 0.734 | 0.379 | 0.607 | 0.622 | 0.895 | 0.928 |
| minima_sp_lg | crop | 0.836 | 0.961 | 0.422 | 0.905 | 0.625 | 0.968 | 0.854 |

## 3D. External Cross-Lab Transfer (AUROC for S1 / S1_border_guard)
| Backbone | Ext-55 (20px) SR / S1 AUC | Ext-58 (1%-diag) SR / S1 AUC | CrossModal-17 (1%-diag) SR / S1 AUC | NIST-41 (20px) SR / S1 AUC |
|---|---|---|---|---|
| ma_roma | 44/55 / 0.994 | 49/58 / 0.995 | 11/17 / 0.970 | 38/41 / 1.000 |
| matchanything | 9/55 / 0.836 | 12/58 / 0.795 | 0/17 / nan | 9/41 / 0.944 |
| romav2 | 43/55 / 0.996 | 46/58 / 0.998 | 5/17 / 0.983 | 41/41 / nan |
| minima_roma | 46/55 / 0.976 | 48/58 / 0.973 | 9/17 / 0.903 | 39/41 / 1.000 |
| minima_loftr | 42/55 / 0.960 | 45/58 / 0.957 | 5/17 / 0.783 | 40/41 / 1.000 |
| minima_sp_lg | 41/55 / 0.927 | 46/58 / 0.906 | 6/17 / 0.818 | 40/41 / 1.000 |
