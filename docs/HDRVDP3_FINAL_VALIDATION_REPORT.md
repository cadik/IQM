# HDR-VDP-3 v3.0.7 — Final Validation Report

**Project:** Image Quality Metrics (IQM) — Vulkan GPU implementation
**Date:** 9 December 2026
**Status:** Quality-score parity demonstrated; one documented C_map exception; supervisor acceptance pending.

## 1. Objective and scope

The objective is to reproduce the official HDR-VDP-3 v3.0.7 quality-mode outputs using a Vulkan GPU implementation, rather than to modify or recalibrate the metric. This report covers the tested HDR quality path only. It does not establish acceptance of other HDR-VDP-3 modes, arbitrary resolutions, or every possible input.

## 2. Experimental protocol

The selected public LIVE HDR subset contains three source scenes (Bonfire, CargoBoat and football1), each with nine distorted video encodings. Frames were sampled every 30 frames, yielding 513 reference/distorted pairs across 27 videos. Reference frames have resolution 3840 × 2160. The encodings are 4k_15M, 4k_6M, 4k_3M, 1080p_9M, 1080p_6M, 1080p_1M, 720p_4.6M, 720p_2.6M and 540p_2.2M.

The configured GPU profile is `live-full-gpu`, with `pq-bt2020-rgb16` input encoding and 62.729130063099447 pixels per degree. The reference workflow uses the official v3.0.7 implementation in GNU Octave 11.3.0. The configured preprocessing includes RGB16 frame extraction, PQ conversion, BT.2020 colour representation and resizing of distorted images to reference geometry. The reference exporter uses the configured HDR display/viewing parameters (2000 cd/m² peak, 200 lux ambient illumination and 0.005 reflectivity). Exact equivalence to the unpublished challenge evaluation inputs is not established.

The consolidated audit combines historical MAP118/MAP122 evidence, one MAP125A pilot case and 341 main-run cases. It preserves recorded acceptance decisions rather than retroactively changing their criteria. The main FINAL04–06 comparison uses absolute and relative tolerances of 1e-12, except for C_map, for which the absolute tolerance is 1e-11; Q and Q_JOD additionally require bitwise equality. Historical comparison policies may differ. These thresholds are project acceptance criteria, not thresholds established by the paper; supervisor approval remains pending.

## 3. Numerical results

All 513 cases and all 3,591 output comparisons were included in the consolidated audit, with no record-processing issues. 512 cases passed every recorded output criterion; one case failed C_map acceptance. The other six outputs passed for every case.

| Output | Passed / tested | Bitwise-exact elements | Total elements | Max absolute error | Pooled RMSE |
|---|---:|---:|---:|---:|---:|
| Q | 513/513 | 513 | 513 | 0 | 0 |
| Q_JOD | 513/513 | 513 | 513 | 0 | 0 |
| P_det | 513/513 | 113 | 513 | 7.771561172376096e-16 | 2.0068778639703038e-16 |
| S_max | 513/513 | 215 | 513 | 1.1641532182693481e-10 | 6.321183916123043e-12 |
| C_max | 513/513 | 205 | 513 | 1.1641532182693481e-10 | 1.03155069825738e-11 |
| P_map | 513/513 | 2473068585 | 4255027200 | 2.6978419498391304e-13 | 1.9473719291513415e-16 |
| C_map | 512/513 | 4255022422 | 4255027200 | 2.4586357949551996e-10 | 2.2168545527678638e-14 |

Pooled RMSE is the square root of the element-count-weighted mean of squared per-case RMSE values. Across both maps, 8,510,054,400 elements were compared. P_map has zero recorded tolerance violations; C_map has 560. The case acceptance rate is 99.8051%; the output-comparison acceptance rate is 99.9722%. These are acceptance rates, not percentages of implementation completeness.

## 4. Documented numerical exception

Case: `4k_6M_football1_frame0150`. The C_map comparison has 4,778 bitwise mismatches among 8,294,400 elements, including 560 tolerance violations. The maximum absolute error is 2.4586357949551996e-10 and the case RMSE is 5.0210654521420661e-13. The discrepancy was reproduced in a repeat run. Q and Q_JOD remain bitwise identical, and the other output comparisons pass. The root cause is not established. The failed case is retained as a failure; no further tolerance relaxation is applied to make it pass.

A separate earlier transient failure in `1080p_1M_golf2_frame0060`, outside the selected 27-video scope, passed on rerun. Its cause remains unexplained and it is not evidence of deterministic correctness outside the selected scope.

## 5. Video-level evaluation

Frame scores were averaged per video. Direct Pearson (PLCC), Spearman (SRCC) and Kendall tau-b (KRCC) correlations with bright and dark MOS were computed for all 27 videos. No fitted score remapping is used in this audit. GPU and reference values are identical at the reported precision in every comparison.

| Score | MOS | PLCC | SRCC | KRCC |
|---|---|---:|---:|---:|
| Q | Bright | 0.9177391789684668 | 0.9346764346764347 | 0.7948717948717948 |
| Q | Dark | 0.9142122297463117 | 0.9102564102564102 | 0.7606837606837606 |
| Q_JOD | Bright | 0.901650976899503 | 0.9352869352869353 | 0.8005698005698005 |
| Q_JOD | Dark | 0.9014996415280639 | 0.9114774114774115 | 0.7663817663817664 |

These results demonstrate preservation of reference quality predictions on the selected subset, not independent reproduction of the published paper's exact benchmark results. The identity of the paper's evaluation set has not been confirmed.

## 6. GPU execution evidence

| Check | Direct PASS | Historical record | Unverified | FAIL |
|---|---:|---:|---:|---:|
| Execution scope | 342 | 171 | 0 | 0 |
| Vulkan validation | 341 | 171 | 1 | 0 |
| Reference completion | 341 | 171 | 1 | 0 |

The audited execution-scope records check resident production execution, absence of CPU FFT provider creation, CPU quality evaluation, CPU pooling and CPU final-score mapping, and absence of the specified SP0 and mutual-masking host readbacks. Host-side decoding, fixed geometry/parameter preparation, dispatch orchestration and final output readback are permitted. These records support the full-GPU quality-path claim within the tested scope; they are not exhaustive independent instrumentation of every operation.

The two unverified checks concern the same MAP125A pilot case. Its historical pilot summary records successful execution, reference completion and clean enabled Vulkan validation, but the consolidated audit did not independently verify the corresponding original logs. Historical records must not be counted as newly verified PASS results.

## 7. Reproducibility and evidence inventory

Repository-relative evidence paths:

- `validation/FINAL02_ACCEPTANCE/all_cases.csv` — case manifest.
- `validation/FINAL02_ACCEPTANCE/previous_pass_cases.csv` — historical case manifest.
- `validation/MAP118_CONSOLIDATED_20261207/per_field_comparison.csv` — historical numerical comparisons.
- `validation/MAP122_FINAL_ACCEPTANCE/final_execution_audit.csv` — historical execution audit.
- `validation/MAP125A_720P_PILOT/720p_2.6M_Bonfire_frame0030/comparison.json` — pilot numerical evidence.
- `validation/MAP125A_720P_PILOT/pilot_summary.csv` — pilot execution evidence.
- `validation/FINAL03_MAIN/` — main-run comparisons, receipts, logs and dependency pin manifests.
- `validation/audit_FINAL07_09_R3.py` — consolidated audit script.
- `validation/FINAL07_09_AUDIT_20261209_095416/` — final consolidated results, including summary, per-case/per-field tables, video scores and correlations.

From the repository root, the consolidated audit can be repeated without recomputing the metric:

```powershell
$python = Join-Path $env:LOCALAPPDATA "Programs\Python\Python311\python.exe"
& $python -u ".\validation\audit_FINAL07_09_R3.py"
```

This produces a new timestamped audit directory. Preserve the original evidence and failed-case artifacts. The command assumes the existing local validation environment and evidence files remain available.

## 8. Limitations and acceptance decision

- Historical execution records were exported, not independently revalidated by R3.
- Discarded successful raw maps cannot be independently rehashed.
- Historical comparison policies may differ; recorded acceptance is preserved.
- Dependency pin digests were checked against receipts, but all dependency files were not rehashed during R3.
- The selected public 27-video subset is not proven identical to the paper's test set.
- One reproducible C_map exception remains; strict all-output acceptance has not been achieved.
- General-resolution support, other metric modes, performance benchmarking and final repository integration are outside this report's demonstrated acceptance scope.

**Proposed status:** `QUALITY_SCORE_PARITY_PASS_WITH_DOCUMENTED_C_MAP_EXCEPTION`.

The tested Vulkan quality path reproduces all 513 Q and Q_JOD outputs bitwise and preserves the reference's video-level correlations on the selected subset. The evidence supports submission for supervisor review, with the C_map exception and audit limitations explicitly disclosed. Final acceptance, tolerance approval and repository integration remain pending.

## 9. References

- HDR-VDP-3 paper: https://arxiv.org/abs/2304.13625
- Official HDR-VDP-3 v3.0.7 reference implementation (local pinned distribution).
- Consolidated R3 audit output, 9 December 2026, and the evidence inventory above.

*Report provenance: prepared from the supplied R3 console output and previously reported validation evidence. Local repository files and original raw outputs were not independently inspected during preparation of this report.*

## 10. Clean production build and regression

<!-- HDRVDP3_FINAL10C_REGRESSION -->

- Runtime SHA-256 parity: 83/83 files.
- Regression cases: 3/3 PASS.
- Numerical output fields: 21/21 PASS.
- GPU execution scope: 3/3 PASS.
- Vulkan validation log checks: 3/3 PASS.
- Original validated executable preserved.

| Case | GPU seconds | Q | Q_JOD | Result |
|---|---:|---:|---:|---|
| 1080p_1M_CenterPanorama_frame0000 | 26.2624999 | 5.295495986938477 | 6.218813419342041 | 7/7 PASS |
| 4k_15M_Bonfire_frame0000 | 28.3076169 | 7.535614490509033 | 8.3485689163208 | 7/7 PASS |
| 540p_2.2M_Bonfire_frame0000 | 26.2998929 | 7.032958984375 | 7.905191421508789 | 7/7 PASS |

Q, Q_JOD and C_map are bitwise exact in all three regression cases.
All three cases use 4K reference geometry.
Historical input and reference hash identity was not established for the 540p case.
The 540p case passed against newly generated official reference outputs.

Evidence:
- validation/FINAL10C_CLEAN_BUILD_20261209_100620/
- validation/FINAL10C2_SMOKE_20261209_101824_769/
- validation/FINAL10C3_R1_SMOKE_20261209_102117_007/

The original 513-case evaluation and its C_map exception remain unchanged.
Independent fresh-checkout reproduction remains pending.
