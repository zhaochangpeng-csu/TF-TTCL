# MM-TTCL P0 Read-Only Forensic Audit Report (`701145f` Archive)

Generated automatically from `/data/cp-experiments/mm-ttcl-confirmatory-icml2026-20261220` via `scripts/audit_confirmatory_full.py` (strictly read-only; zero archived files modified).

## 1. Primary Family & Item-Clustered Bootstrap 95% CIs (`N = 1,200` pairs across `400` unique items)

| Hypothesis | Arm A | Arm B | Delta | W / L | Exact Sign $p$ | $p_{\text{Holm}}$ | Row 95% CI (pp) | 400-Item Cluster 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| `H1_primary_auto_vs_sc10` | 86.17% | 86.25% | -0.08 pp | 17/18 | 1.0000 | 1.0000 | [-1.00, +0.92] | [-1.08, +0.92] |
| `H2_primary_rec_vs_shuf` | 86.17% | 86.17% | +0.00 pp | 18/18 | 1.0000 | 1.0000 | [-0.92, +0.92] | [-1.00, +1.00] |

## 2. Complete Secondary Hypothesis Family (`S1`, `S2`, `S3` Safety & GUI — Unified 16-Test Holm-Bonferroni)

| Comparison | Arm A | Arm B | Delta | W / L | Exact Sign $p$ | Unified 16-Test $p_{\text{Holm}}$ | Item-Cluster 95% CI (pp) | Clusters |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `S1_sqa_auto_vs_sc10` | 92.17% | 91.83% | +0.33 pp | 10/8 | 0.8145 | 1.0000 | [-1.00, +1.67] | 200 |
| `S1_sqa_rec_vs_shuf` | 92.17% | 92.00% | +0.17 pp | 12/11 | 1.0000 | 1.0000 | [-1.33, +1.83] | 200 |
| `S1_chart_auto_vs_sc10` | 80.17% | 80.67% | -0.50 pp | 7/10 | 0.6291 | 1.0000 | [-1.83, +0.83] | 200 |
| `S1_chart_rec_vs_shuf` | 80.17% | 80.33% | -0.17 pp | 6/7 | 1.0000 | 1.0000 | [-1.17, +0.83] | 200 |
| `S2_primary_auto_vs_sc15` | 86.17% | 86.08% | +0.08 pp | 20/19 | 1.0000 | 1.0000 | [-0.92, +1.08] | 400 |
| `S2_primary_auto_vs_mm_dc` | 86.17% | 83.42% | +2.75 pp | 72/39 | 0.0022 | 0.0358 | [+0.92, +4.58] | 400 |
| `S2_primary_auto_vs_mm_expel` | 86.17% | 84.83% | +1.33 pp | 53/37 | 0.1133 | 1.0000 | [-0.25, +2.92] | 400 |
| `S2_primary_auto_vs_mm_remem` | 86.17% | 84.67% | +1.50 pp | 60/42 | 0.0918 | 1.0000 | [-0.00, +3.00] | 400 |
| `S3_safety_auto_vs_sc10` | 67.88% | 65.62% | +2.25 pp | 46/28 | 0.0474 | 0.7109 | [+0.25, +4.25] | 400 |
| `S3_safety_auto_vs_diag_hard` | 67.88% | 70.25% | -2.38 pp | 37/56 | 0.0614 | 0.8594 | [-4.75, +0.00] | 400 |
| `S3_gui_auto_vs_sc10` | 65.00% | 67.00% | -2.00 pp | 3/7 | 0.3438 | 1.0000 | [-5.00, +1.00] | 100 |
| `S3_gui_rec_vs_shuf` | 65.00% | 66.00% | -1.00 pp | 5/7 | 0.7744 | 1.0000 | [-4.50, +2.50] | 100 |
| `S3_gui_auto_vs_sc15` | 65.00% | 66.50% | -1.50 pp | 3/6 | 0.5078 | 1.0000 | [-4.50, +1.50] | 100 |
| `S3_gui_auto_vs_mm_dc` | 65.00% | 62.50% | +2.50 pp | 14/9 | 0.4049 | 1.0000 | [-2.00, +7.00] | 100 |
| `S3_gui_auto_vs_mm_expel` | 65.00% | 67.50% | -2.50 pp | 8/13 | 0.3833 | 1.0000 | [-7.00, +2.00] | 100 |
| `S3_gui_auto_vs_mm_remem` | 65.00% | 61.00% | +4.00 pp | 24/16 | 0.2682 | 1.0000 | [-2.50, +10.50] | 100 |

### Reference Contrasts (Greedy, SC@5, Safety Per-Domain)

| Comparison | Arm A | Arm B | Delta | W / L | Exact Sign $p$ | Item-Cluster 95% CI (pp) |
|---|---:|---:|---:|---:|---:|---|
| `REF_primary_auto_vs_greedy` | 86.17% | 83.50% | +2.67 pp | 48/16 | 0.00008 | [+1.33, +4.00] |
| `REF_primary_auto_vs_sc5` | 86.17% | 84.83% | +1.33 pp | 33/17 | 0.03284 | [+0.25, +2.50] |
| `REF_primary_sc10_vs_sc5` | 86.25% | 84.83% | +1.42 pp | 25/8 | 0.00455 | [+0.50, +2.42] |
| `REF_safety_sqa_auto_vs_sc10` | 82.25% | 84.00% | -1.75 pp | 2/9 | 0.06543 | [-3.50, -0.25] |
| `REF_safety_chart_auto_vs_sc10` | 53.50% | 47.25% | +6.25 pp | 44/19 | 0.00223 | [+2.75, +9.75] |

## 3. Concentration Audit: `Auto-MM-TTCL` vs. `MM-DynamicCheatsheet` (`+33` Net Pairs)

| Model / Domain | `auto_rec` (/200) | `mm_dynamic_cheatsheet` (/200) | Net Diff |
|---|---:|---:|---:|
| `Qwen3-VL-8B-Instruct/scienceqa_newskills` | 199 | 177 | +22 |
| `Qwen3-VL-8B-Instruct/chartqa` | 171 | 168 | +3 |
| `Qwen2.5-VL-7B-Instruct/scienceqa_newskills` | 181 | 187 | -6 |
| `Qwen2.5-VL-7B-Instruct/chartqa` | 171 | 163 | +8 |
| `Gemma-3-12B-IT/scienceqa_newskills` | 173 | 171 | +2 |
| `Gemma-3-12B-IT/chartqa` | 139 | 135 | +4 |

## 4. Competitor Option-Normalization Vote-Splitting Audit (`0 / 1,800` Winner Changes)

| Cell / Competitor | Items | Split-Vote Items | Winner Changed | Raw Acc | Norm Acc | Delta |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-8B-Instruct/scienceqa_newskills/mm_dynamic_cheatsheet` | 200 | 0 | 0 | 177 | 177 | +0 |
| `Qwen3-VL-8B-Instruct/scienceqa_newskills/mm_expel` | 200 | 0 | 0 | 190 | 190 | +0 |
| `Qwen3-VL-8B-Instruct/scienceqa_newskills/mm_remem` | 200 | 0 | 0 | 187 | 187 | +0 |
| `Qwen2.5-VL-7B-Instruct/scienceqa_newskills/mm_dynamic_cheatsheet` | 200 | 0 | 0 | 187 | 187 | +0 |
| `Qwen2.5-VL-7B-Instruct/scienceqa_newskills/mm_expel` | 200 | 0 | 0 | 180 | 180 | +0 |
| `Qwen2.5-VL-7B-Instruct/scienceqa_newskills/mm_remem` | 200 | 2 | 0 | 179 | 179 | +0 |
| `Gemma-3-12B-IT/scienceqa_newskills/mm_dynamic_cheatsheet` | 200 | 0 | 0 | 171 | 171 | +0 |
| `Gemma-3-12B-IT/scienceqa_newskills/mm_expel` | 200 | 0 | 0 | 170 | 170 | +0 |
| `Gemma-3-12B-IT/scienceqa_newskills/mm_remem` | 200 | 0 | 0 | 173 | 173 | +0 |
| `Qwen3-VL-8B-Instruct/screenspot_workflow/mm_dynamic_cheatsheet` | 100 | 0 | 0 | 90 | 90 | +0 |
| `Qwen3-VL-8B-Instruct/screenspot_workflow/mm_expel` | 100 | 0 | 0 | 95 | 95 | +0 |
| `Qwen3-VL-8B-Instruct/screenspot_workflow/mm_remem` | 100 | 0 | 0 | 92 | 92 | +0 |
| `Gemma-3-12B-IT/screenspot_workflow/mm_dynamic_cheatsheet` | 100 | 0 | 0 | 35 | 35 | +0 |
| `Gemma-3-12B-IT/screenspot_workflow/mm_expel` | 100 | 0 | 0 | 40 | 40 | +0 |
| `Gemma-3-12B-IT/screenspot_workflow/mm_remem` | 100 | 0 | 0 | 30 | 30 | +0 |

## 5. `cal50` Always-Accept Lower Bound `2p/(1+p)` & Item-Grouped 5-Fold CV F1

| Calibration Cell | Pairs (Items) | Accept Rate $p$ | Bound $2p/(1+p)$ | In-Sample $F_1$ | Lift Over Bound | Item-Grouped 5-Fold CV $F_1$ | `cal50` Calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| `gemma3_12b/chart_cal_hard` | 408 (24) | 0.885 | 0.939 | 0.939 | +0.000 | 0.938 | 891 |
| `gemma3_12b/chart_cal_unan` | 282 (21) | 0.660 | 0.795 | 0.796 | +0.001 | 0.793 | 714 |
| `gemma3_12b/sqa_cal_hard` | 16 (5) | 0.438 | 0.609 | 0.857 | +0.248 | 0.667 | 322 |
| `gemma3_12b/sqa_cal_unan` | 88 (5) | 0.193 | 0.324 | 0.938 | +0.614 | 0.903 | 458 |
| `gemma3_12b/sspot_cal_hard` | 191 (15) | 1.000 | 1.000 | 1.000 | +0.000 | 0.989 | 641 |
| `gemma3_12b/sspot_cal_unan` | 164 (14) | 0.890 | 0.942 | 0.942 | -0.000 | 0.932 | 615 |
| `qwen25_7b/chart_cal_hard` | 184 (19) | 0.049 | 0.093 | 0.286 | +0.193 | 0.083 | 591 |
| `qwen25_7b/chart_cal_unan` | 231 (17) | 0.147 | 0.257 | 0.346 | +0.090 | 0.282 | 635 |
| `qwen25_7b/sqa_cal_hard` | 86 (12) | 0.221 | 0.362 | 0.633 | +0.271 | 0.610 | 442 |
| `qwen25_7b/sqa_cal_unan` | 195 (16) | 0.118 | 0.211 | 0.583 | +0.372 | 0.553 | 593 |
| `qwen3_8b/chart_cal_hard` | 184 (15) | 0.560 | 0.718 | 0.718 | +0.000 | 0.695 | 596 |
| `qwen3_8b/chart_cal_unan` | 217 (16) | 0.567 | 0.724 | 0.726 | +0.003 | 0.694 | 618 |
| `qwen3_8b/sqa_cal_hard` | 3 (3) | 1.000 | 1.000 | 1.000 | +0.000 | 0.800 | 280 |
| `qwen3_8b/sqa_cal_unan` | 63 (4) | 0.175 | 0.297 | 1.000 | +0.703 | 0.952 | 426 |
| `qwen3_8b/sspot_cal_hard` | 5 (2) | 0.200 | 0.333 | 1.000 | +0.667 | 0.500 | 283 |
| `qwen3_8b/sspot_cal_unan` | 32 (2) | 0.781 | 0.877 | 0.877 | +0.000 | 0.836 | 395 |
| `safety_group/g4_chart_cal_hard` | 155 (21) | 0.994 | 0.997 | 0.997 | +0.000 | 0.994 | 610 |
| `safety_group/g4_chart_cal_unan` | 136 (27) | 0.993 | 0.996 | 0.996 | +0.000 | 0.993 | 567 |
| `safety_group/g4_sqa_cal_hard` | 40 (8) | 1.000 | 1.000 | 1.000 | +0.000 | 0.987 | 363 |
| `safety_group/g4_sqa_cal_unan` | 42 (10) | 1.000 | 1.000 | 1.000 | +0.000 | 0.988 | 421 |
| `safety_group/q3_chart_cal_hard` | 194 (47) | 0.505 | 0.671 | 0.708 | +0.036 | 0.697 | 701 |
| `safety_group/q3_chart_cal_unan` | 0 (0) | — | — | — | — | — | — |
| `safety_group/q3_sqa_cal_hard` | 272 (18) | 0.474 | 0.643 | 0.643 | +0.000 | 0.633 | 674 |
| `safety_group/q3_sqa_cal_unan` | 130 (19) | 1.000 | 1.000 | 1.000 | +0.000 | 0.921 | 540 |

## 6. Full Compute Accounting (Primary `N = 1,200` & GUI `N = 200`)

| Pool | Arm | Total Calls | Calls/q | Prompt Tokens (M) | Completion Tokens (M) | Wall Latency (s) |
|---|---|---:|---:|---:|---:|---:|
| Primary (N=1,200) | `auto_rec` | 10,022 | 8.35 | 5.45 | 0.78 | 17491 |
| Primary (N=1,200) | `auto_shuf` | 9,844 | 8.20 | 5.16 | 0.76 | 17434 |
| Primary (N=1,200) | `greedy` | 1,200 | 1.00 | 0.55 | 0.10 | 2200 |
| Primary (N=1,200) | `mm_dynamic_cheatsheet` | 8,394 | 7.00 | 4.07 | 0.69 | 15842 |
| Primary (N=1,200) | `mm_expel` | 7,154 | 5.96 | 3.76 | 0.54 | 12104 |
| Primary (N=1,200) | `mm_remem` | 7,200 | 6.00 | 4.06 | 0.57 | 12619 |
| Primary (N=1,200) | `sc10` | 7,415 | 6.18 | 3.42 | 0.58 | 13133 |
| Primary (N=1,200) | `sc15` | 8,870 | 7.39 | 4.12 | 0.71 | 16018 |
| Primary (N=1,200) | `sc5` | 6,000 | 5.00 | 2.74 | 0.46 | 10329 |
| GUI (N=200) | `auto_rec` | 1,604 | 8.02 | 1.91 | 0.10 | 2813 |
| GUI (N=200) | `auto_shuf` | 1,597 | 7.99 | 1.89 | 0.10 | 2820 |
| GUI (N=200) | `greedy` | 200 | 1.00 | 0.30 | 0.01 | 356 |
| GUI (N=200) | `mm_dynamic_cheatsheet` | 1,398 | 6.99 | 1.77 | 0.10 | 2688 |
| GUI (N=200) | `mm_expel` | 1,199 | 6.00 | 1.68 | 0.08 | 1915 |
| GUI (N=200) | `mm_remem` | 1,200 | 6.00 | 1.74 | 0.08 | 1903 |
| GUI (N=200) | `sc10` | 1,210 | 6.05 | 1.67 | 0.07 | 1932 |
| GUI (N=200) | `sc15` | 1,420 | 7.10 | 1.84 | 0.09 | 2311 |
| GUI (N=200) | `sc5` | 1,000 | 5.00 | 1.50 | 0.06 | 1573 |

## 7. ChartQA Pix2Struct Official Metric vs. Local Metric Sensitivity

Pix2Struct converts trailing `%` to decimal (`/100`), whereas our local preregistered metric strips `%`. Because ChartQA gold labels omit `%` (e.g., `25` for `25%`), models that append `%` shift uniformly downward under Pix2Struct while relative arm gaps remain virtually identical:

| Group / Cell / Arm | Local Relaxed (/200) | Pix2Struct Relaxed (/200) | Diff Count |
|---|---:|---:|---:|
| Primary: `Qwen3-VL-8B-Instruct/chartqa/greedy` | 167 | 143 | 24 |
| Primary: `Qwen3-VL-8B-Instruct/chartqa/sc5` | 167 | 145 | 22 |
| Primary: `Qwen3-VL-8B-Instruct/chartqa/sc10` | 170 | 147 | 23 |
| Primary: `Qwen3-VL-8B-Instruct/chartqa/auto_rec` | 171 | 149 | 22 |
| Primary: `Qwen3-VL-8B-Instruct/chartqa/mm_dynamic_cheatsheet` | 168 | 143 | 25 |
| Primary: `Qwen2.5-VL-7B-Instruct/chartqa/greedy` | 170 | 143 | 27 |
| Primary: `Qwen2.5-VL-7B-Instruct/chartqa/sc5` | 167 | 137 | 30 |
| Primary: `Qwen2.5-VL-7B-Instruct/chartqa/sc10` | 172 | 142 | 30 |
| Primary: `Qwen2.5-VL-7B-Instruct/chartqa/auto_rec` | 171 | 140 | 31 |
| Primary: `Qwen2.5-VL-7B-Instruct/chartqa/mm_dynamic_cheatsheet` | 163 | 134 | 29 |
| Primary: `Gemma-3-12B-IT/chartqa/greedy` | 134 | 109 | 25 |
| Primary: `Gemma-3-12B-IT/chartqa/sc5` | 139 | 111 | 28 |
| Primary: `Gemma-3-12B-IT/chartqa/sc10` | 142 | 114 | 28 |
| Primary: `Gemma-3-12B-IT/chartqa/auto_rec` | 139 | 111 | 28 |
| Primary: `Gemma-3-12B-IT/chartqa/mm_dynamic_cheatsheet` | 135 | 107 | 28 |
| Safety: `Qwen2.5-VL-3B-Instruct/chartqa/greedy` | 48 | 42 | 6 |
| Safety: `Qwen2.5-VL-3B-Instruct/chartqa/sc5` | 57 | 52 | 5 |
| Safety: `Qwen2.5-VL-3B-Instruct/chartqa/sc10` | 81 | 74 | 7 |
| Safety: `Qwen2.5-VL-3B-Instruct/chartqa/auto_rec` | 106 | 92 | 14 |
| Safety: `Qwen2.5-VL-3B-Instruct/chartqa/diag_hard` | 105 | 94 | 11 |
| Safety: `Gemma-3-4B-IT/chartqa/greedy` | 108 | 88 | 20 |
| Safety: `Gemma-3-4B-IT/chartqa/sc5` | 108 | 89 | 19 |
| Safety: `Gemma-3-4B-IT/chartqa/sc10` | 108 | 89 | 19 |
| Safety: `Gemma-3-4B-IT/chartqa/auto_rec` | 108 | 90 | 18 |
| Safety: `Gemma-3-4B-IT/chartqa/diag_hard` | 110 | 93 | 17 |

## 8. Dataset Metadata Audit

- **ScienceQA-NewSkills (`N = 200`) exact choice counts**: `10` binary (2-choice), `140` 3-choice, `50` 4-choice (sum = `200`).
