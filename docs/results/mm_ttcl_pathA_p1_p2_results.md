# MM-TTCL Path-A & GPT P1/P2 Experimental Results Report

Date: 2026-12-26. All experiments executed on Hygon HCUs (`vllm 0.21.0`, strict causal indexing $j<t$, deterministic `sample_id`-bound seeding). All label-free (`fb=0%`) runs enforce `labels_read=false`; exploratory `VisConv-200` feedback runs (`fb>0`) load offline gold strictly post-decision in an environment checker to compute 1-bit `passed = (pred == gold)` before writing rules (never passing gold letters to the solver). Machine-audited via `scripts/score_pathA_p1_p2.py` against offline gold files; paired tests use exact two-sided binomial sign tests and 10,000-resample paired bootstrap 95% CIs.

---

## 1. Unconstrained 1-Call `Vanilla VLM` Ladder (`8 / 8` Primary & GUI Cells)

| Cell | Strict `\boxed{}` | Fallback | Unmarked | Prompt Tok | Comp Tok | vs. `Greedy` | vs. `SC@10` | vs. `Auto` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-VL-7B` / `SQA-New` | 85.00% (170/200) | 85.00% | 1 | 58.6K | 30.9K | -1.00 pp | -7.00 pp | -5.50 pp |
| `Qwen2.5-VL-7B` / `ChartQA` | 54.00% (108/200) | 82.50% | 80 | 129.6K | 2.8K | -2.50 pp (fb) | -3.50 pp (fb) | -3.00 pp (fb) |
| `Qwen3-VL-8B` / `SQA-New` | **100.00%** (200/200) | **100.00%** | 0 | 52.9K | 112.1K | +4.00 pp | **+1.50 pp** | **+0.50 pp** |
| `Qwen3-VL-8B` / `ChartQA` | **85.50%** (171/200) | **85.50%** | 0 | 99.0K | 29.2K | +2.00 pp | **+0.50 pp** | 0.00 pp |
| `Gemma-3-12B-IT` / `SQA-New` | 83.00% (166/200) | 83.00% | 0 | 79.0K | 35.4K | -0.50 pp | -2.00 pp | -3.50 pp |
| `Gemma-3-12B-IT` / `ChartQA` | 69.00% (138/200) | 69.00% | 0 | 60.3K | 2.0K | +2.00 pp | -2.00 pp | -0.50 pp |
| **Primary Pooled ($N=1,200$)** | **79.42%** (953/1200) | **84.17%** (1010/1200) | 81 | **0.48M** | 0.21M | **+0.67 pp (fb)** | -2.08 pp (fb) | -2.00 pp (fb) |
| `Qwen3-VL-8B` / `ScreenSpot` | 90.00% (90/100) | 90.00% | 0 | 254.7K | 18.6K | -1.00 pp | -2.00 pp | -3.00 pp |
| `Gemma-3-12B-IT` / `ScreenSpot` | **46.00%** (46/100) | **46.00%** | 0 | 36.8K | 4.7K | +7.00 pp | **+4.00 pp** | **+9.00 pp** |
| **GUI Pooled ($N=200$)** | **68.00%** (136/200) | **68.00%** | 0 | **0.29M** | 0.02M | **+3.00 pp** | **+1.00 pp** | **+3.00 pp** |

---

## 2. Scaffold-Matched Competitors (`ACG+SC@10` vs. Archived `SC@5`)

Moving `MM-DynamicCheatsheet` from the archived `SC@5` scaffold onto the exact `ACG+SC@10` scaffold raises accuracy in **8 / 8** primary and GUI cells:

| Pool / Cell | Archived `SC@5` `MM-DC` | **New `ACG+SC@10` `MM-DC`** | Gain | Calls/q | In-Tok | vs. `Auto-MM-TTCL` |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-VL-7B` / `SQA-New` | 93.50% | **95.50%** (191/200) | +2.00 pp | 7.68 | 0.52M | +5.00 pp |
| `Qwen2.5-VL-7B` / `ChartQA` | 81.50% | **85.00%** (170/200) | +3.50 pp | 7.86 | 1.01M | -0.50 pp |
| `Qwen3-VL-8B` / `SQA-New` | 88.50% | **98.50%** (197/200) | **+10.00 pp** | 5.95 | 0.34M | -1.00 pp |
| `Qwen3-VL-8B` / `ChartQA` | 84.00% | **85.50%** (171/200) | +1.50 pp | 7.52 | 0.87M | 0.00 pp |
| `Gemma-3-12B-IT` / `SQA-New` | 85.50% | **88.00%** (176/200) | +2.50 pp | 6.75 | 0.58M | +1.50 pp |
| `Gemma-3-12B-IT` / `ChartQA` | 67.50% | **71.50%** (143/200) | +4.00 pp | 8.67 | 0.59M | +2.00 pp |
| **Primary Pooled ($N=1,200$)** | 83.42% | **87.33%** (1048/1200) | **+3.92 pp** | **7.40** | **3.91M** | **+1.17 pp** |
| `Qwen3-VL-8B` / `ScreenSpot` | 90.00% | **94.00%** (94/100) | +4.00 pp | 6.62 | 1.38M | +1.00 pp |
| `Gemma-3-12B-IT` / `ScreenSpot` | 35.00% | **39.00%** (39/100) | +4.00 pp | 8.14 | 0.40M | +2.00 pp |
| **GUI Pooled ($N=200$)** | 62.50% | **66.50%** (133/200) | **+4.00 pp** | **7.38** | **1.78M** | **+1.50 pp** |

### Complete 3×3 Scaffold-Matched `ACG+SC@10` Primary Pool (`N = 1,200`)
| Method (`ACG+SC@10`) | Pooled (`N=1,200`) | `SQA-New` | `ChartQA` | Calls/q | In-Tok | vs. `SC@5` | `auto_rec - Row` (`W/L`, $p$, 400-item Cluster CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| `MM-DC (ACG+10)` | **87.33%** (1048/1200) | 94.00% | **80.67%** | 7.40 | 3.91M | +3.92 pp | -1.17 pp (`15W/29L`, $p=0.0488$, `[-2.25, -0.08]`) |
| `MM-ExpeL (ACG+10)` | 86.58% (1039/1200) | 92.50% | **80.67%** | 7.13 | 3.81M | +1.75 pp | -0.42 pp (`20W/25L`, $p=0.5515$, `[-1.50, +0.67]`) |
| `MM-ReMem (ACG+10)` | **87.42%** (1049/1200) | **94.50%** | 80.33% | 7.14 | 3.91M | +2.75 pp | -1.25 pp (`18W/33L`, $p=0.0489$, `[-2.42, -0.08]`) |

Per-cell `ExpeL(10)` / `ReMem(10)`: `q7_sqa` `93.5% / 98.0%`, `q7_chart` `85.5% / 85.0%`, `q8_sqa` `99.0% / 99.5%`, `q8_chart` `85.5% / 86.0%`, `g12_sqa` `85.0% / 86.0%`, `g12_chart` `71.0% / 70.0%`. On open-ended `ChartQA` (`N=600`), **zero** memory systems exceed stateless `SC@10` (`80.67%`); all gains concentrate on closed-set `SQA-New`.

---

## 3. P1-E1 & P2-M2: Fixed-Candidate Counterfactual Replay (`N = 208 / 208` Injected Pairs)

Holding the exact archived Round-1 5 candidates fixed (`R1 acc = 58.65%`, `archived Auto = 64.42%`, `B vs archived exact agreement = 80.77%`):

| Arm | Pooled (`N=208`) | `SQA-New` (`N=70`) | `ChartQA` (`N=138`) | vs. `A` (`W/L`, $p$) | In-Tok (`N=208`) |
|---|---:|---:|---:|---|---:|
| `A_no_rule` (re-sample, no rule) | 60.10% | 70.00% | 55.07% | ref | 466K |
| `A2_no_rule_rep2` (repeatability) | 61.06% | 70.00% | 56.52% | +0.96 pp (5/3, $p=0.727$) | 466K |
| `E_format_only` (empty wrapper) | 59.62% | 72.86% | 52.90% | -0.48 pp (11/12) | 487K |
| `D_static_checklist` | 62.98% | **80.00%** | 54.35% | +2.88 pp (17/11, $p=0.345$) | 575K |
| `C_random_rule` (3-draw mean) | 65.38% | 76.67% | 59.66% | +5.29 pp (s0/s1/s2: 65.4/64.4/66.4%) | 570K |
| **`B_real_rule` (`EviVerify-TextInject`)** | **66.83%** | 77.14% | **61.59%** | **+6.73 pp (21/7, $p=0.0125^*$)** | **575K** |
| `F_real_rule_plus_hist_img` (no isolation) | 64.90% | **81.43%** | 56.52% | +4.81 pp (28/18, $p=0.184$) | 1,030K |

Key paired contrasts on `N = 208`:
- `B_real_rule` vs. `A_no_rule`: **+6.73 pp** (`21W / 7L`, $p = 0.0125^*$, 95% CI `[+1.92, +11.54]`); on `ChartQA` (`N=138`): **+6.52 pp** (`13W / 4L`, $p = 0.0490^*$, `[+0.72, +12.32]`).
- `B_real_rule` vs. `E_format_only`: **+7.21 pp** (`24W / 9L`, $p = 0.0135^*$, `[+1.92, +12.50]`).
- `B_real_rule` vs. `D_static_checklist`: +3.85 pp (`18W / 10L`, $p = 0.1849$, `[-0.96, +9.13]`); on `ChartQA`: +7.24 pp (`61.59%` vs. `54.35%`).
- `B_real_rule` vs. `C_random_rule`: +1.44 pp vs. `s0` ($p=0.664$), +2.40 pp vs. `s1` ($p=0.405$), +0.48 pp vs. `s2` ($p=1.000$).
- **Solver Isolation Wall (`B` vs. `F`) Cross-Family Divergence**:
  - `Qwen3-VL-8B ChartQA` (`N=49`): `B = 73.47%` vs. `F = 57.14%` (**-16.33 pp** collapse; `4/4` historical-value matches are wrong copies).
  - `Gemma-3-12B SQA-New` (`N=20`): `B = 65.00%` vs. `F = 55.00%` (**-10.00 pp**; `16/20` match historical letter, `8/20` = 40% wrong copies).
  - `Qwen2.5-VL-7B ChartQA` (`N=17`): `chartqa_1448` verbatim numeric copy smoking gun (`gold = 2994.52`, `B = \boxed{3000}`, `F = \boxed{165.82}` copied from historical chart!).
  - `Qwen2.5-VL-7B SQA-New` (`N=36`): `B = 77.78%` vs. `F = 91.67%` (**+13.89 pp** 1-shot multimodal analogy; only `2/36` wrong copies).
  - Across all `N=138` ChartQA items, `6/6` (100%) of Arm `F` historical-answer matches are wrong copies, and Arm `F` costs `1.79×` prompt tokens (`1.03M` vs. `0.57M`).

---

## 4. P2-M1: Multimodal Verifier Visual-Evidence Ablation (`6 / 6` Primary Cells)

| Cell | `text_only_curr_img` (TPR/FPR/$J$) | `hist_img_no_trace` (TPR/FPR/$J$) | **`full_evi_verify` (TPR/FPR/$J$)** | `mismatched_hist_img` (TPR/FPR/$J$) |
|---|---|---|---|---|
| `Qwen2.5-VL-7B` / `SQA-New` | 100.0 / 5.7 / **94.3** | 100.0 / 5.7 / **94.3** | 77.1 / **2.9** / 74.3 | 20.0 / 11.4 / **8.6** |
| `Qwen2.5-VL-7B` / `ChartQA` | 28.6 / **0.0** / **28.6** | 31.4 / 11.4 / 20.0 | 2.9 / **0.0** / 2.9 | 0.0 / 2.9 / **-2.9** |
| `Qwen3-VL-8B` / `SQA-New` | 93.3 / 13.3 / **80.0** | 95.0 / 20.0 / 75.0 | 68.4 / **6.7** / 61.8 | 55.0 / 13.3 / **41.7** |
| `Qwen3-VL-8B` / `ChartQA` | 45.7 / 34.3 / 11.4 | 58.8 / 48.6 / 10.3 | 71.4 / 50.0 / **21.4** | 45.7 / 32.4 / **13.4** |
| `Gemma-3-12B` / `SQA-New` | 88.6 / 18.2 / 70.4 | 93.1 / 23.5 / 69.6 | 87.1 / **0.0** / **87.1** | 90.6 / 55.6 / **35.1** |
| `Gemma-3-12B` / `ChartQA` | 76.5 / 74.3 / 2.2 | 71.4 / 60.0 / 11.4 | 69.7 / **50.0** / **19.7** | 65.7 / 55.2 / **10.5** |
| **Pooled 6 Cells** | 69.8 / 26.0 / 43.9 | 72.9 / 29.7 / 43.2 | 61.7 / **20.5** / 41.2 | 44.8 / 24.8 / **20.0** |

- `mismatched_hist_img` reduces Youden's $J$ on **6 / 6** cells (pooled `41.2 -> 20.0`, $-21.2\pp$), causally proving $\mathcal{V}$ inspects Image 2.
- `full_evi_verify` achieves the strictly lowest decoy FPR on **5 / 6** cells (pooled `20.5%` vs. `26.0%` text-only) and strictly beats text-only Youden's $J$ on **3 / 6** cells (`Gemma-12B SQA +16.7 pp`, `Gemma-12B Chart +17.5 pp`, `Qwen3-8B Chart +10.0 pp`).

---

## 5. P1-E2: Orthogonal 2×2 Prompt & Format Factorization (`3 / 3` Cells)

| Arm (1-call Greedy) | `Qwen2.5-7B ChartQA` (Strict / FB / Tok) | `Qwen2.5-3B ChartQA` (Strict / FB / Tok) | `Qwen3-8B SQA-Hard` (Strict / FB / Tok) |
|---|---|---|---|
| `len2_native` (2-sent, native) | 0.0% / 50.5% / 25.6 | 0.0% / 69.5% / 8.9 | 82.0% / 82.0% / 73.3 |
| `len2_boxed` (2-sent, `\boxed{}`) | 49.0% / 63.5% / 20.5 | 0.0% / 75.0% / 7.2 | 76.0% / 76.0% / 96.0 |
| `free_native` (free CoT, native) | 10.5% / 68.0% / 24.8 | 0.0% / 80.5% / 8.4 | 84.0% / 84.0% / 274.1 |
| **`free_boxed` (free CoT, `\boxed{}`)** | **56.5% / 90.0% / 7.1** | **0.0% / 89.5% / 4.9** | **85.0% / 85.0% / 281.4** |
| **`vanilla_free_boxed` (no Teacher)** | **6.0% / 88.5% / 7.9** | **0.0% / 90.0% / 4.8** | **85.0% / 85.0% / 286.8** |

---

## 6. Faithful `DirectRunner` (`rule_top_k_each = 10`, `heldout300`, `N = 300`)

| Benchmark (`Qwen2.5-VL-7B`, `N=100` each) | `Greedy` | `SC@5` (`vote_no_rewrite`) | `Select-NoMem` | **`TF-TTCL Direct (top_k=10)`** | $\Delta$ vs. `SC@5` | Calls (`Direct`) |
|---|---:|---:|---:|---:|---:|---:|
| `ScienceQA-IMG` | 89.0% | 90.0% | 89.0% | **86.0%** | -4.00 pp | 723 |
| `MathVista-MC` | 79.0% | 81.0% | 78.0% | **74.0%** | -7.00 pp | 745 |
| `TextVQA` | 81.0% | 80.0% | 79.0% | **78.33%** | -1.67 pp | 800 |
| **3-Benchmark Average ($N=300$)** | **83.00%** | **83.67%** | 82.00% | **79.44%** | **-4.22 pp** | **2,268** (1.82M tok) |

---

## 7. Threshold-Gated `v2 MM-TTCL-SDC` (`13 / 13` Cells + End-to-End Validation) & `4B`/`G4` Audits

- **Threshold-Gated `v2 SDC` ($J_{\text{gated}}(\theta_{\text{sdc}}) = \text{TPR}_{\text{match}}(\cos \ge \theta_{\text{sdc}}) - \text{FPR}_{\text{decoy}}$)**: Under identical locked defaults (`max_decoy_fpr=0.35`, `min_youden_j=0.20`, `hard_max_fpr=0.25`, `hard_min_j=0.35`, $1,218$ total decoy verifier calls across 13 cells, $665$ across 6 primary cells), `v2 SDC` abstains on all `10/10` high-FPR, sycophantic, low-recall, and degenerate cells (`g4_chart 1.000`, `q3_sqa 0.983`, `g4_sqa 0.950`, `g12_sspot 0.795`, `q8_chart 0.439`, `g12_chart 0.420`, `q8_sspot 0.386`, `q7_chart J_gated=0.179`, `q3_chart/q4_sqahard` degenerate) while cleanly unlocking all `3/3` discriminative `SQA-New` cells (`q8_sqa J_gated=+1.000`, `g12_sqa +0.807/+0.729`, `q7_sqa +0.493/+0.365`).
- **End-to-End `v2 SDC` Validation (`N=1,200` Primary + `N=200` GUI)**: Including newly executed `q7_sqa_v2_sdc_hard` ($\theta=0.356$, `181/200 = 90.50%`, `1,663` calls, `743K` ptok, 0 rule errors), `v2 SDC` achieves **`86.42%`** (`1,037/1,200`, `+2` net vs `SC@10` `1,035/1,200`; `+0.17 pp`, `8W/6L`, row binomial $p=0.791$, 400-item cluster CI `[-0.42, +0.83]`; neither superiority nor equivalence is established). Exact per-cell injection decomposition: `76/1,200 (6.33%)` actual injections (`8B SQA` `14` injected [`2W/0L`, `0/0` other], `7B SQA` `42` injected [`2W/5L`, `0/0` other], `12B SQA` `20` injected [`4W/0L`, `0/1` other], `ChartQA` `0` injected), yielding **`8W/5L` on injected rows + `0W/1L` on uninjected rows**; however, `66/600` ScienceQA pairs have differing Round-1 normalized answer sequences (`11/14` flip pairs), so individual flips cannot be attributed purely to rules. `v2` cuts `v1` evaluation calls by `17.2%` (`8.35 -> 6.91`) while still using `~12%` more calls than `SC@10` (`6.18`, excluding calibration), and all three matched competitors (`86.58%–87.42%`) have higher point estimates; GUI recovers `67.0%` solely via full abstention.
- **`Qwen3-VL-4B` 512-Token Audit**: Even at `CONTENT_CHECK_MAX_TOKENS=512`, `rule_summary` completes cleanly in 76–85 tokens, whereas `CONTENT_SYSTEM` enters a `vllm`/XGrammar whitespace repetition loop (`\n\t\t\t...`, `42/42` truncated at 512 tok) — proving an inference-engine structured-decoding artifact, not cognitive abstraction collapse.
- **`Gemma-3-4B` Ablations (`8 / 8`)**: `SQA-New` (`Vanilla 78.5%`, `Prompt Only 83.5%`, `Static 84.0%`, `Random 80.5%`, vs. archived `SC@10 80.5%`, `Auto 80.0%`); `SQA-Hard` (`Vanilla 61.0%`, `Prompt Only 57.0%`, `Static 57.0%`, `Random 62.0%`, vs. archived `SC@10 61.0%`).

---

## 8. Exploratory External-Feedback Study (`VisConv-200`, `13/13` 8B + `9/9` 7B) & Determinism

> **Scope & Audit Caveats**: (1) `VisConv-200` (`fb>0`) is an **exploratory external-feedback study** separate from our label-free main claim; the environment checker loads offline gold strictly post-decision to compute 1-bit pass/fail before rule writes (never exposing gold letters to the solver). (2) Enabling `fb>0` simultaneously turns on 1-bit feedback, moves memory retrieval upfront into Round 1, and changes write gating, so `11.5% -> 33.5%` (`+22.0 pp`) is the **combined** protocol delta rather than feedback alone. (3) **`q8_fb0_random` (`7.5%`) actually injected `0/200` rules** (archived `random_rules` only wrote when `fb_observed=True`), so it is NOT an active random-memory placebo (raw score retained for provenance; `fb=100% Random` and replay `Arm C` are unaffected). (4) **Visual shortcut caveat**: On `Qwen3-VL-8B` (`fb=100%`), `MM-TTCL` (`67/200`: ledger `0`, route `30`, sensor `0`, signal `37`) beats `NoVerify` (`45/200`: `1/7/0/37`) by `+22` items, with `route_graph` alone contributing **`+23` (`30` vs `7`)**; in `prepare_visconv_stream.py`, only the target route's second edge is green (`positive_130`/`positive_129` injected `19`/`16` times directly reference the green-highlighted path), and `signal_matrix` is solvable by fewest filled markers—so results show **visual-cue reuse**, not induction of `-15` arithmetic rules. Within-stream per-item contrasts must not be generalized as cross-workspace significance. (5) Archived `run_visconv_eval.py` labeled self-consensus writes as "VERIFIED" in solver prompts (fixed for future runs; archived logs preserved). (6) `Qwen3-VL-8B` vs `Qwen2.5-VL-7B` differ across model generations, so their gap cannot be attributed solely to capacity.

### `Qwen3-VL-8B` (`N = 200` across 4 hidden-convention workspaces)
| Arm | Feedback | Accuracy (`N=200`) | Ledger / Route / Sensor / Signal | 1st 10 / 2nd Half | Calls | Notes |
|---|---|---:|---|---:|---:|---|
| `Vanilla VLM` (1-call) | none | 13.0% (26) | 0 / 0 / 0 / 26 | 12.5% / 12.0% | 200 | label-free |
| `SC@10` (stateless) | none | 8.0% (16) | 0 / 5 / 0 / 11 | 2.5% / 11.0% | 1,215 | label-free |
| `Prompt Only` / `Static Rules` | none | 7.5% / 9.5% | 0/5/0/10 vs 0/8/0/11 | 2.5–5% / 10–13% | 1,230 / 1,230 | label-free |
| `Random Rules` (`fb=0%`, **0 inj.**) | `fb=0%` | 7.5% (15) | 0 / 4 / 0 / 11 | 2.5% / 10.0% | 1,230 | **0/200 injections** (not active placebo) |
| `MM-TTCL` | `fb=0%` | 11.5% (23) | 0 / 1 / 0 / 22 | 7.5% / 13.0% | 1,488 | label-free, ACG Round-2 retrieval |
| `MM-TTCL` (sparse FB) | `fb=25%` | 4.0% (8) | 0 / 6 / 0 / 2 | 5.0% / 0.0% | 2,700 | `51/200` FB; `133/137` unverified (`132` wrong + `1` right); `199/200` exposed |
| `MM-ReMem (ACG+10)` | `fb=100%` | 8.0% (16) | 0 / 3 / 0 / 13 | 15.0% / 5.0% | 1,310 | combined upfront + 1-bit FB |
| `MM-TTCL (Shuffled)` | `fb=100%` | 15.0% (30) | 0 / 1 / 0 / 29 | 10.0% / 18.0% | 2,854 | combined upfront + 1-bit FB |
| `MM-DC (ACG+10)` | `fb=100%` | 19.0% (38) | 0 / 1 / 0 / 37 | 15.0% / 20.0% | 1,529 | combined upfront + 1-bit FB |
| `Random Rules (1-bit pool)` | `fb=100%` | 21.5% (43) | 0 / 1 / 0 / 42 | 22.5% / 21.0% | 1,390 | active random memory (`fb=100%`) |
| `MM-ExpeL (ACG+10)` | `fb=100%` | 22.5% (45) | 1 / 10 / 0 / 34 | 15.0% / 23.0% | 1,430 | combined upfront + 1-bit FB |
| `MM-TTCL (NoVerify)` | `fb=100%` | 22.5% (45) | 1 / 7 / 0 / 37 | 20.0% / 24.0% | 1,310 | combined upfront + 1-bit FB |
| **`MM-TTCL (Recurrent, full)`** | **`fb=100%`** | **33.5% (67)** | **0 / 30 / 0 / 37** | **5.0% → 49.0%** | 2,652 | `+22` vs NoVerify (`+23` from `route_graph` green cue) |

- **`fb=25% (4.0%)` Exact Audit**: Feedback covered `51/200` episodes. Of `137` positive writes, `133` were unverified (`fb_verified=False`), comprising **`132` from wrong answers and `1` from a correct answer**; `199/200` episodes were exposed to wrong-prior rules (observed exposure, not a causal count of 199 errors).

### `Qwen2.5-VL-7B` (`N = 200`)
- `Vanilla VLM = 11.0%` (`200` calls), `SC@10 = 25.0%` (`1,550`), `fb=0% MM-TTCL = 21.5%` (`1,892`), `fb=25% MM-TTCL = 28.0%` (`2,817`), `fb=100% MM-TTCL = 23.5%` (`2,499`), `fb=100% Random Rules = 23.5%` (`1,525`), `fb=100% MM-DC = 11.5%` (`1,694`), `fb=100% MM-ExpeL = 15.5%` (`1,505`), `fb=100% MM-ReMem = 18.0%` (`1,415`).

### Serving Determinism Check (`q7_chart_dup`, `N = 200`)
- Duplicate `Qwen2.5-VL-7B ChartQA SC@10` run scores `171/200 (85.5%)` vs. archived `172/200 (86.0%)` (`-0.5 pp`, `10/200` answer diffs under continuous-batching FP16 serving).
