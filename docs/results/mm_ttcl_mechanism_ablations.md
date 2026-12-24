# Mechanism Ablations Report (`Vanilla VLM`, `Prompt Only`, `Static Rules`, `Random Rules`)

- **Script**: `scripts/run_mechanism_ablations.py`
- **Hygon Output Root**: `/data/cp-experiments/mm-ttcl-mechanism-ablations-20261224`
- **Canonical Offline JSON**: `/data/cp-experiments/mm-ttcl-mechanism-ablations-20261224/ablation_scores.json`
- **Protocol**: Strict `labels_read: false`, `MM_TTCL_CANDIDATE_MAX_TOKENS=3072`, `MM_TTCL_GREEDY_LENGTH_RETRY=1`, 0 truncations; `random_rules` samples uniformly from strictly causal ($j < t$) historical rules stored in the audited `rules.sqlite`.

## 1. `Qwen3-VL-8B` @ `ScienceQA Hard-Skill eval100` ($N = 100$)

| Arm | Accuracy (%) | vs.\ `Online Verified` | Calls | Prompt Tok | Comp Tok | Avg Comp Tok/Call |
|---|---:|---:|---:|---:|---:|---:|
| `Greedy` (2-sentence Teacher CoT) | 77.0 | $-6.0\pp$ (9/3) | 100 | 28,913 | 7,235 | 72.4 |
| `SC@5` (`vote_no_rewrite`) | 79.0 | $-4.0\pp$ (8/4) | 500 | 144,565 | 34,318 | 68.6 |
| `Adaptive SC@10` (`pool10_sc`) | 77.0 | $-6.0\pp$ (9/3) | 610 | 171,590 | 41,825 | 68.6 |
| `Vanilla VLM` (unconstrained CoT, 1 call) | **82.0** | $-1.0\pp$ (12/11, $p=1.0$) | **100** | 24,513 | 25,359 | **253.6** |
| `Prompt Only` (generic visual checklist) | 79.0 | $-4.0\pp$ (8/4, $p=0.388$) | 610 | 177,640 | 42,213 | 69.2 |
| `Static Rules` (fixed domain rules) | 78.0 | $-5.0\pp$ (8/3, $p=0.227$) | 610 | 186,220 | 41,800 | 68.5 |
| `Random Rules` (causal $j<t$, no verifier) | **82.0** | $-1.0\pp$ (4/3, $p=1.0$) | 610 | 185,970 | 42,023 | 68.9 |
| `Online Verified Hard` (`MM-TTCL v8.1`) | **83.0** | --- | 721 | 224,187 | 50,295 | 69.8 |

**Key Findings**:
1. **Constrained-CoT Confound (`Vanilla VLM` = `82.0%`)**: Removing the 2-sentence Teacher length constraint lets `Qwen3-VL-8B` generate $3.5\times$ longer free-form reasoning (`253.6` vs `72.4` tokens/call), reaching `82.0%` in a single forward pass (`100` calls)—within `1.0 pp` of 721-call online verified memory (`83.0%`).
2. **Rule-Scaffolding Placebo (`Random Rules` = `82.0%`)**: Injecting uniformly random causal historical rules recovers 5 of the 6 pp gained over `SC@10` (`82.0%` vs `77.0%`), leaving only a non-significant `+1.0 pp` (`4/3`, $p=1.0$) incremental margin for semantic retrieval + VLM verification on `eval100`.

## 2. `Qwen2.5-VL-3B` @ `ChartQA 200` ($N = 200$)

| Arm | Accuracy (%) | vs.\ `SC@10` ($p_{\text{raw}}$) | Empty `\boxed{}` Count | Calls |
|---|---:|---:|---:|---:|
| `Vanilla VLM` (1 call, minimal box prompt) | 0.0 | $-40.5\pp$ ($8.3\times 10^{-25}$) | **200 / 200** | 200 |
| `Greedy` (structured ChartQA CoT) | 24.0 | $-16.5\pp$ | 112 / 200 | 200 |
| `SC@5` (`vote_no_rewrite`) | 28.5 | $-12.0\pp$ | 104 / 200 | 1,000 |
| `Adaptive SC@10` (`pool10_sc`) | 40.5 | --- | 69 / 200 | 1,990 |
| `Prompt Only` (generic chart checklist) | **48.5** | $+8.0\pp$ ($0.0037$) | 61 / 200 | 1,985 |
| `Static Rules` (fixed chart rules) | **48.0** | $+7.5\pp$ ($0.0041$) | 56 / 200 | 1,985 |
| `Random Rules` (causal $j<t$, no verifier) | **48.0** | $+7.5\pp$ ($0.0059$) | 53 / 200 | 1,985 |
| `Auto-MM-TTCL` (`hard_only`) | **53.0** | $+12.5\pp$ ($0.00017$) | **32 / 200** | 2,670 |

**Key Finding — Format-Scaffolding Confound**:
On `Qwen2.5-VL-3B`, `empty_final_answers` drops monotonically across arms (`200 -> 112 -> 69 -> 61 -> 56 -> 53 -> 32`). Static/generic/random prompts without any online learning already deliver `+7.5` to `+8.0 pp` (`p <= 0.0059`)—roughly two-thirds of `Auto-MM-TTCL`'s `+12.5 pp` jump—proving that large apparent gains on small VLMs can be dominated by **output-format scaffolding** rather than genuine continual visual-reasoning transfer.
