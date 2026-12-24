# Domain 2B Results: Multimodal GUI Agent Validation (`ScreenSpot-Workflow 100`, `N = 200`)

- **Stream**: `/data/cp-experiments/mm-ttcl-confirm-screenspot-20261220` (`cal50` -> `eval100` + `evaluation_shuffled` 100; 4 Set-of-Mark workflows: `desktop_text`, `desktop_icon`, `web_text`, `mobile_icon`)
- **Canonical Offline JSON**: `/data/cp-experiments/mm-ttcl-confirmatory-icml2026-20261220/offline_scores/screenspot_gui_n200_scores.json`
- **Audit Verification**: 18/18 streams (`qwen3_8b` + `gemma3_12b` $\times$ `cal50` + 7 arms) completed with `labels_read: false` and `0` truncated candidates.

## 1. Per-Model & Pooled Accuracy (`N = 200`)

| Model | Frozen Policy (`Auto-MM-TTCL`) | `sc10` | `sc15` | `auto_rec` | `auto_shuf` | `MM-DC` | `MM-ExpeL` | `MM-ReMem` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-VL-8B` | `regime_1_sycophancy_unanimous` ($\theta=0.2785$, 25/7) | 92.0% | 92.0% | **93.0%** (`+1.0 pp`, 1/0) | 93.0% | 90.0% | **95.0%** | 92.0% |
| `Gemma-3-12B-IT` | `regime_1_sycophancy_unanimous` ($\theta=0.2481$, 146/18) | **42.0%** | 41.0% | 37.0% (`-5.0 pp`) | 39.0% | 35.0% | 40.0% | 30.0% |
| **Pooled (`N=200`)** | — | **67.0%** | 66.5% | 65.0% (`-2.0 pp`, $p_{\text{Holm}}=0.688$) | 66.0% | 62.5% | **67.5%** | 61.0% |

## 2. Key Diagnostic Observation

- **Task-Specific Competence Dichotomy**: On GUI Set-of-Mark grounding, `Qwen3-VL-8B` is highly competent (`SC@10 = 92.0%`), where `Auto-MM-TTCL` achieves lossless improvement (`93.0%`, 1W/0L) and `MM-ExpeL` reaches `95.0%`, while `MM-DynamicCheatsheet` degrades to `90.0%`. Conversely, `Gemma-3-12B-IT` exhibits weak baseline GUI grounding (`SC@10 = 42.0%`, near 25% 4-choice chance) and severe verifier sycophancy (`89.0%` accept on `cal_unan`, `100.0%` accept on `cal_hard`), causing **every** memory-augmented method to degrade (`-2.0` to `-12.0 pp` below `SC@10`).
