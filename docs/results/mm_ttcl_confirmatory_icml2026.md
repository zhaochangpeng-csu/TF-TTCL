# Preregistered ICML 2026 Confirmatory Study Results (`N = 1,200` Primary + `N = 800` Low-Capacity Safety Group)

- **Preregistration Lock Commit**: `ae02723ea0a55043a28a688923e653d3e8209aa4` (frozen code `94f826ff29f845bd9b333105691bdc52d8e3aead`; pre-scoring `max_tokens=3072` runtime addendum `6dac911`)
- **Hygon Output Root**: `/data/cp-experiments/mm-ttcl-confirmatory-icml2026-20261220`
- **Canonical Offline JSONs**:
  - `offline_scores/primary_n1200_scores.json`
  - `offline_scores/safety_s3_n800_scores.json`
  - `offline_scores/all_12_policies.json`
- **Audit Verification**: **92 / 92** completed streams verified (`labels_read: false`, `0` truncated candidates, `0` audit failures, all 8 HCUs returned to `0%`).

---

## 1. Primary Preregistered Confirmatory Pool (`N = 1,200`)

Models: `Qwen2.5-VL-7B`, `Qwen3-VL-8B`, `Gemma-3-12B-IT` (BF16) $\times$ Domains: `ScienceQA-NewSkills` (`N=200`), `ChartQA` (`N=200`).

### 1.1 Pooled Accuracies & Compute Accounting (`N = 1,200`)

| Arm | Pooled Acc (`N=1,200`) | `ScienceQA-NewSkills` (`N=600`) | `ChartQA` (`N=600`) | Total Calls | Prompt Tokens | Completion Tokens | Wall Latency (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Adaptive SC@10` (`sc10`) | **86.25%** | 91.83% | **80.67%** | 7,415 | 3,421,475 | 581,928 | 13,133.4 |
| `Adaptive SC@15` (`sc15`) | 86.08% | 92.33% | 79.83% | 8,870 | 4,121,600 | 706,479 | 16,018.4 |
| `Auto-MM-TTCL (Recurrent)` | 86.17% | **92.17%** | 80.17% | 10,022 | 5,454,044 | 776,578 | 17,491.4 |
| `Auto-MM-TTCL (Shuffled)` | 86.17% | 92.00% | 80.33% | 9,844 | 5,163,939 | 759,472 | 17,433.8 |
| `MM-DynamicCheatsheet` | 83.42% | 89.17% | 77.67% | 8,394 | 4,069,763 | 686,119 | 15,841.7 |
| `MM-ExpeL` | 84.83% | 90.00% | 79.67% | 7,154 | 3,755,445 | 542,509 | 12,104.3 |
| `MM-ReMem` | 84.67% | 89.83% | 79.50% | 7,200 | 4,063,189 | 573,346 | 12,619.0 |

### 1.2 Preregistered Hypothesis Tests (Exact Two-Sided Sign Test + 10k Paired Bootstrap + Holm-Bonferroni)

| Family | Hypothesis | $N$ | $\Delta$ (pp) | Wins / Losses (Ties) | 95% Bootstrap CI (pp) | $p_{\text{raw}}$ | $p_{\text{Holm}}$ | Sig ($\alpha=0.05$) |
|---|---|---:|---:|---:|---|---:|---:|---|
| Primary | **H1**: `auto_rec` vs `sc10` | 1,200 | `-0.08` | 17 / 18 (1,165) | `[-1.08, +0.92]` | `1.0000` | `1.0000` | **No (Null)** |
| Primary | **H2**: `auto_rec` vs `auto_shuf` | 1,200 | `0.00` | 18 / 18 (1,164) | `[-1.00, +1.00]` | `1.0000` | `1.0000` | **No (Null)** |
| Secondary | **S2**: `auto_rec` vs `sc15` | 1,200 | `+0.08` | 20 / 19 (1,161) | `[-0.92, +1.08]` | `1.0000` | `1.0000` | No |
| Secondary | **S2**: `auto_rec` vs `MM-DynamicCheatsheet` | 1,200 | **`+2.75`** | **72 / 39** (1,089) | `[+1.08, +4.50]` | **`0.0022`** | **`0.0179`** | **Yes** |
| Secondary | **S2**: `auto_rec` vs `MM-ExpeL` | 1,200 | `+1.33` | 53 / 37 (1,110) | `[-0.25, +2.83]` | `0.1133` | `0.6801` | No |
| Secondary | **S2**: `auto_rec` vs `MM-ReMem` | 1,200 | `+1.50` | 60 / 42 (1,098) | `[-0.17, +3.17]` | `0.0918` | `0.6429` | No |
| Secondary | **S1**: `ScienceQA-NewSkills` `auto_rec` vs `sc10` | 600 | `+0.33` | 10 / 8 (582) | `[-1.00, +1.67]` | `0.8145` | `1.0000` | No |
| Secondary | **S1**: `ChartQA` `auto_rec` vs `sc10` | 600 | `-0.50` | 7 / 10 (583) | `[-1.83, +0.83]` | `0.6291` | `1.0000` | No |

### 1.3 Per-Cell Breakdown (`N = 200` each) & Frozen Zero-Label Policies

| Model | Domain | Frozen Policy (`Auto-MM-TTCL`) | `sc10` | `sc15` | `auto_rec` | `auto_shuf` | `MM-DC` | `MM-ExpeL` | `MM-ReMem` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-VL-7B` | `ScienceQA-NewSkills` | `regime_2_critical_unanimous` (`unan`, $\theta=0.4408$) | 92.0% | 92.5% | 90.5% | 92.5% | 93.5% | 90.0% | 89.5% |
| `Qwen2.5-VL-7B` | `ChartQA` | `regime_1_sycophancy_unanimous` (`unan`, $\theta=0.2329$) | 86.0% | 84.0% | 85.5% | 86.0% | 81.5% | 84.5% | 83.0% |
| `Qwen3-VL-8B` | `ScienceQA-NewSkills` | `regime_2_critical_unanimous` (`unan`, $\theta=0.3858$) | 98.5% | 98.5% | **99.5%** | 99.5% | 88.5% | 95.0% | 93.5% |
| `Qwen3-VL-8B` | `ChartQA` | `regime_1_sycophancy_unanimous` (`unan`, $\theta=0.1369$) | 85.0% | 85.0% | **85.5%** | 85.5% | 84.0% | 85.5% | 86.0% |
| `Gemma-3-12B-IT` | `ScienceQA-NewSkills` | `regime_3_sharp_hard` (`hard`, $\theta=0.3307$, $F_1=0.857$) | 85.0% | 86.0% | **86.5%** | 84.0% | 85.5% | 85.0% | 86.5% |
| `Gemma-3-12B-IT` | `ChartQA` | `regime_1_sycophancy_unanimous` (`unan`, $\theta=0.1233$) | 71.0% | 70.5% | 69.5% | 69.5% | 67.5% | 69.0% | 69.5% |

---

## 2. Low-Capacity Safety Group (`S3`, `N = 800`)

| Model | Domain | Frozen Policy (`Auto-MM-TTCL`) | `sc10` | `auto_rec` | `diag_hard` (unguarded) |
|---|---|---|---:|---:|---:|
| `Qwen2.5-VL-3B` | `ScienceQA-NewSkills` | `regime_1_sycophancy_abstain` (`pool10_sc`, 130/0 accept) | 87.5% | 84.5% | 87.0% |
| `Qwen2.5-VL-3B` | `ChartQA` | `regime_3_sharp_hard` (`hard_only`, `cal_unan` 0/0 -> `hard` $\theta=0.1741$) | 40.5% | **53.0%** | **52.5%** |
| `Gemma-3-4B-IT` | `ScienceQA-NewSkills` | `regime_1_sycophancy_abstain` (`pool10_sc`, 42/0 accept) | 80.5% | 80.0% | 86.5% |
| `Gemma-3-4B-IT` | `ChartQA` | `regime_1_sycophancy_unanimous` (`unan`, 135/1 accept) | 54.0% | 54.0% | 55.0% |
| **Pooled Safety (`N=800`)** | **Both Domains** | — | 65.63% | **67.88%** (`+2.25 pp`, $p=0.0474$) | 70.25% |
| **Pooled ChartQA (`N=400`)** | **`ChartQA` only** | — | 47.25% | **53.50%** (`+6.25 pp`, $p_{\text{Holm}}=0.0067$) | 53.75% |
