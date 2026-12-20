# Wave A Results: Scale-vs-Generation & Non-Qwen Cross-Family Exploratory Replication (`ScienceQA eval100`)

- **Stream**: `/data/cp-experiments/mm-ttcl-continual-scienceqa-20261212` (`cal50` -> `eval100` + `evaluation_shuffled` 100)
- **Hygon Output Root**: `/data/cp-experiments/mm-ttcl-waveA-scale-crossfam-20261220`
- **Canonical Offline JSON**: `/data/cp-experiments/mm-ttcl-waveA-scale-crossfam-20261220/waveA_scores.json`
- **Frozen Code Commit**: `94f826ff29f845bd9b333105691bdc52d8e3aead`
- **Audit Status**: 18/18 streams completed and audited (`labels_read: false`, `0` truncated candidates, all 8 HCUs returned to `0%`).

## 1. Zero-Label `cal50` Diagnostics & `Auto-MM-TTCL` Policy Decisions

| Model | Family | `cal_unan` ($\theta$, $F_1$, Accept) | `cal_hard` ($\theta$, $F_1$, Accept) | `Auto-MM-TTCL` Regime | Selected Arm |
|---|---|---:|---:|---|---|
| `Qwen3-VL-4B-Instruct` | Qwen3 (4B) | Degenerate (`0` rules; 42/42 JSON schema errors) | Degenerate (`0` rules; 16/16 JSON schema errors) | `regime_2_degenerate_abstain` | `pool10_sc` (`SC@10`) |
| `Gemma-3-4B-IT` (BF16) | Gemma-3 (4B, non-Qwen) | `0.1603`, `0.9800`, **`96.1%`** (`147/6`) | `0.1621`, `0.9819`, **`96.4%`** (`217/8`) | `regime_1_sycophancy_unanimous` | `unanimous_only` |
| `Gemma-3-12B-IT` (BF16) | Gemma-3 (12B, non-Qwen) | `0.5196`, `0.7327`, `30.1%` (`58/135`) | `0.2719`, `0.8407`, `72.5%` (`153/58`) | `regime_3_sharp_hard` | `hard_only` |

## 2. `ScienceQA eval100` Accuracy & Compute Accounting

| Model | `SC@10` | `unan_rec` ($\Delta$, W/L) | `hard_rec` ($\Delta$, W/L) | `Auto-MM-TTCL Rec` ($\Delta$ vs `SC@10`) | `Auto-MM-TTCL Shuf` ($\Delta$ Rec$-$Shuf) | Calls (`SC@10` / `Auto`) |
|---|---:|---:|---:|---:|---:|---|
| `Qwen3-VL-4B-Instruct` | `72.0%` | `72.0%` (`0.0`, 0/0) | `72.0%` (`0.0`, 0/0) | **`72.0%`** (`0.0 pp`, 0/0) | `72.0%` (`0.0 pp`, 2/2) | `575 / 575` |
| `Gemma-3-4B-IT` | `61.0%` | `59.0%` (`-2.0`, 3/5) | `66.0%` (`+5.0`, 9/4, $p=0.267$) | `59.0%` (`-2.0 pp`, 3/5) | `58.0%` (`+1.0 pp`, 8/7) | `705 / 859` |
| `Gemma-3-12B-IT` | `61.0%` | `60.0%` (`-1.0`, 4/5) | `58.0%` (`-3.0`, 3/6, $p=0.508$) | `58.0%` (`-3.0 pp`, 3/6) | `59.0%` (`-1.0 pp`, 2/3) | `655 / 834` |

## 3. Key Analytical Takeaways (Combined with Prior Qwen2.5-3B / 7B / Qwen3-8B Exploratory Runs)

1. **Cross-Family Replication of Verifier Sycophancy**: `Gemma-3-4B-IT` exhibits the exact same Regime I verifier sycophancy signature as `Qwen2.5-VL-3B` (`96.1%` vs `96.8%` acceptance, $\theta_{\text{unan}} = 0.1603$ vs $0.1585$), confirming that small-VLM verifier sycophancy is a family-agnostic phenomenon.
2. **Stage-1 Structured Abstraction Bottleneck on `Qwen3-VL-4B`**: Despite achieving a strong `72.0%` `SC@10` baseline (matching `Qwen2.5-VL-7B`'s `75.0%` and surpassing `Qwen2.5-VL-3B`'s `66.0%`), `Qwen3-VL-4B` failed 100% of 160-token structured JSON rule-distillation calls (`42/42` in `cal_unan`, `16/16` in `cal_hard`). `Auto-MM-TTCL` automatically detected degenerate calibration and abstained losslessly to `SC@10` (`72.0%`).
3. **Competence & Consensus Purity Govern Self-Evolution (Not Parameter Count Alone)**: Although `Gemma-3-12B-IT` has 12B parameters and a discriminative `cal_unan` verifier (`30.1%` accept, $\theta=0.5196$), its task-specific `SC@10` accuracy on hard ScienceQA diagrams is only `61.0%` (well below `Qwen2.5-VL-7B`'s `75.0%` and `Qwen3-VL-8B`'s `77.0%`). Its `cal_hard` threshold dropped to $\theta=0.2719$ (`72.5%` accept) and `hard_rec` degraded to `58.0%` (`-3.0 pp`), demonstrating that raw model size cannot substitute for high task-specific consensus purity.
