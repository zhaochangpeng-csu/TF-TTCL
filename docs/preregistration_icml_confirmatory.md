# Preregistration: ICML 2026 Confirmatory Study of Oracle-Free Multimodal Test-Time Continual Learning (`Auto-MM-TTCL`)

- **Date Frozen**: 2026-12-20 (locked in Git **prior** to executing any confirmatory calibration or evaluation run)
- **Frozen Code Commit SHA**: `94f826ff29f845bd9b333105691bdc52d8e3aead`
- **Frozen Scorer**: `scripts/score_confirmatory_icml.py` (`preregistered_scorer_version: "icml2026_confirmatory_v1"`)
- **Frozen Policy Controller**: `core/multimodal/auto_policy.py` (`scripts/select_auto_policy.py`)
- **Label Isolation Guarantee**: All calibration and evaluation inference streams contain zero answer/label fields (validated by `reject_labels` and audited by `scripts/audit_rule_memory.py` / `scripts/audit_competitor_run.py` with `labels_read: false`). Offline gold targets reside exclusively in segregated `gold_offline/` directories opened only by the final offline scorer after all runs complete and pass audit.

---

## 1. Frozen Zero-Label Policy Controller (`Auto-MM-TTCL`)

To eliminate post-hoc human arm selection, every `(model, domain)` evaluation cell runs two strictly unlabeled `cal50` calibration streams (`unanimous_only` with `min_positive_support=5`, and `hard_only` with `min_positive_support=6`, both using `fusion=pool10_hard_rule`, `inject_gate=disagreement`, `rule_style=visual_checklist_v3`, `verifier_style=method_transfer_v2`, `evidence_injection=text_only`, `max_injected_per_kind=1`, `rewrite_mode=none`), freezes each development threshold (`scripts/freeze_rule_threshold.py`), and invokes `scripts/select_auto_policy.py` with **locked parameters**:

| Parameter | Locked Value | Role |
|---|---:|---|
| `sycophancy_th` | `0.30` | Flags Regime I verifier sycophancy when $\theta_{\text{unan}} < 0.30$ |
| `sycophancy_accept` | `0.85` | Flags Regime I verifier sycophancy when $\text{accept\_rate}_{\text{unan}} > 0.85$ |
| `min_unan_f1` | `0.25` | Minimum calibration $F_1$ required to keep `unanimous_only` under sycophancy |
| `sharp_hard_f1` | `0.65` | Sharp-verifier threshold unlocking contrastive `hard_only` (`min_positive_support=6`) |

Deterministic routing rules (zero human override):
1. **Regime I (Sycophancy Guard)**: If $\theta_{\text{unan}} < 0.30$ or $\text{accept\_rate}_{\text{unan}} > 0.85$, strictly forbid `hard_only`. If $F_{1,\text{unan}} \ge 0.25$ and a valid non-degenerate frozen threshold exists, select `unanimous_only` + `pool10_hard_rule` (`min_positive_support=5`); otherwise trigger the circuit-breaker abstain (`write_scope=none`, `fusion=pool10_sc`, lossless Adaptive `SC@10`).
2. **Regime II (Critical Discriminability)**: Else if $F_{1,\text{hard}} < 0.65$, select `unanimous_only` + `pool10_hard_rule` (`min_positive_support=5`) with frozen $\theta_{\text{unan}}$ (or abstain to `pool10_sc` if `unan` calibration was degenerate with no frozen threshold).
3. **Regime III (Sharp Verifier)**: Else ($F_{1,\text{hard}} \ge 0.65$), select `hard_only` + `pool10_hard_rule` (`min_positive_support=6`) with frozen $\theta_{\text{hard}}$ (falling back cleanly to `unanimous_only` or `pool10_sc` if `hard` calibration was degenerate).

---

## 2. Frozen Confirmatory Streams & Cryptographic Digests

All three confirmatory streams are constructed via `scripts/prepare_confirmatory_streams.py` (`seed=20261220`) with disjoint unique image hashes and zero overlap with any prior exploratory split.

### Domain 1: `ScienceQA-NewSkills` (`scienceqa_img`, 4-choice MC, EM metric)
- **Directory**: `/data/cp-experiments/mm-ttcl-confirm-scienceqa-newskills-20261220`
- **4 Unseen Visual Reasoning Skills** (strictly disjoint from all 5 exploratory ScienceQA skills and all prior calibration/evaluation/smoke IDs & image hashes):
  1. `Compare properties of objects` (214 disjoint available)
  2. `Trade and specialization` (156 disjoint available)
  3. `Identify how particle motion affects temperature and pressure` (163 disjoint available)
  4. `Use scientific names to classify organisms` (146 disjoint available)
- **`manifest_sha256`**: `4ab4356257010a886e24158c068c13b74c045561433d4ea1fb22223ab7804ae3`
- **`calibration` (`N=50`) `inference_sha256`**: `6d2c550415831ad34edcd06c0641500c203db0eab71f23f007eb5456057cdeac`
- **`evaluation` (`N=200`) `inference_sha256`**: `744b27f041f9c89f1228863a177be5370d130bd7842cd2e22eabf93f6be66fe2`
- **`evaluation` `gold_sha256`**: `74520e80d750ee4e1a3f4535390bdbbaf2b4b4b36216a42f4654ec53243fd5a2`
- **`evaluation_shuffled` (`N=200`) `inference_sha256`**: `149f18567edfe5df76af84ae5e5547ce2741ec3e8fac60c373f42e23a4a09e79`
- **`evaluation_shuffled` `gold_sha256`**: `74318710f47ce9804ae19766dc998f0b6e228aa89cfd787459a3263d695ed6a0`

### Domain 2A: `ChartQA` (`chartqa`, boxed open-ended CoT, ChartQA relaxed-5% metric)
- **Directory**: `/data/cp-experiments/mm-ttcl-confirm-chartqa-20261220`
- **4 Recurring Visual Chart Archetypes** (zero image upscaling / zero visual-prompt confound across all arms):
  1. `arithmetic_and_comparison` (320 disjoint available)
  2. `extrema_and_ranking` (258 disjoint available)
  3. `temporal_trend` (104 disjoint available)
  4. `direct_value_lookup` (827 disjoint available)
- **`manifest_sha256`**: `da6ee6326da3404cf951e6e5b43e81286ef70ece2701c2b40c46349130c0982b`
- **`calibration` (`N=50`) `inference_sha256`**: `80f3be4c37116d95121e645bb195c8cf035fbf573a8557b32cf212c75173ebb0`
- **`evaluation` (`N=200`) `inference_sha256`**: `8603ab4a716e6f18bd56dc31e1fcd040e55758a06d8d33f2d400ef23de90b2c5`
- **`evaluation` `gold_sha256`**: `658ef8c2aa3132b76340ea415184d30bed69dda96747f03d5879c70f112d3215`
- **`evaluation_shuffled` (`N=200`) `inference_sha256`**: `8efb47981cf9c1f606e4cf6bdbf18a3f817512f52585c0046df6e9bcadba171e`
- **`evaluation_shuffled` `gold_sha256`**: `ab9144fb52016e44a820f5a15edfb4bfeff6333aaec69352f4c77a014ae535c3`

### Domain 2B: `ScreenSpot-Workflow` (`screenspot_mc`, Set-of-Mark 4-choice GUI grounding, EM metric)
- **Directory**: `/data/cp-experiments/mm-ttcl-confirm-screenspot-20261220`
- **4 Recurring Multimodal GUI Agent Workflows**:
  1. `desktop_text` (179 disjoint available)
  2. `desktop_icon` (144 disjoint available)
  3. `web_text` (112 disjoint available)
  4. `mobile_icon` (46 disjoint available)
- **`manifest_sha256`**: `0c064721b18a4624de7feb434d5abfb20c4f118fbb0cf5ece755fcbc3f31b42b`
- **`calibration` (`N=50`) `inference_sha256`**: `e218173caf9a66c71571c54103c66bc2423ed223d97e2dd7d9ae688f67f7a372`
- **`evaluation` (`N=100`) `inference_sha256`**: `b55b37572d2cf2dafa930f4a1c1705342cbc7aab9de4b6a4f1423b7f25e06ac9`
- **`evaluation` `gold_sha256`**: `d780399ee53b147228ee7fd939a5accd68cd1d77a722b110d7c1340ddf984ccb`
- **`evaluation_shuffled` (`N=100`) `inference_sha256`**: `d388877da2eb74bec0b3f0d19fbf9c7a3313ab40cfd34cd3a75b8c60aca92089`
- **`evaluation_shuffled` `gold_sha256`**: `44a74a86cdc68cdab1e4a5a6803d9c43baeb2c900ca6e095084d644d911ab0f4`

---

## 3. Model Families & Experimental Arms

### Primary Capable Cross-Family Pool (`N = 1,200` = 3 models $\times$ 2 primary domains $\times$ 200 samples)
1. `Qwen/Qwen2.5-VL-7B-Instruct` (Qwen2.5 family)
2. `Qwen/Qwen3-VL-8B-Instruct` (Qwen3 family)
3. `google/gemma-3-12b-it` (Google DeepMind Gemma-3 / SigLIP family — 100% non-Qwen vision encoder, LLM, and tokenizer; served in BF16)

### Low-Capacity Safety Group (`S3`, `N = 800` = 2 models $\times$ 2 primary domains $\times$ 200 samples)
1. `Qwen/Qwen2.5-VL-3B-Instruct`
2. `google/gemma-3-4b-it` (served in BF16)

### Domain 2B Multimodal GUI Agent Group (`S3`, `N = 200` = 2 capable cross-family models $\times$ 100 samples)
1. `Qwen/Qwen3-VL-8B-Instruct`
2. `google/gemma-3-12b-it`

### Arms Evaluated per Primary Cell (7 Arms)
1. `sc10`: Adaptive `SC@10` (`pool10_sc`, 5 calls on unanimous, 10 calls on disagreement, 0 retrieval/writes)
2. `sc15`: Adaptive `SC@15` (`pool15_sc`, 5 calls on unanimous, 15 calls on disagreement — strict total-call-matched stateless compute control)
3. `auto_rec`: `Auto-MM-TTCL` executed strictly per the frozen `policy.json` on the recurrent (`evaluation`) stream
4. `auto_shuf`: Identical frozen `policy.json` configuration on the shuffled (`evaluation_shuffled`) stream
5. `mm_dynamic_cheatsheet`: Multimodal adaptation of Dynamic Cheatsheet (DC-RS, online retrieval + synthesis + curation, `SC@5` parity)
6. `mm_expel`: Multimodal adaptation of ExpeL (online high-consensus insight extraction & top-$k$ retrieval, `SC@5` parity)
7. `mm_remem`: Multimodal adaptation of Evo-Memory ReMem (Action-Think-Memory-Refine online episodic loop, `SC@5` parity)

Shared runtime settings across all runs: `MM_TTCL_CANDIDATE_MAX_TOKENS=3072` *(pre-scoring runtime addendum: raised uniformly from `1024` to `3072` prior to any completed/scored confirmatory evaluation stream because `Qwen3-VL-8B-Instruct` genuinely exceeded 1,024 CoT reasoning tokens on `ScienceQA-NewSkills` `Trade and specialization` multi-step puzzles while `require_complete_candidates=True` is strictly enforced; zero changes to frozen code `94f826f`, splits, controller thresholds, or hypotheses)*, `MM_TTCL_GREEDY_LENGTH_RETRY=1`, `MM_TTCL_CONTEXT_LIMIT=32768`, `MM_TTCL_SOURCE_ID=94f826ff29f845bd9b333105691bdc52d8e3aead`, `Qwen3-VL-Embedding-2B` rule embedder, `Qwen3-Embedding-0.6B` text embedder, strict audit (`0` truncated candidates, `labels_read: false`).

---

## 4. Preregistered Hypotheses & Statistical Analysis Plan

All paired accuracy comparisons use the **exact two-sided binomial sign test** on discordant pairs (`wins` vs `losses`), accompanied by **10,000-resample paired bootstrap 95% confidence intervals** (`seed=20261220`) and full compute-parity accounting (total VLM calls, prompt tokens, completion tokens, wall latency).

### Primary Hypothesis Family (Holm-Bonferroni step-down at $\alpha = 0.05$, $m = 2$, pooled `N = 1,200`)
- **H1 (Net Gain over Compute-Matched Stateless Consensus)**: `auto_rec` achieves higher accuracy than `sc10` on the pooled `N = 1,200` primary confirmatory stream ($p_{\text{Holm}} < 0.05$).
- **H2 (Causal Continual Transfer over Shuffled Ordering)**: `auto_rec` achieves higher accuracy than `auto_shuf` on the pooled `N = 1,200` primary confirmatory stream ($p_{\text{Holm}} < 0.05$).

### Secondary Hypothesis Family (Holm-Bonferroni step-down at $\alpha = 0.05$, separate family)
- **S1 (Per-Domain Replication)**: H1 and H2 evaluated separately on `ScienceQA-NewSkills` (`N = 600`) and `ChartQA` (`N = 600`).
- **S2 (Strict Call-Parity & Literature Baselines)**: `auto_rec` compared against `sc15` (total-call parity), `mm_dynamic_cheatsheet`, `mm_expel`, and `mm_remem` on pooled `N = 1,200`.
- **S3 (Safety Circuit-Breaker & GUI Agent Deployment)**:
  - Low-capacity safety group (`Qwen2.5-VL-3B`, `google/gemma-3-4b-it`): verify `Auto-MM-TTCL` prevents net degradation relative to `sc10` and protects against unguarded `hard_only` memory poisoning.
  - Domain 2B `ScreenSpot-Workflow` (`N = 200` pooled across `Qwen3-VL-8B` and `google/gemma-3-12b-it`): evaluate `auto_rec` against `sc10`, `sc15`, `auto_shuf`, and the three literature baselines.

### Reporting Commitment
Regardless of whether H1, H2, or any secondary hypothesis achieves significance after Holm-Bonferroni adjustment, **all** preregistered primary and secondary outcomes—including neutral or negative cells—will be reported verbatim in the manuscript without modifying controller thresholds, stream definitions, or hypothesis families.
