"""Synthetic Decoy Calibration (SDC) for base-rate-invariant zero-label policy routing.

Resolves two structural failure modes of naive F1 / fixed-cosine calibration:
  1. High positive base rates (e.g., 89% verifier sycophancy on ScreenSpot) mechanically
     inflate F1 = 2p/(1+p) > 0.90, preventing abstention.
  2. Embedding cosine distributions shift across visual domains (e.g., ScienceQA vs.
     ChartQA vs. ScreenSpot), causing hardcoded cosine thresholds (e.g., 0.30) to
     misclassify discriminative 7B/8B/12B models as sycophantic.

SDC pairs unlabeled calibration queries with cross-cluster / lowest-cosine historical
rules (synthetic decoys guaranteed to be non-transferable without reading any labels)
and queries the frozen verifier V to directly measure:
  - fpr_decoy: verifier false-positive (sycophancy) rate on mismatched decoys
  - tpr_match: verifier acceptance rate on top-retrieved candidate rules
  - youden_j = tpr_match - fpr_decoy (base-rate-invariant discriminability)
  - theta_sdc: cosine threshold maximizing Youden's J over combined (matched + decoy) judgments
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_SDC_MAX_DECOY_FPR = 0.35
DEFAULT_SDC_MIN_YOUDEN_J = 0.20
DEFAULT_SDC_HARD_MAX_FPR = 0.25
DEFAULT_SDC_HARD_MIN_J = 0.35


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SDCStats:
    n_match: int
    n_decoy: int
    match_accept: int
    decoy_accept: int
    tpr_match: float
    fpr_decoy: float
    youden_j: float
    theta_sdc: float
    best_balanced_acc: float
    degenerate: bool
    n_match_gated: int = 0
    tpr_match_gated: float = 0.0
    youden_j_gated: float = 0.0
    threshold_file: str = ""
    threshold_sha256: str = ""


@dataclass(frozen=True)
class SDCPolicyDecision:
    regime: str
    selected_write_scope: str
    selected_fusion: str
    selected_min_positive_support: int
    selected_threshold: float | None
    selected_threshold_file: str | None
    selected_threshold_sha256: str | None
    sycophancy_flagged: bool
    reason: str
    unan_sdc: dict[str, Any]
    hard_sdc: dict[str, Any] | None
    controller_params: dict[str, float]
    labels_read: bool
    decision_sha256: str


def compute_sdc_stats(
    match_records: Sequence[tuple[float, bool]],
    decoy_records: Sequence[tuple[float, bool]],
    *,
    threshold_file: str = "",
    threshold_sha256: str = "",
) -> SDCStats:
    """Compute base-rate-invariant Youden's J and optimal balanced-accuracy threshold."""
    n_m = len(match_records)
    n_d = len(decoy_records)
    if n_m == 0 or n_d == 0:
        return SDCStats(
            n_match=n_m,
            n_decoy=n_d,
            match_accept=sum(1 for _, v in match_records if v),
            decoy_accept=sum(1 for _, v in decoy_records if v),
            tpr_match=0.0,
            fpr_decoy=1.0 if n_d == 0 else sum(1 for _, v in decoy_records if v) / n_d,
            youden_j=0.0,
            theta_sdc=1.0,
            best_balanced_acc=0.5,
            degenerate=True,
            threshold_file=threshold_file,
            threshold_sha256=threshold_sha256,
        )

    m_acc = sum(1 for _, v in match_records if v)
    d_acc = sum(1 for _, v in decoy_records if v)
    tpr_match = m_acc / n_m
    fpr_decoy = d_acc / n_d
    youden_j = tpr_match - fpr_decoy

    # Combine all labeled verifier decisions (positive = V accepted, negative = V rejected)
    # and find cosine threshold maximizing balanced accuracy (Youden's J for retrieval gating).
    combined = [*match_records, *decoy_records]
    pos_sims = [s for s, v in combined if v]
    neg_sims = [s for s, v in combined if not v]
    if not pos_sims or not neg_sims:
        return SDCStats(
            n_match=n_m,
            n_decoy=n_d,
            match_accept=m_acc,
            decoy_accept=d_acc,
            tpr_match=round(tpr_match, 6),
            fpr_decoy=round(fpr_decoy, 6),
            youden_j=round(youden_j, 6),
            theta_sdc=0.0 if pos_sims else 1.0,
            best_balanced_acc=0.5,
            degenerate=True,
            threshold_file=threshold_file,
            threshold_sha256=threshold_sha256,
        )

    candidates = sorted({s for s, _ in combined})
    best_th = candidates[0]
    best_bal = -1.0
    n_pos = len(pos_sims)
    n_neg = len(neg_sims)
    for th in candidates:
        tp = sum(1 for s in pos_sims if s >= th)
        tn = sum(1 for s in neg_sims if s < th)
        bal = 0.5 * (tp / n_pos + tn / n_neg)
        # Prefer higher threshold on ties to favor precision/safety
        if bal > best_bal + 1e-12 or (abs(bal - best_bal) <= 1e-12 and th > best_th):
            best_bal = bal
            best_th = th

    m_gated = [v for s, v in match_records if s >= best_th]
    n_m_gated = len(m_gated)
    tpr_gated = (sum(1 for v in m_gated if v) / n_m_gated) if n_m_gated > 0 else 0.0
    youden_j_gated = tpr_gated - fpr_decoy

    return SDCStats(
        n_match=n_m,
        n_decoy=n_d,
        match_accept=m_acc,
        decoy_accept=d_acc,
        tpr_match=round(tpr_match, 6),
        fpr_decoy=round(fpr_decoy, 6),
        youden_j=round(youden_j, 6),
        theta_sdc=round(float(best_th), 6),
        best_balanced_acc=round(float(best_bal), 6),
        degenerate=False,
        n_match_gated=n_m_gated,
        tpr_match_gated=round(tpr_gated, 6),
        youden_j_gated=round(youden_j_gated, 6),
        threshold_file=threshold_file,
        threshold_sha256=threshold_sha256,
    )


def select_sdc_policy(
    unan: SDCStats,
    hard: SDCStats | None = None,
    *,
    max_decoy_fpr: float = DEFAULT_SDC_MAX_DECOY_FPR,
    min_youden_j: float = DEFAULT_SDC_MIN_YOUDEN_J,
    hard_max_fpr: float = DEFAULT_SDC_HARD_MAX_FPR,
    hard_min_j: float = DEFAULT_SDC_HARD_MIN_J,
    use_gated_j: bool = True,
) -> SDCPolicyDecision:
    """Deterministic zero-label policy routing via Synthetic Decoy Calibration (SDC).

    Uses threshold-gated Youden's J (`youden_j_gated = tpr_match(cos >= theta_sdc) - fpr_decoy`)
    by default so multi-skill streams (where raw unthresholded tpr_match is bounded by ~1/K)
    do not over-abstain when the verifier cleanly accepts in-skill candidates above theta_sdc
    while rejecting mismatched decoys.

    Rules (no hardcoded cosine threshold, no base-rate-inflated F1):
      1. Degenerate guard: if `unan.degenerate` (0 matched or 0 decoy or 0 rules/rejects),
         abstain cleanly to lossless Adaptive SC@10 (`pool10_sc`).
      2. Sycophancy / low-discriminability circuit breaker: if `unan.fpr_decoy > max_decoy_fpr`
         OR `u_j < min_youden_j`, abstain cleanly to `pool10_sc`.
      3. Sharp contrastive regime: else if `hard` is provided, non-degenerate, and satisfies
         `hard.fpr_decoy <= hard_max_fpr` AND `h_j >= hard_min_j`, select
         `hard_only` (`min_positive_support=6`) with `hard.theta_sdc`.
      4. Conservative high-purity regime: else select `unanimous_only` (`min_positive_support=5`)
         with `unan.theta_sdc`.
    """
    u_j = unan.youden_j_gated if use_gated_j else unan.youden_j
    h_j = (hard.youden_j_gated if use_gated_j else hard.youden_j) if hard is not None else 0.0
    params = {
        "max_decoy_fpr": max_decoy_fpr,
        "min_youden_j": min_youden_j,
        "hard_max_fpr": hard_max_fpr,
        "hard_min_j": hard_min_j,
        "use_gated_j": float(use_gated_j),
    }
    if unan.degenerate:
        regime = "sdc_degenerate_abstain"
        write_scope = "none"
        fusion = "pool10_sc"
        min_sup = 5
        sel_th = None
        th_file = None
        th_sha = None
        syc = unan.fpr_decoy > max_decoy_fpr
        reason = (
            f"Degenerate unlabeled calibration (n_match={unan.n_match}, n_decoy={unan.n_decoy}, "
            f"fpr_decoy={unan.fpr_decoy:.3f}) -> circuit-breaker abstain to lossless pool10_sc."
        )
    elif unan.fpr_decoy > max_decoy_fpr or u_j < min_youden_j:
        regime = "sdc_sycophancy_abstain"
        write_scope = "none"
        fusion = "pool10_sc"
        min_sup = 5
        sel_th = None
        th_file = None
        th_sha = None
        syc = True
        reason = (
            f"Verifier failed decoy separation (fpr_decoy={unan.fpr_decoy:.3f} > {max_decoy_fpr:.2f} "
            f"or youden_j_eff={u_j:.3f} < {min_youden_j:.2f}) -> circuit-breaker abstain to pool10_sc."
        )
    elif (
        hard is not None
        and not hard.degenerate
        and hard.fpr_decoy <= hard_max_fpr
        and h_j >= hard_min_j
    ):
        regime = "sdc_sharp_hard"
        write_scope = "hard_only"
        fusion = "pool10_hard_rule"
        min_sup = 6
        sel_th = hard.theta_sdc
        th_file = hard.threshold_file or None
        th_sha = hard.threshold_sha256 or None
        syc = False
        reason = (
            f"Sharp decoy-verified discriminator (hard fpr_decoy={hard.fpr_decoy:.3f}, "
            f"youden_j_eff={h_j:.3f}, theta_sdc={hard.theta_sdc:.4f}) -> contrastive hard_only."
        )
    else:
        regime = "sdc_discriminative_unanimous"
        write_scope = "unanimous_only"
        fusion = "pool10_hard_rule"
        min_sup = 5
        sel_th = unan.theta_sdc
        th_file = unan.threshold_file or None
        th_sha = unan.threshold_sha256 or None
        syc = False
        reason = (
            f"Discriminative verifier (unan fpr_decoy={unan.fpr_decoy:.3f}, "
            f"youden_j_eff={u_j:.3f}, theta_sdc={unan.theta_sdc:.4f}) -> high-purity unanimous_only."
        )

    body = {
        "regime": regime,
        "selected_write_scope": write_scope,
        "selected_fusion": fusion,
        "selected_min_positive_support": min_sup,
        "selected_threshold": sel_th,
        "selected_threshold_file": th_file,
        "selected_threshold_sha256": th_sha,
        "sycophancy_flagged": syc,
        "reason": reason,
        "unan_sdc": asdict(unan),
        "hard_sdc": asdict(hard) if hard is not None else None,
        "controller_params": params,
        "labels_read": False,
    }
    return SDCPolicyDecision(**body, decision_sha256=_sha256_json(body))
