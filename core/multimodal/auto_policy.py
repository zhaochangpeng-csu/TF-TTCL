"""Frozen zero-label calibration policy controller (Auto-MM-TTCL).

Selects the operating regime and write scope strictly from unlabeled `cal50`
calibration artifacts (frozen thresholds, verifier pass-through rate, and
calibration F1), eliminating manual post-hoc arm selection.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .rule_memory import load_frozen_threshold

# Preregistered frozen thresholds (locked before any confirmatory run).
DEFAULT_SYCOPHANCY_TH = 0.30
DEFAULT_SYCOPHANCY_ACCEPT = 0.85
DEFAULT_MIN_UNAN_F1 = 0.25
DEFAULT_SHARP_HARD_F1 = 0.65


def _sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class CalStats:
    threshold: float
    f1: float
    accept_rate: float
    verification_true: int
    verification_false: int
    threshold_file: str
    threshold_sha256: str


@dataclass(frozen=True)
class AutoPolicyDecision:
    regime: str
    selected_write_scope: str
    selected_fusion: str
    selected_min_positive_support: int
    selected_threshold_file: str | None
    selected_threshold_sha256: str | None
    sycophancy_flagged: bool
    reason: str
    unan_stats: dict[str, Any]
    hard_stats: dict[str, Any]
    controller_params: dict[str, float]
    labels_read: bool
    decision_sha256: str


def extract_cal_stats(threshold_path: Path | None, audit_path: Path | None = None) -> CalStats:
    """Extract strictly label-free calibration diagnostics from a frozen threshold artifact or audit."""
    if threshold_path is not None and threshold_path.is_file():
        th_obj = json.loads(threshold_path.read_text(encoding="utf-8"))
        if th_obj.get("labels_read") is True:
            raise ValueError("Calibration threshold artifact must be label-free")

        if "evidence" in th_obj:
            load_frozen_threshold(threshold_path)
            ev = th_obj["evidence"]
            theta = float(ev["selected_threshold"])
            f1 = float(ev["f1"])
            records = ev.get("records") or []
            v_true = sum(1 for r in records if r.get("vlm_applicable") is True)
            v_false = sum(1 for r in records if r.get("vlm_applicable") is False)
        else:
            theta = float(th_obj["threshold"])
            metrics = th_obj.get("metrics") or {}
            f1 = float(
                th_obj.get(
                    "f1",
                    metrics.get("f1", th_obj.get("best_f1", 0.0)),
                )
            )
            v_true = int(th_obj.get("verification_true", metrics.get("positives", 0)))
            v_false = int(th_obj.get("verification_false", metrics.get("negatives", 0)))

        if audit_path is not None and audit_path.is_file():
            audit_obj = json.loads(audit_path.read_text(encoding="utf-8"))
            if audit_obj.get("labels_read") is not False:
                raise ValueError("Calibration audit must confirm labels_read=False")
            v_true = int(audit_obj.get("verification_true", v_true))
            v_false = int(audit_obj.get("verification_false", v_false))

        total_v = v_true + v_false
        accept_rate = (v_true / total_v) if total_v > 0 else 0.0
        return CalStats(
            threshold=theta,
            f1=f1,
            accept_rate=accept_rate,
            verification_true=v_true,
            verification_false=v_false,
            threshold_file=str(threshold_path),
            threshold_sha256=_sha256_file(threshold_path),
        )

    # Degenerate calibration fallback (all-True sycophancy or all-False/empty judgments)
    if audit_path is None or not audit_path.is_file():
        raise FileNotFoundError("Either threshold_path or audit_path must exist")
    audit_obj = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit_obj.get("labels_read") is not False:
        raise ValueError("Calibration audit must confirm labels_read=False")
    v_true = int(audit_obj.get("verification_true", 0))
    v_false = int(audit_obj.get("verification_false", 0))
    if v_true > 0 and v_false == 0:
        return CalStats(
            threshold=0.0,
            f1=0.0,
            accept_rate=1.0,
            verification_true=v_true,
            verification_false=0,
            threshold_file="",
            threshold_sha256="",
        )
    return CalStats(
        threshold=1.0,
        f1=0.0,
        accept_rate=0.0,
        verification_true=0,
        verification_false=v_false,
        threshold_file="",
        threshold_sha256="",
    )


def select_auto_policy(
    unan: CalStats,
    hard: CalStats,
    *,
    sycophancy_th: float = DEFAULT_SYCOPHANCY_TH,
    sycophancy_accept: float = DEFAULT_SYCOPHANCY_ACCEPT,
    min_unan_f1: float = DEFAULT_MIN_UNAN_F1,
    sharp_hard_f1: float = DEFAULT_SHARP_HARD_F1,
) -> AutoPolicyDecision:
    """Frozen deterministic policy router for Auto-MM-TTCL.

    Rules (preregistered prior to confirmatory evaluation):
      1. Sycophancy Guard (Regime I):
         If theta_unan < sycophancy_th OR accept_rate_unan > sycophancy_accept:
           - Strictly forbid `hard_only` (blocks malignant error snowballing).
           - If f1_unan >= min_unan_f1: select `unanimous_only` + `pool10_hard_rule`.
           - Else: circuit-breaker abstain -> `none` + `pool10_sc` (lossless SC@10).
      2. Critical Discriminability (Regime II):
         Else if f1_hard < sharp_hard_f1:
           - Select `unanimous_only` + `pool10_hard_rule` with cal_unan threshold.
      3. Sharp Verifier (Regime III):
         Else (f1_hard >= sharp_hard_f1):
           - Select `hard_only` + `pool10_hard_rule` with cal_hard threshold.
    """
    sycophancy = (unan.threshold < sycophancy_th) or (unan.accept_rate > sycophancy_accept)
    if sycophancy:
        if unan.f1 >= min_unan_f1 and bool(unan.threshold_file):
            regime = "regime_1_sycophancy_unanimous"
            write_scope = "unanimous_only"
            fusion = "pool10_hard_rule"
            min_sup = 5
            th_file: str | None = unan.threshold_file
            th_sha: str | None = unan.threshold_sha256
            reason = (
                f"Sycophancy detected (theta_unan={unan.threshold:.4f}, "
                f"accept_unan={unan.accept_rate:.3f}); hard_only forbidden; "
                f"f1_unan={unan.f1:.4f} >= {min_unan_f1:.2f} -> unanimous_only."
            )
        else:
            regime = "regime_1_sycophancy_abstain"
            write_scope = "none"
            fusion = "pool10_sc"
            min_sup = 5
            th_file = None
            th_sha = None
            reason = (
                f"Sycophancy detected (theta_unan={unan.threshold:.4f}, "
                f"accept_unan={unan.accept_rate:.3f}) and f1_unan={unan.f1:.4f} < {min_unan_f1:.2f} "
                f"(or degenerate calibration) -> circuit-breaker fallback to stateless pool10_sc."
            )
    elif hard.f1 < sharp_hard_f1:
        if bool(unan.threshold_file):
            regime = "regime_2_critical_unanimous"
            write_scope = "unanimous_only"
            fusion = "pool10_hard_rule"
            min_sup = 5
            th_file = unan.threshold_file
            th_sha = unan.threshold_sha256
            reason = (
                f"Discriminative verifier without sharp hard-rule F1 "
                f"(theta_unan={unan.threshold:.4f}, f1_hard={hard.f1:.4f} < {sharp_hard_f1:.2f}) "
                f"-> high-reliability unanimous_only."
            )
        else:
            regime = "regime_2_degenerate_abstain"
            write_scope = "none"
            fusion = "pool10_sc"
            min_sup = 5
            th_file = None
            th_sha = None
            reason = (
                f"Degenerate calibration with no frozen unanimous threshold "
                f"(f1_hard={hard.f1:.4f} < {sharp_hard_f1:.2f}) -> safe fallback to stateless pool10_sc."
            )
    else:
        if bool(hard.threshold_file):
            regime = "regime_3_sharp_hard"
            write_scope = "hard_only"
            fusion = "pool10_hard_rule"
            min_sup = 6
            th_file = hard.threshold_file
            th_sha = hard.threshold_sha256
            reason = (
                f"Sharp verifier detected (f1_hard={hard.f1:.4f} >= {sharp_hard_f1:.2f}, "
                f"theta_hard={hard.threshold:.4f}) -> contrastive hard_only."
            )
        elif bool(unan.threshold_file):
            regime = "regime_2_critical_unanimous"
            write_scope = "unanimous_only"
            fusion = "pool10_hard_rule"
            min_sup = 5
            th_file = unan.threshold_file
            th_sha = unan.threshold_sha256
            reason = (
                f"Missing hard threshold file; falling back to frozen unanimous_only "
                f"(theta_unan={unan.threshold:.4f})."
            )
        else:
            regime = "regime_2_degenerate_abstain"
            write_scope = "none"
            fusion = "pool10_sc"
            min_sup = 5
            th_file = None
            th_sha = None
            reason = "No frozen threshold available -> safe fallback to stateless pool10_sc."

    params = {
        "sycophancy_th": sycophancy_th,
        "sycophancy_accept": sycophancy_accept,
        "min_unan_f1": min_unan_f1,
        "sharp_hard_f1": sharp_hard_f1,
    }
    body = {
        "regime": regime,
        "selected_write_scope": write_scope,
        "selected_fusion": fusion,
        "selected_min_positive_support": min_sup,
        "selected_threshold_file": th_file,
        "selected_threshold_sha256": th_sha,
        "sycophancy_flagged": sycophancy,
        "reason": reason,
        "unan_stats": asdict(unan),
        "hard_stats": asdict(hard),
        "controller_params": params,
        "labels_read": False,
    }
    return AutoPolicyDecision(**body, decision_sha256=_sha256_json(body))
