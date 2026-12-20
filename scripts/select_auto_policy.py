#!/usr/bin/env python3
"""Select frozen Auto-MM-TTCL policy strictly from unlabeled cal50 calibration outputs."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.multimodal.auto_policy import (
    DEFAULT_MIN_UNAN_F1,
    DEFAULT_SHARP_HARD_F1,
    DEFAULT_SYCOPHANCY_ACCEPT,
    DEFAULT_SYCOPHANCY_TH,
    extract_cal_stats,
    select_auto_policy,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Zero-label Auto-MM-TTCL policy selector.")
    p.add_argument("--cal-unan-threshold", type=Path, required=True)
    p.add_argument("--cal-hard-threshold", type=Path, required=True)
    p.add_argument("--cal-unan-audit", type=Path, default=None)
    p.add_argument("--cal-hard-audit", type=Path, default=None)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sycophancy-th", type=float, default=DEFAULT_SYCOPHANCY_TH)
    p.add_argument("--sycophancy-accept", type=float, default=DEFAULT_SYCOPHANCY_ACCEPT)
    p.add_argument("--min-unan-f1", type=float, default=DEFAULT_MIN_UNAN_F1)
    p.add_argument("--sharp-hard-f1", type=float, default=DEFAULT_SHARP_HARD_F1)
    a = p.parse_args()

    unan = extract_cal_stats(a.cal_unan_threshold, a.cal_unan_audit)
    hard = extract_cal_stats(a.cal_hard_threshold, a.cal_hard_audit)
    decision = select_auto_policy(
        unan,
        hard,
        sycophancy_th=a.sycophancy_th,
        sycophancy_accept=a.sycophancy_accept,
        min_unan_f1=a.min_unan_f1,
        sharp_hard_f1=a.sharp_hard_f1,
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(decision)
    a.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
