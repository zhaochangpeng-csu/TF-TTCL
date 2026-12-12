#!/usr/bin/env python3
"""Offline label-gated scoring & continual learning-curve analysis for Direction A (v8 continual streams)."""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.audit_rule_memory import audit


def exact_sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(a: list[float], b: list[float], n_boot: int = 10000, seed: int = 20261212) -> tuple[float, float]:
    assert len(a) == len(b)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def compare_pair(a: list[float], b: list[float]) -> dict[str, Any]:
    wins = sum(1 for x, y in zip(a, b) if x > y)
    losses = sum(1 for x, y in zip(a, b) if x < y)
    ties = len(a) - wins - losses
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    lo, hi = paired_bootstrap_ci(a, b)
    return {
        "mean_a": round(mean_a * 100, 2),
        "mean_b": round(mean_b * 100, 2),
        "diff_pp": round((mean_a - mean_b) * 100, 2),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "sign_p": round(exact_sign_test_p(wins, losses), 4),
        "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)],
    }


def extract_letter(row_arm: dict[str, Any]) -> str:
    ans = str(row_arm.get("answer") or "").strip().lower()
    if len(ans) == 1 and "a" <= ans <= "e":
        return ans
    fa = str(row_arm.get("final_answer") or "")
    m = re.search(r"\\boxed\{\s*\(?([A-Ea-e])\)?\s*\}", fa)
    if m:
        return m.group(1).lower()
    return ""


def load_scienceqa_targets(canonical_jsonl: Path, ids: set[str]) -> dict[str, str]:
    targets: dict[str, str] = {}
    for line in canonical_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = str(r["id"])
        if sid in ids:
            ans_idx = int(r["answer"])
            targets[sid] = chr(ord("a") + ans_idx)
    if len(targets) != len(ids):
        raise ValueError(f"ScienceQA targets missing: found {len(targets)} / {len(ids)}")
    return targets


def load_mathvista_targets(parquet_path: Path, ids: set[str]) -> dict[str, str]:
    import pyarrow.parquet as pq
    rows = pq.read_table(parquet_path, columns=["pid", "choices", "answer"]).to_pylist()
    targets: dict[str, str] = {}
    for r in rows:
        pid = str(r["pid"])
        if pid not in ids:
            continue
        choices = [str(c).strip() for c in (r.get("choices") or [])]
        ans = str(r.get("answer") or "").strip()
        if ans in choices:
            targets[pid] = chr(ord("a") + choices.index(ans))
        else:
            # Fallback case-insensitive match
            lower_choices = [c.lower() for c in choices]
            if ans.lower() in lower_choices:
                targets[pid] = chr(ord("a") + lower_choices.index(ans.lower()))
            elif len(ans) == 1 and ans.lower() in ("a", "b", "c", "d", "e"):
                targets[pid] = ans.lower()
            else:
                raise ValueError(f"Cannot map MathVista answer {ans!r} to choices {choices!r} for pid={pid}")
    if len(targets) != len(ids):
        raise ValueError(f"MathVista targets missing: found {len(targets)} / {len(ids)}")
    return targets


def stream_resources(run_dir: Path, worker_log: Path | None = None) -> dict[str, Any]:
    rows = [json.loads(l) for l in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    calls = sum(len(r["arms"]["tf_ttcl_mm_direct"]["calls"]) for r in rows)
    in_tok = sum(int(r["arms"]["tf_ttcl_mm_direct"]["usage"].get("prompt_tokens", 0)) for r in rows)
    out_tok = sum(int(r["arms"]["tf_ttcl_mm_direct"]["usage"].get("completion_tokens", 0)) for r in rows)
    wall_s = None
    if worker_log and worker_log.is_file():
        txt = worker_log.read_text(encoding="utf-8", errors="replace")
        m1 = re.search(r"START=(\S+)", txt)
        m2 = re.search(r"END=(\S+)", txt)
        if m1 and m2:
            from datetime import datetime
            wall_s = round((datetime.fromisoformat(m2.group(1)) - datetime.fromisoformat(m1.group(1))).total_seconds(), 1)
    return {"calls": calls, "prompt_tokens": in_tok, "completion_tokens": out_tok, "wall_s": wall_s}


def score_dataset(dataset: str, eval_root: Path, splits_root: Path, source_path: Path) -> dict[str, Any]:
    res_dir = eval_root / "results"
    if (res_dir / "exit-code").read_text().strip() != "0":
        raise ValueError(f"{eval_root} exit-code != 0")

    stream_names = {
        "v8_hard_recurrent": f"{dataset}_v8_hard_recurrent",
        "v8_hard_shuffled": f"{dataset}_v8_hard_shuffled",
        "sc10": f"{dataset}_sc10",
        "acg_lite": f"{dataset}_acg_lite",
    }
    audits = {}
    streams: dict[str, dict[str, dict]] = {}
    raw_lists: dict[str, list[dict]] = {}
    resources = {}

    # STRICT LABEL GATE: audit EVERY stream before opening any target labels!
    for key, sname in stream_names.items():
        sdir = res_dir / sname
        if (sdir / "exit-code").read_text().strip() != "0":
            raise ValueError(f"{sname} exit-code != 0")
        audits[key] = audit(sdir / "run", 100)
        rows = [json.loads(l) for l in (sdir / "run" / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
        raw_lists[key] = rows
        streams[key] = {str(r["sample_id"]): r for r in rows}
        resources[key] = stream_resources(sdir / "run", sdir / "worker.log")

    manifest = json.loads((splits_root / "manifest.json").read_text(encoding="utf-8"))
    ordered_ids = [str(x) for x in manifest["splits"]["evaluation"]["ids"]]
    domains = list(manifest["splits"]["evaluation"]["domains"])
    domain_order = list(manifest["domain_order"])
    id_set = set(ordered_ids)
    for key, mp in streams.items():
        if set(mp.keys()) != id_set:
            raise ValueError(f"ID mismatch in {key}")

    # Gate passed -> now open gold labels
    if dataset == "scienceqa_img":
        targets = load_scienceqa_targets(source_path, id_set)
    else:
        targets = load_mathvista_targets(source_path, id_set)

    # Extract per-sample binary correctness aligned to ordered_ids (domain-recurrent order!)
    scores: dict[str, list[float]] = {
        "greedy": [],
        "sc5": [],
        "acg_lite": [],
        "sc10": [],
        "v8_hard_shuffled": [],
        "v8_hard_recurrent": [],
    }
    for sid in ordered_ids:
        gold = targets[sid]
        scores["greedy"].append(1.0 if extract_letter(streams["sc10"][sid]["arms"]["greedy"]) == gold else 0.0)
        scores["sc5"].append(1.0 if extract_letter(streams["sc10"][sid]["arms"]["vote_no_rewrite"]) == gold else 0.0)
        scores["acg_lite"].append(1.0 if extract_letter(streams["acg_lite"][sid]["arms"]["tf_ttcl_mm_direct"]) == gold else 0.0)
        scores["sc10"].append(1.0 if extract_letter(streams["sc10"][sid]["arms"]["tf_ttcl_mm_direct"]) == gold else 0.0)
        scores["v8_hard_shuffled"].append(1.0 if extract_letter(streams["v8_hard_shuffled"][sid]["arms"]["tf_ttcl_mm_direct"]) == gold else 0.0)
        scores["v8_hard_recurrent"].append(1.0 if extract_letter(streams["v8_hard_recurrent"][sid]["arms"]["tf_ttcl_mm_direct"]) == gold else 0.0)

    # Domain breakdown & Early (1-12) vs Late (13-25) continual learning curve
    per_domain = {}
    early_idx, late_idx = [], []
    for dom in domain_order:
        idxs = [i for i, d in enumerate(domains) if d == dom]
        half = len(idxs) // 2  # 12 early, 13 late
        e_i, l_i = idxs[:half], idxs[half:]
        early_idx.extend(e_i)
        late_idx.extend(l_i)
        per_domain[dom] = {
            "n": len(idxs),
            "acc": {k: round(100.0 * sum(scores[k][i] for i in idxs) / len(idxs), 2) for k in scores},
            "early_1_12": {k: round(100.0 * sum(scores[k][i] for i in e_i) / len(e_i), 2) for k in ("sc5", "sc10", "v8_hard_shuffled", "v8_hard_recurrent")},
            "late_13_25": {k: round(100.0 * sum(scores[k][i] for i in l_i) / len(l_i), 2) for k in ("sc5", "sc10", "v8_hard_shuffled", "v8_hard_recurrent")},
        }

    early_vs_late = {
        "early_n": len(early_idx),
        "late_n": len(late_idx),
        "early_acc": {k: round(100.0 * sum(scores[k][i] for i in early_idx) / len(early_idx), 2) for k in scores},
        "late_acc": {k: round(100.0 * sum(scores[k][i] for i in late_idx) / len(late_idx), 2) for k in scores},
        "early_v8_vs_sc10": compare_pair([scores["v8_hard_recurrent"][i] for i in early_idx], [scores["sc10"][i] for i in early_idx]),
        "late_v8_vs_sc10": compare_pair([scores["v8_hard_recurrent"][i] for i in late_idx], [scores["sc10"][i] for i in late_idx]),
        "late_v8_rec_vs_shuf": compare_pair([scores["v8_hard_recurrent"][i] for i in late_idx], [scores["v8_hard_shuffled"][i] for i in late_idx]),
    }

    # Analyze conditioned samples in v8_hard_recurrent vs sc10
    cond_ids = [
        str(r["sample_id"]) for r in raw_lists["v8_hard_recurrent"]
        if (r["rule_memory"].get("pool10") or {}).get("rules_conditioned")
    ]
    cond_idxs = [ordered_ids.index(sid) for sid in cond_ids]
    cond_analysis = {
        "disagreement_count": audits["v8_hard_recurrent"]["pool10_runs"],
        "rules_conditioned_count": len(cond_idxs),
        "rules_written": audits["v8_hard_recurrent"]["rule_count"],
        "write_gated_easy": audits["v8_hard_recurrent"]["write_gated_easy"],
        "write_gated_low_consensus": audits["v8_hard_recurrent"]["write_gated_low_consensus"],
        "on_conditioned_v8_vs_sc10": (
            compare_pair([scores["v8_hard_recurrent"][i] for i in cond_idxs], [scores["sc10"][i] for i in cond_idxs])
            if cond_idxs else None
        ),
        "on_conditioned_v8_vs_sc5": (
            compare_pair([scores["v8_hard_recurrent"][i] for i in cond_idxs], [scores["sc5"][i] for i in cond_idxs])
            if cond_idxs else None
        ),
    }

    comparisons = {
        f"v8_hard_recurrent_vs_{b}": compare_pair(scores["v8_hard_recurrent"], scores[b])
        for b in ("greedy", "sc5", "acg_lite", "sc10", "v8_hard_shuffled")
    }
    comparisons["v8_hard_shuffled_vs_sc10"] = compare_pair(scores["v8_hard_shuffled"], scores["sc10"])
    comparisons["sc10_vs_sc5"] = compare_pair(scores["sc10"], scores["sc5"])
    comparisons["sc10_vs_acg_lite"] = compare_pair(scores["sc10"], scores["acg_lite"])

    return {
        "dataset": dataset,
        "n": len(ordered_ids),
        "accuracy_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in scores.items()},
        "comparisons": comparisons,
        "early_vs_late": early_vs_late,
        "per_domain": per_domain,
        "conditioned_analysis": cond_analysis,
        "audits": audits,
        "resources": resources,
        "_raw_scores": scores,
        "_early_idx": early_idx,
        "_late_idx": late_idx,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sqa-eval", type=Path, required=True)
    p.add_argument("--sqa-splits", type=Path, required=True)
    p.add_argument("--sqa-source", type=Path, required=True)
    p.add_argument("--mv-eval", type=Path, required=True)
    p.add_argument("--mv-splits", type=Path, required=True)
    p.add_argument("--mv-source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    sqa = score_dataset("scienceqa_img", a.sqa_eval, a.sqa_splits, a.sqa_source)
    mv = score_dataset("mathvista_mc", a.mv_eval, a.mv_splits, a.mv_source)

    pooled_scores = {k: sqa["_raw_scores"][k] + mv["_raw_scores"][k] for k in sqa["_raw_scores"]}
    pooled_early = sqa["_early_idx"] + [100 + i for i in mv["_early_idx"]]
    pooled_late = sqa["_late_idx"] + [100 + i for i in mv["_late_idx"]]

    pooled = {
        "n": 200,
        "accuracy_pct": {k: round(100.0 * sum(v) / len(v), 2) for k, v in pooled_scores.items()},
        "comparisons": {
            f"v8_hard_recurrent_vs_{b}": compare_pair(pooled_scores["v8_hard_recurrent"], pooled_scores[b])
            for b in ("greedy", "sc5", "acg_lite", "sc10", "v8_hard_shuffled")
        },
        "early_vs_late": {
            "early_v8_vs_sc10": compare_pair([pooled_scores["v8_hard_recurrent"][i] for i in pooled_early], [pooled_scores["sc10"][i] for i in pooled_early]),
            "late_v8_vs_sc10": compare_pair([pooled_scores["v8_hard_recurrent"][i] for i in pooled_late], [pooled_scores["sc10"][i] for i in pooled_late]),
            "late_v8_rec_vs_shuf": compare_pair([pooled_scores["v8_hard_recurrent"][i] for i in pooled_late], [pooled_scores["v8_hard_shuffled"][i] for i in pooled_late]),
        },
    }

    for d in (sqa, mv):
        d.pop("_raw_scores", None)
        d.pop("_early_idx", None)
        d.pop("_late_idx", None)

    report = {"scienceqa_img": sqa, "mathvista_mc": mv, "pooled_200": pooled}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "sqa_acc": sqa["accuracy_pct"],
        "mv_acc": mv["accuracy_pct"],
        "pooled_acc": pooled["accuracy_pct"],
        "pooled_v8_vs_sc10": pooled["comparisons"]["v8_hard_recurrent_vs_sc10"],
        "pooled_v8_vs_shuf": pooled["comparisons"]["v8_hard_recurrent_vs_v8_hard_shuffled"],
        "pooled_late_v8_vs_sc10": pooled["early_vs_late"]["late_v8_vs_sc10"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
