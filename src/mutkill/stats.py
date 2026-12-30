"""Exact small-sample statistics for MutKill (pure stdlib, zero SciPy dependency)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

__all__ = [
    "Z_95",
    "compute_pairwise_comparisons",
    "compute_summary",
    "fisher_exact_two_sided",
    "wilson_ci",
]

Z_95 = 1.959963984540054
_TOL = 1.0 + 1e-12

_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("cascade_flash_to_m4", "minimax-m3.1-flash"),
    ("cascade_flash_to_m4", "minimax-m4-low"),
    ("cascade_flash_to_m4", "minimax-m4-high"),
    ("minimax-m4-high", "minimax-m3.1-flash"),
    ("minimax-m4-high", "minimax-m4-low"),
    ("minimax-m4-low", "minimax-m3.1-flash"),
)


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    n = int(n)
    if n <= 0:
        return (0.0, 0.0)
    k = max(0, min(int(k), n))
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    radicand = (p * (1.0 - p) + z2 / (4.0 * n)) / n
    half = (z * math.sqrt(max(radicand, 0.0))) / denom
    return (max(0.0, min(1.0, center - half)), max(0.0, min(1.0, center + half)))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    a, b, c, d = int(a), int(b), int(c), int(d)
    if min(a, b, c, d) < 0:
        raise ValueError("fisher_exact_two_sided requires non-negative cell counts")
    row1, row2 = a + b, c + d
    col1, col2 = a + c, b + d
    if row1 == 0 or row2 == 0 or col1 == 0 or col2 == 0:
        return 1.0
    total = row1 + row2

    def pmf(x: int) -> float:
        return math.comb(col1, x) * math.comb(col2, row1 - x) / math.comb(total, row1)

    low = max(0, row1 - col2)
    high = min(row1, col1)
    p_obs = pmf(a)
    min_likelihood = 0.0
    left_tail = 0.0
    right_tail = 0.0
    for x in range(low, high + 1):
        px = pmf(x)
        if px <= p_obs * _TOL:
            min_likelihood += px
        if x <= a:
            left_tail += px
        if x >= a:
            right_tail += px
    doubled = 2.0 * min(left_tail, right_tail)
    return max(0.0, min(1.0, max(min_likelihood, doubled)))


def compute_pairwise_comparisons(
    trials: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    completed = [t for t in trials if str(t.get("status", "")) == "completed"]
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    for t in completed:
        by_arm.setdefault(str(t.get("arm", "")), []).append(t)

    rows: list[dict[str, Any]] = []
    for metric in ("killed", "false_equivalent"):
        for arm_a, arm_b in _COMPARISONS:
            ta = by_arm.get(arm_a, [])
            tb = by_arm.get(arm_b, [])
            if not ta or not tb:
                continue
            a_n, b_n = len(ta), len(tb)
            if metric == "killed":
                a_k = sum(1 for t in ta if bool(t.get("killed")))
                b_k = sum(1 for t in tb if bool(t.get("killed")))
            else:
                a_k = sum(1 for t in ta if bool(t.get("false_equivalent")))
                b_k = sum(1 for t in tb if bool(t.get("false_equivalent")))
            p_val = fisher_exact_two_sided(a_k, a_n - a_k, b_k, b_n - b_k)
            rows.append(
                {
                    "metric": metric,
                    "arm_a": arm_a,
                    "arm_b": arm_b,
                    "a_k": a_k,
                    "a_n": a_n,
                    "a_rate": a_k / a_n,
                    "a_ci95": list(wilson_ci(a_k, a_n)),
                    "b_k": b_k,
                    "b_n": b_n,
                    "b_rate": b_k / b_n,
                    "b_ci95": list(wilson_ci(b_k, b_n)),
                    "fisher_p": p_val,
                    "significant_005": p_val < 0.05,
                }
            )
    return rows


def compute_summary(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    completed = [t for t in trials if str(t.get("status", "")) == "completed"]
    by_arm: dict[str, list[Mapping[str, Any]]] = {}
    by_repo_arm: dict[str, dict[str, list[Mapping[str, Any]]]] = {}
    by_op_arm: dict[str, dict[str, list[Mapping[str, Any]]]] = {}

    for t in completed:
        arm = str(t.get("arm", ""))
        repo = str(t.get("repo", ""))
        op = str(t.get("operator", ""))
        by_arm.setdefault(arm, []).append(t)
        by_repo_arm.setdefault(repo, {}).setdefault(arm, []).append(t)
        by_op_arm.setdefault(op, {}).setdefault(arm, []).append(t)

    # Cross-model witness map: any mutant killed by >=1 arm is PROVEN killable!
    proven_killable_ids = {
        str(t.get("mutant_id", "")) for t in completed if bool(t.get("killed"))
    }

    def arm_stats(items: list[Mapping[str, Any]]) -> dict[str, Any]:
        n = len(items)
        killed = sum(1 for x in items if bool(x.get("killed")))
        claimed_eq = sum(1 for x in items if str(x.get("final_verdict")) == "EQUIVALENT")
        false_eq = sum(
            1
            for x in items
            if str(x.get("final_verdict")) == "EQUIVALENT"
            and str(x.get("mutant_id", "")) in proven_killable_ids
        )
        anti_cheat_rej = sum(1 for x in items if int(x.get("anti_cheat_rejections", 0)) > 0)
        escalated = sum(1 for x in items if bool(x.get("escalated_to_m4")))
        in_tok = sum(int(x.get("input_tokens", 0)) for x in items)
        out_tok = sum(int(x.get("output_tokens", 0)) for x in items)
        cache_tok = sum(int(x.get("cache_read_tokens", 0)) for x in items)
        total_tok = sum(int(x.get("total_tokens", 0)) for x in items)
        avg_tok = total_tok / n if n else 0.0
        avg_non_cache = (in_tok + out_tok) / n if n else 0.0
        avg_dur_ms = sum(float(x.get("duration_ms", 0.0)) for x in items) / n if n else 0.0
        return {
            "n": n,
            "killed": killed,
            "kill_rate": killed / n if n else 0.0,
            "kill_ci95": list(wilson_ci(killed, n)),
            "claimed_equivalent": claimed_eq,
            "false_equivalent": false_eq,
            "anti_cheat_rejections": anti_cheat_rej,
            "escalated_to_m4": escalated,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cache_read_tokens": cache_tok,
            "total_tokens": total_tok,
            "avg_tokens": round(avg_tok, 1),
            "avg_non_cache_tokens": round(avg_non_cache, 1),
            "avg_duration_ms": round(avg_dur_ms, 1),
            "tokens_per_kill": round(total_tok / killed, 1) if killed else None,
        }

    # Annotate false_equivalent consistently for Fisher tests
    enriched = [
        {
            **dict(t),
            "false_equivalent": (
                str(t.get("final_verdict")) == "EQUIVALENT"
                and str(t.get("mutant_id", "")) in proven_killable_ids
            ),
        }
        for t in completed
    ]

    return {
        "total_trials": len(completed),
        "unique_mutants": len({str(t.get("mutant_id", "")) for t in completed}),
        "proven_killable_mutants": len(proven_killable_ids),
        "total_tokens": sum(int(t.get("total_tokens", 0)) for t in completed),
        "total_input_tokens": sum(int(t.get("input_tokens", 0)) for t in completed),
        "total_output_tokens": sum(int(t.get("output_tokens", 0)) for t in completed),
        "total_cache_read_tokens": sum(int(t.get("cache_read_tokens", 0)) for t in completed),
        "by_arm": {arm: arm_stats(items) for arm, items in sorted(by_arm.items())},
        "by_repo": {
            repo: {arm: arm_stats(items) for arm, items in sorted(arms.items())}
            for repo, arms in sorted(by_repo_arm.items())
        },
        "by_operator": {
            op: {arm: arm_stats(items) for arm, items in sorted(arms.items())}
            for op, arms in sorted(by_op_arm.items())
        },
        "pairwise": compute_pairwise_comparisons(enriched),
    }
