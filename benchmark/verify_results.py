"""Mechanical integrity verifier for MutKill `benchmark/results/results.json`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from mutkill.stats import compute_summary  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results", type=Path, default=REPO_ROOT / "benchmark" / "results" / "results.json"
    )
    parser.add_argument("--expected-min", type=int, default=600)
    args = parser.parse_args()

    if not args.results.is_file():
        print(f"ERROR: missing results file: {args.results}", file=sys.stderr)
        return 1

    bundle = json.loads(args.results.read_text(encoding="utf-8"))
    trials = list(bundle.get("trials", []))
    if len(trials) < args.expected_min:
        print(
            f"ERROR: expected >= {args.expected_min} trials, got {len(trials)}",
            file=sys.stderr,
        )
        return 1

    seen_ids: set[str] = set()
    for t in trials:
        tid = str(t.get("trial_id", ""))
        if not tid or tid in seen_ids:
            print(f"ERROR: duplicate or empty trial_id: {tid!r}", file=sys.stderr)
            return 1
        seen_ids.add(tid)
        if t.get("status") != "completed":
            print(f"ERROR: non-completed trial: {tid}", file=sys.stderr)
            return 1
        if int(t.get("total_tokens", 0)) <= 0:
            print(f"ERROR: zero-token trial: {tid}", file=sys.stderr)
            return 1
        turn_models = list(t.get("turn_models", []))
        turn_actual = list(t.get("turn_actual_models", []))
        for m in turn_models:
            if not str(m).startswith("minimax/") or "custom_provider" in str(m):
                print(f"ERROR: disallowed model {m!r} in {tid}", file=sys.stderr)
                return 1
        if turn_actual and turn_actual != turn_models:
            print(
                f"ERROR: silent model fallback detected in {tid}: "
                f"requested={turn_models} actual={turn_actual}",
                file=sys.stderr,
            )
            return 1
        if t.get("killed") and not str(t.get("winning_test_code", "")).strip():
            print(f"ERROR: killed trial missing winning_test_code: {tid}", file=sys.stderr)
            return 1
        if t.get("killed") and t.get("final_oracle_status") != "killed":
            print(f"ERROR: inconsistent oracle status in {tid}", file=sys.stderr)
            return 1

    recomputed = compute_summary(trials)
    stored = bundle.get("summary", {})
    if recomputed["total_trials"] != stored.get("total_trials"):
        print("ERROR: summary total_trials mismatch", file=sys.stderr)
        return 1
    if recomputed["total_tokens"] != stored.get("total_tokens"):
        print("ERROR: summary total_tokens mismatch", file=sys.stderr)
        return 1
    if recomputed["proven_killable_mutants"] != stored.get("proven_killable_mutants"):
        print("ERROR: summary proven_killable_mutants mismatch", file=sys.stderr)
        return 1

    print(
        f"VERIFY_RESULTS_OK trials={len(trials)} "
        f"mutants={recomputed['unique_mutants']} "
        f"proven_killable={recomputed['proven_killable_mutants']} "
        f"tokens={recomputed['total_tokens']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
