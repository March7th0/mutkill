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
    if int(bundle.get("error_count", -1)) != 0 or list(bundle.get("errors") or []):
        print("ERROR: non-zero error_count or non-empty errors list", file=sys.stderr)
        return 1
    if len(trials) != args.expected_min or int(bundle.get("completed_trials", -1)) != len(trials):
        print(
            f"ERROR: expected exact {args.expected_min} trials, got {len(trials)}",
            file=sys.stderr,
        )
        return 1

    seen_ids: set[str] = set()
    seen_cells: set[tuple[str, str]] = set()
    for t in trials:
        tid = str(t.get("trial_id", ""))
        if not tid or tid in seen_ids:
            print(f"ERROR: duplicate or empty trial_id: {tid!r}", file=sys.stderr)
            return 1
        seen_ids.add(tid)
        cell = (str(t.get("arm", "")), str(t.get("mutant_id", "")))
        if cell in seen_cells or not all(cell):
            print(f"ERROR: invalid or duplicate (arm, mutant_id) cell {cell!r} in {tid}", file=sys.stderr)
            return 1
        seen_cells.add(cell)
        if t.get("status") != "completed":
            print(f"ERROR: non-completed trial: {tid}", file=sys.stderr)
            return 1
        tin, tout, tcache, ttot = (
            t.get("input_tokens"),
            t.get("output_tokens"),
            t.get("cache_read_tokens"),
            t.get("total_tokens"),
        )
        if any(type(v) is not int or v < 0 for v in (tin, tout, tcache, ttot)) or ttot <= 0:
            print(f"ERROR: invalid token types/values in {tid}", file=sys.stderr)
            return 1
        if tin + tout + tcache != ttot:
            print(
                f"ERROR: token arithmetic mismatch in {tid}: {tin}+{tout}+{tcache}!={ttot}",
                file=sys.stderr,
            )
            return 1
        turn_models = list(t.get("turn_models") or [])
        turn_actual = list(t.get("turn_actual_models") or [])
        if not turn_models or not turn_actual:
            print(f"ERROR: missing turn model provenance in {tid}", file=sys.stderr)
            return 1
        for m in turn_models:
            if not str(m).startswith("minimax/") or "custom_provider" in str(m):
                print(f"ERROR: disallowed model {m!r} in {tid}", file=sys.stderr)
                return 1
        if turn_actual != turn_models:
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
        if not t.get("killed") and t.get("final_oracle_status") == "killed":
            print(f"ERROR: unkilled trial marked killed in {tid}", file=sys.stderr)
            return 1

    recomputed = compute_summary(trials)
    stored = bundle.get("summary", {})
    if recomputed != stored:
        print("ERROR: full summary mismatch between recomputed and stored bundle", file=sys.stderr)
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
