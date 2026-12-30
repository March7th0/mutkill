"""CLI wrapper to run the MutKill 4-arm × 150-mutant benchmark."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGETS_DIR = REPO_ROOT.parent / ".mutkill-targets"
sys.path.insert(0, str(REPO_ROOT / "src"))

from mutkill.benchmark import run_benchmark  # noqa: E402
from mutkill.report import write_html_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mutants", type=Path, default=REPO_ROOT / "dataset" / "mutants.json")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "benchmark" / "results")
    parser.add_argument("--targets-dir", type=Path, default=TARGETS_DIR)
    parser.add_argument("--limit-mutants", type=int, default=None)
    parser.add_argument("--llm-concurrency", type=int, default=6)
    parser.add_argument("--worker-concurrency", type=int, default=3)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--m4-effort", default="high")
    parser.add_argument("--llm-timeout", type=int, default=180)
    args = parser.parse_args()

    bundle = run_benchmark(
        args.mutants,
        args.targets_dir,
        args.results_dir,
        limit_mutants=args.limit_mutants,
        llm_concurrency=args.llm_concurrency,
        worker_concurrency=args.worker_concurrency,
        resume=not args.no_resume,
        m4_effort=args.m4_effort,
        llm_timeout_s=args.llm_timeout,
    )
    report_path = args.results_dir / "report.html"
    write_html_report(bundle, report_path)
    print(
        f"[bench] DONE completed={bundle['completed_trials']}/{bundle['expected_trials']} "
        f"errors={bundle['error_count']} report={report_path}",
        flush=True,
    )
    return 0 if bundle["completed_trials"] == bundle["expected_trials"] and bundle["error_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
