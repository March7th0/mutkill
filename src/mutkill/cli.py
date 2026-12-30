"""CLI entry point for MutKill."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mutkill.anti_cheat import check_test_code
from mutkill.mutator import generate_file_mutants
from mutkill.report import write_html_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="mutkill",
        description="Mutation testing triage, anti-cheat AST gate, and bilingual HTML reporting.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_mut = sub.add_parser("mutate", help="Generate line-preserving AST mutants for a Python file")
    p_mut.add_argument("file", type=Path)
    p_mut.add_argument("--repo", default="local")
    p_mut.add_argument("--limit", type=int, default=20)

    p_chk = sub.add_parser("check-test", help="Run static AST anti-cheat gate on a pytest file")
    p_chk.add_argument("file", type=Path)

    p_rep = sub.add_parser("report", help="Render bilingual HTML report from results.json")
    p_rep.add_argument("results", type=Path)
    p_rep.add_argument("-o", "--output", type=Path, required=True)

    args = parser.parse_args(argv)
    if args.cmd == "mutate":
        src = args.file.read_text(encoding="utf-8")
        mutants = generate_file_mutants(args.repo, args.file.as_posix(), src, max_per_file=args.limit)
        print(json.dumps([m.to_dict() for m in mutants], indent=2, ensure_ascii=False))
        return 0
    if args.cmd == "check-test":
        src = args.file.read_text(encoding="utf-8")
        res = check_test_code(src)
        print(json.dumps(res.__dict__, indent=2, ensure_ascii=False))
        return 0 if res.ok else 1
    if args.cmd == "report":
        data = json.loads(args.results.read_text(encoding="utf-8"))
        write_html_report(data, args.output)
        print(f"Wrote report to {args.output}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
