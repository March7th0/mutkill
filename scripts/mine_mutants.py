"""Mine and verify real surviving mutants across all 5 pinned OSS repos for MutKill.

Uses one pre-copied temp sandbox per worker thread (overwriting & restoring only the
single mutated file) so probing runs 10-20x faster than serial `copytree` while never
touching the cached clone.
"""

from __future__ import annotations

import ast
import json
import os
import queue
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGETS_DIR = REPO_ROOT.parent / ".mutkill-targets"
DATASET_DIR = REPO_ROOT / "dataset"

sys.path.insert(0, str(REPO_ROOT / "src"))

from mutkill.coverage_map import collect_line_coverage_map  # noqa: E402
from mutkill.mutator import Mutant, generate_file_mutants  # noqa: E402
from mutkill.proc import run_cmd  # noqa: E402


def _extract_context(source: str, lineno: int, end_lineno: int, max_lines: int = 120) -> str:
    lines = source.splitlines()
    try:
        tree = ast.parse(source)
    except SyntaxError:
        s = max(0, lineno - 15)
        e = min(len(lines), end_lineno + 15)
        return "\n".join(f"{i + 1:4d} | {lines[i]}" for i in range(s, e))

    best: ast.AST | None = None
    best_span = 10**9
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ns = getattr(node, "lineno", 1)
            ne = getattr(node, "end_lineno", ns)
            if ns <= lineno and end_lineno <= ne and (ne - ns) < best_span:
                best = node
                best_span = ne - ns

    if best is not None and best_span <= max_lines:
        s = max(0, getattr(best, "lineno", 1) - 1)
        e = min(len(lines), getattr(best, "end_lineno", lineno))
        decs = getattr(best, "decorator_list", [])
        if decs:
            s = max(0, min(s, decs[0].lineno - 1))
        return "\n".join(f"{i + 1:4d} | {lines[i]}" for i in range(s, e))

    half = max_lines // 2
    s = max(0, lineno - half)
    e = min(len(lines), end_lineno + half)
    return "\n".join(f"{i + 1:4d} | {lines[i]}" for i in range(s, e))


def _mine_one_repo(
    target: dict[str, Any],
    *,
    goal: int = 30,
    max_probes: int = 600,
    workers: int = 8,
    timeout_s: float = 8.0,
    seed: int = 20261231,
) -> list[dict[str, Any]]:
    name = str(target["name"])
    repo_dir = TARGETS_DIR / name
    src_subdir = str(target["src_subdir"])
    test_subdir = str(target["test_subdir"])
    pytest_args = tuple(str(x) for x in target.get("pytest_args", ()))

    t0 = time.perf_counter()
    print(f"[mine] {name}: collecting coverage map ...", flush=True)
    with tempfile.TemporaryDirectory(prefix=f"mutkill_cov_{name}_") as tmp:
        cov_map = collect_line_coverage_map(
            repo_dir, src_subdir, test_subdir, Path(tmp), pytest_args=pytest_args, timeout_s=60.0
        )

    candidates: list[tuple[Mutant, str, list[str]]] = []
    sources: dict[str, str] = {}
    for rel_path, line_to_nodeids in sorted(cov_map.items()):
        if not rel_path.endswith(".py"):
            continue
        if Path(rel_path).name == "__main__.py":
            continue
        fpath = repo_dir / rel_path
        if not fpath.is_file():
            continue
        source = fpath.read_text(encoding="utf-8", errors="replace")
        sources[rel_path] = source
        allowed_lines = set(line_to_nodeids.keys())
        file_mutants = generate_file_mutants(
            name, rel_path, source, allowed_lines=allowed_lines, max_per_file=500
        )
        for m in file_mutants:
            nodeids = line_to_nodeids.get(m.lineno, [])
            if nodeids:
                candidates.append((m, rel_path, nodeids))

    rng = random.Random(f"{seed}:{name}")
    rng.shuffle(candidates)

    # Interleave across operators, prioritizing non-UOI subtle boundary operators first
    op_priority = ["ROR", "AOR", "CRP", "LCR", "BCR", "UOI"]
    by_op: dict[str, list[tuple[Mutant, str, list[str]]]] = {}
    for item in candidates:
        by_op.setdefault(item[0].operator, []).append(item)
    interleaved: list[tuple[Mutant, str, list[str]]] = []
    idx = 0
    while True:
        added = False
        for op in op_priority:
            bucket = by_op.get(op, [])
            if idx < len(bucket):
                interleaved.append(bucket[idx])
                added = True
        if not added:
            break
        idx += 1

    print(
        f"[mine] {name}: generated {len(interleaved)} covered mutants "
        f"{ {op: len(by_op[op]) for op in op_priority if op in by_op} } "
        f"(cov={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )

    pool_items = interleaved[:max_probes]
    survivors: list[dict[str, Any]] = []
    seen_line: set[tuple[str, int]] = set()
    probed = 0
    killed = 0
    timed_out = 0

    with tempfile.TemporaryDirectory(prefix=f"mutkill_pool_{name}_") as pool_root:
        pool_path = Path(pool_root)
        sandbox_q: queue.Queue[Path] = queue.Queue()
        for wi in range(workers):
            sdir = pool_path / f"w{wi}"
            shutil.copytree(
                repo_dir,
                sdir,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"),
            )
            sandbox_q.put(sdir)

        def probe_one(item: tuple[Mutant, str, list[str]]) -> tuple[Mutant, str, list[str], str]:
            m, rel_path, nodeids = item
            orig_source = sources[rel_path]
            sdir = sandbox_q.get()
            target_file = sdir / rel_path
            try:
                target_file.write_text(
                    orig_source[: m.start_char] + m.mutated_text + orig_source[m.end_char :],
                    encoding="utf-8",
                )
                env = os.environ.copy()
                py_root = sdir / "src" if (sdir / "src").is_dir() else sdir
                env["PYTHONPATH"] = str(py_root)
                env["PYTHONNOUSERSITE"] = "1"
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                cmd = [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "--no-header",
                    "-x",
                    "-o",
                    "addopts=",
                    "-p",
                    "no:cacheprovider",
                    *pytest_args,
                    *nodeids[:40],
                ]
                res = run_cmd(cmd, cwd=sdir, env=env, timeout_s=timeout_s)
                if res.timed_out:
                    return m, rel_path, nodeids, "timeout"
                if res.returncode == 0:
                    return m, rel_path, nodeids, "survived"
                return m, rel_path, nodeids, "killed"
            finally:
                target_file.write_text(orig_source, encoding="utf-8")
                sandbox_q.put(sdir)

        # Submit in waves of 40 so we stop promptly once we hit `goal`
        wave_size = 40
        cursor = 0
        with ThreadPoolExecutor(max_workers=workers) as ex:
            while cursor < len(pool_items) and len(survivors) < goal:
                batch = [
                    it for it in pool_items[cursor : cursor + wave_size]
                    if (it[1], it[0].lineno) not in seen_line
                ]
                cursor += wave_size
                if not batch:
                    continue
                futs = [ex.submit(probe_one, it) for it in batch]
                for fut in as_completed(futs):
                    m, rel_path, nodeids, status = fut.result()
                    probed += 1
                    if status == "survived":
                        if (rel_path, m.lineno) in seen_line or len(survivors) >= goal:
                            continue
                        seen_line.add((rel_path, m.lineno))
                        survivors.append(
                            {
                                **m.to_dict(),
                                "repo_full": target["repo"],
                                "commit_sha": target["commit_sha"],
                                "src_subdir": src_subdir,
                                "covering_test_count": len(nodeids),
                                "covering_tests_sample": nodeids[:5],
                                "context": _extract_context(
                                    sources[rel_path], m.lineno, m.end_lineno
                                ),
                                "upstream_status": "survived",
                            }
                        )
                    elif status == "timeout":
                        timed_out += 1
                    else:
                        killed += 1
                print(
                    f"  [{name}] probed={probed}/{len(pool_items)} "
                    f"survivors={len(survivors)}/{goal} killed={killed} timeout={timed_out} "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

    op_counts: dict[str, int] = {}
    for s in survivors:
        op_counts[s["operator"]] = op_counts.get(s["operator"], 0) + 1
    print(
        f"[mine] {name}: DONE {len(survivors)} survivors in {time.perf_counter() - t0:.1f}s "
        f"(probed={probed}, ops={op_counts})",
        flush=True,
    )
    return survivors


def _balance_to_cap(
    per_repo: dict[str, list[dict[str, Any]]], cap: int
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep all mutants from tighter repos and trim richer repos evenly to hit `cap`."""

    total = sum(len(v) for v in per_repo.values())
    if total <= cap:
        flat: list[dict[str, Any]] = []
        counts: dict[str, int] = {}
        for k, v in per_repo.items():
            flat.extend(v)
            counts[k] = len(v)
        return flat, counts

    selected: dict[str, list[dict[str, Any]]] = {k: [] for k in per_repo}
    idx = 0
    kept = 0
    keys = list(per_repo.keys())
    while kept < cap:
        progressed = False
        for k in keys:
            if kept >= cap:
                break
            bucket = per_repo[k]
            if idx < len(bucket):
                selected[k].append(bucket[idx])
                kept += 1
                progressed = True
        if not progressed:
            break
        idx += 1

    flat = []
    counts = {}
    for k in keys:
        flat.extend(selected[k])
        counts[k] = len(selected[k])
    return flat, counts


def main() -> int:
    targets_payload = json.loads((DATASET_DIR / "targets.json").read_text(encoding="utf-8"))
    targets = targets_payload["targets"]
    goal_per_repo = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    total_cap = int(sys.argv[2]) if len(sys.argv) > 2 else 150

    per_repo: dict[str, list[dict[str, Any]]] = {}
    raw_counts: dict[str, int] = {}
    for target in targets:
        survivors = _mine_one_repo(target, goal=goal_per_repo)
        per_repo[target["name"]] = survivors
        raw_counts[target["name"]] = len(survivors)

    all_mutants, per_repo_counts = _balance_to_cap(per_repo, total_cap)

    payload = {
        "schema_version": 1,
        "goal_per_repo": goal_per_repo,
        "total_cap": total_cap,
        "total_mutants": len(all_mutants),
        "raw_per_repo_counts": raw_counts,
        "per_repo_counts": per_repo_counts,
        "mutants": all_mutants,
    }
    out_path = DATASET_DIR / "mutants.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(all_mutants)} balanced surviving mutants "
        f"(raw={raw_counts}, selected={per_repo_counts}) to {out_path}",
        flush=True,
    )
    return 0 if len(all_mutants) >= 140 else 1


if __name__ == "__main__":
    raise SystemExit(main())
