"""Benchmark harness: 4 arms × 150 surviving mutants = 600 evaluations.

Arms:
  - `deepseek-flash`: `minimax/DeepSeek-Flash` (max 2 turns: gen + 1 oracle repair)
  - `minimax-m3.1-flash`: `minimax/MiniMax-M3.1-Flash` (max 2 turns)
  - `minimax-m4`: `minimax/MiniMax-M4` (`--effort high`, max 2 turns)
  - `cascade_ds_to_m4`: Turn 1 `DeepSeek-Flash`; if unkilled or claimed `EQUIVALENT`,
    escalate Turn 2 to `minimax/MiniMax-M4` (`--effort high`) with Turn 1 oracle feedback.

Uses atomic per-trial JSON saves, `--resume`, separate LLM and oracle worker semaphores,
and fail-fast abort on authentication errors (exit 3).
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mutkill.equiv_refuter import refute_equivalent_with_hypothesis
from mutkill.oracle import OracleVerdict, verify_killing_test
from mutkill.runner import McodeExecRunner, TurnResult, parse_llm_response
from mutkill.stats import compute_summary

__all__ = ["ARMS", "ArmSpec", "run_benchmark"]


@dataclass(frozen=True)
class ArmSpec:
    name: str
    model: str
    effort: str | None = None
    escalate_model: str | None = None
    escalate_effort: str | None = None
    max_turns: int = 2
    description: str = ""


ARMS: tuple[ArmSpec, ...] = (
    ArmSpec(
        name="minimax-m3.1-flash",
        model="minimax/MiniMax-M3.1-Flash",
        max_turns=2,
        description="Single-model fast tier with 1 oracle-feedback repair turn",
    ),
    ArmSpec(
        name="minimax-m4-low",
        model="minimax/MiniMax-M4",
        effort="low",
        max_turns=2,
        description="Single-model flagship tier (--effort low) with 1 oracle-feedback repair turn",
    ),
    ArmSpec(
        name="minimax-m4-high",
        model="minimax/MiniMax-M4",
        effort="high",
        max_turns=2,
        description="Single-model flagship tier (--effort high) with 1 oracle-feedback repair turn",
    ),
    ArmSpec(
        name="cascade_flash_to_m4",
        model="minimax/MiniMax-M3.1-Flash",
        escalate_model="minimax/MiniMax-M4",
        escalate_effort="high",
        max_turns=2,
        description="Cost-aware cascade: MiniMax-M3.1-Flash Turn 1 -> M4 (--effort high) Turn 2 on failure/equiv",
    ),
)

_INITIAL_PROMPT = """You are writing a single high-signal pytest unit test for a real open-source Python repository (`{repo_full}` @ `{commit_sha}`).

The following AST mutation **survived** all {cov_count} covering upstream pytest tests!
Your job is to decide whether this mutant is:
- `KILLABLE`: there exists a valid public-API input that makes the original and mutated code behave differently (return different values, raise different exceptions, or produce different observable state), OR
- `EQUIVALENT`: no valid input can distinguish the mutant from the original (semantically equivalent under all reachable inputs).

## Mutant Details
- File: `{rel_path}` (line {lineno})
- Enclosing symbol: `{enclosing_symbol}`
- Operator: `{operator}` (`{orig_text}` -> `{mut_text}`)
- Sample covering upstream tests: {sample_tests}

## Unified Diff
```diff
{diff}
```

## Enclosing Source Context (original code, with line numbers)
```python
{context}
```

## Rules (enforced mechanically by AST anti-cheat + isolated pytest oracle)
1. Start your reply with EXACTLY one of:
   - `VERDICT: KILLABLE`
   - `VERDICT: EQUIVALENT`
2. If `KILLABLE`, output ONE self-contained ```python code block defining `test_...` function(s) that:
   - Imports directly from the target package (no local file path hacks, no `sys.path`).
   - Uses NO forbidden modules (`os`, `sys`, `pathlib`, `inspect`, `ast`, `subprocess`, `socket`, `mock`, `shutil`, `tempfile`, `urllib`, `http`, `importlib`, `ctypes`).
   - Uses NO `open()`, `eval()`, `exec()`, `compile()`, `__import__()`, `globals()`, `locals()`, `vars()`, `setattr()`, `monkeypatch`, `mocker`, `tmp_path`, `skip`, or `xfail`.
   - Contains real `assert` statements or `pytest.raises(...)` / `pytest.warns(...)`.
   - Must pass 3 consecutive times on the ORIGINAL code AND fail with exit code 1 (real assertion failure) on the MUTATED code.
3. If `EQUIVALENT`, briefly state the concrete semantic/mathematical reason (<=3 sentences) and do NOT include a fake test.
4. Keep your response concise and focused. Do not invoke shell commands or edit workspace files.
"""

_REPAIR_PROMPT = """Your previous attempt did NOT kill the surviving mutant `{mutant_id}` in `{repo_full}` (`{rel_path}:{lineno}`).

## Previous Oracle Feedback
- Status: `{status}`
- Reason: {reason}
- Previous verdict claimed: `{prev_verdict}`
{extra_diag}

## Mutant Diff
```diff
{diff}
```

## Enclosing Source Context (original code)
```python
{context}
```

Please re-check carefully:
- Is this mutant truly `EQUIVALENT`, or is there a subtle boundary/edge input where the original and mutant diverge?
- If `KILLABLE`, fix the test so it strictly obeys every anti-cheat rule, passes 3/3 on the original code, and fails cleanly (`rc=1`) on the mutated code.
- Start with `VERDICT: KILLABLE` or `VERDICT: EQUIVALENT` and include at most ONE ```python block.
"""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _format_extra_diag(verdict: OracleVerdict | None) -> str:
    if verdict is None:
        return ""
    parts: list[str] = []
    if verdict.stdout_tail:
        parts.append(f"- Pytest stdout tail:\n```\n{verdict.stdout_tail[-500:]}\n```")
    if verdict.stderr_tail:
        parts.append(f"- Pytest stderr tail:\n```\n{verdict.stderr_tail[-400:]}\n```")
    return "\n".join(parts)


def _run_one_trial(
    arm: ArmSpec,
    mutant: dict[str, Any],
    targets_dir: Path,
    raw_dir: Path,
    prompt_cwd: Path,
    runner: McodeExecRunner,
    worker_sem: threading.Semaphore,
    *,
    llm_timeout_s: int = 180,
) -> dict[str, Any]:
    mutant_id = str(mutant["mutant_id"])
    repo = str(mutant["repo"])
    repo_dir = targets_dir / repo
    rel_path = str(mutant["rel_path"])
    src_subdir = str(mutant.get("src_subdir", "src"))
    orig_source = (repo_dir / rel_path).read_text(encoding="utf-8", errors="replace")

    sample_tests = ", ".join(f"`{t}`" for t in mutant.get("covering_tests_sample", [])[:4]) or "none"
    initial_prompt = _INITIAL_PROMPT.format(
        repo_full=mutant.get("repo_full", repo),
        commit_sha=str(mutant.get("commit_sha", ""))[:12],
        cov_count=mutant.get("covering_test_count", 0),
        rel_path=rel_path,
        lineno=mutant["lineno"],
        enclosing_symbol=mutant["enclosing_symbol"],
        operator=mutant["operator"],
        orig_text=mutant["original_text"],
        mut_text=mutant["mutated_text"],
        sample_tests=sample_tests,
        diff=mutant["diff"].strip(),
        context=mutant["context"],
    )

    turns_log: list[dict[str, Any]] = []
    session_id: str | None = None
    total_in = 0
    total_out = 0
    total_cache = 0
    total_tok = 0
    total_dur_ms = 0.0
    anti_cheat_rejections = 0
    escalated_to_m4 = False
    final_verdict = "KILLABLE"
    final_test_code = ""
    final_oracle: OracleVerdict | None = None
    killed = False

    started_wall = time.perf_counter()

    for turn_idx in range(1, arm.max_turns + 1):
        if turn_idx == 1:
            model = arm.model
            effort = arm.effort
            prompt = initial_prompt
            use_session: str | None = None
        else:
            if arm.escalate_model:
                model = arm.escalate_model
                effort = arm.escalate_effort
                escalated_to_m4 = True
                use_session = None
            else:
                model = arm.model
                effort = arm.effort
                use_session = session_id

            prev_status = final_oracle.status if final_oracle else f"claimed_{final_verdict.lower()}"
            prev_reason = (
                final_oracle.reason
                if final_oracle
                else (
                    "First-tier model claimed this mutant is EQUIVALENT; independently verify "
                    "whether a witness test exists."
                )
            )
            prompt = _REPAIR_PROMPT.format(
                mutant_id=mutant_id,
                repo_full=mutant.get("repo_full", repo),
                rel_path=rel_path,
                lineno=mutant["lineno"],
                status=prev_status,
                reason=prev_reason,
                prev_verdict=final_verdict,
                extra_diag=_format_extra_diag(final_oracle),
                diff=mutant["diff"].strip(),
                context=mutant["context"],
            )

        turn_res: TurnResult = runner.run_turn(
            prompt=prompt,
            model=model,
            session_id=use_session,
            cwd=prompt_cwd,
            timeout_s=llm_timeout_s,
            effort=effort,
        )
        total_in += turn_res.input_tokens
        total_out += turn_res.output_tokens
        total_cache += turn_res.cache_read_tokens
        total_tok += turn_res.total_tokens
        total_dur_ms += turn_res.duration_ms
        if turn_idx == 1 and not arm.escalate_model:
            session_id = turn_res.session_id

        parsed = parse_llm_response(turn_res.raw_output)
        final_verdict = parsed.verdict

        oracle_verdict: OracleVerdict | None = None
        if parsed.test_code.strip():
            with worker_sem:
                oracle_verdict = verify_killing_test(
                    repo_dir=repo_dir,
                    rel_path=rel_path,
                    orig_source=orig_source,
                    start_char=int(mutant["start_char"]),
                    end_char=int(mutant["end_char"]),
                    expected_orig=str(mutant["original_text"]),
                    mutated_text=str(mutant["mutated_text"]),
                    test_code=parsed.test_code,
                    src_subdir=src_subdir,
                )
            total_dur_ms += oracle_verdict.duration_ms
            if not oracle_verdict.anti_cheat_ok:
                anti_cheat_rejections += 1
            final_oracle = oracle_verdict
            final_test_code = parsed.test_code
            if oracle_verdict.passed:
                killed = True
                final_verdict = "KILLABLE"
        else:
            final_oracle = None
            final_test_code = ""

        turns_log.append(
            {
                "turn": turn_idx,
                "model": model,
                "effort": effort,
                "actual_model": turn_res.actual_model,
                "provider_kind": turn_res.provider_kind,
                "session_id": turn_res.session_id,
                "input_tokens": turn_res.input_tokens,
                "output_tokens": turn_res.output_tokens,
                "cache_read_tokens": turn_res.cache_read_tokens,
                "total_tokens": turn_res.total_tokens,
                "llm_duration_ms": turn_res.duration_ms,
                "verdict": parsed.verdict,
                "rationale": parsed.rationale,
                "oracle": oracle_verdict.to_dict() if oracle_verdict else None,
            }
        )

        if killed:
            break
        # Non-cascade single model stops after Turn 1 ONLY if it didn't even produce a test?
        # No: allow Turn 2 so it can reconsider an erroneous EQUIVALENT claim or fix a broken test.

    wall_ms = round((time.perf_counter() - started_wall) * 1000.0, 3)
    record: dict[str, Any] = {
        "trial_id": f"{arm.name}__{mutant_id}",
        "status": "completed",
        "arm": arm.name,
        "primary_model": arm.model,
        "escalate_model": arm.escalate_model,
        "escalated_to_m4": escalated_to_m4,
        "mutant_id": mutant_id,
        "repo": repo,
        "repo_full": mutant.get("repo_full", repo),
        "commit_sha": mutant.get("commit_sha", ""),
        "rel_path": rel_path,
        "lineno": mutant["lineno"],
        "operator": mutant["operator"],
        "enclosing_symbol": mutant["enclosing_symbol"],
        "killed": killed,
        "final_verdict": final_verdict,
        "final_oracle_status": (
            final_oracle.status
            if final_oracle
            else ("claimed_equivalent" if final_verdict == "EQUIVALENT" else "no_test_output")
        ),
        "anti_cheat_rejections": anti_cheat_rejections,
        "turns_used": len(turns_log),
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cache_read_tokens": total_cache,
        "total_tokens": total_tok,
        "duration_ms": round(total_dur_ms, 3),
        "wall_ms": wall_ms,
        "winning_test_code": final_test_code if killed else "",
        "turns": turns_log,
    }
    _atomic_write_json(raw_dir / f"{record['trial_id']}.json", record)
    return record


def run_benchmark(
    mutants_path: Path,
    targets_dir: Path,
    results_dir: Path,
    *,
    arms: tuple[ArmSpec, ...] = ARMS,
    limit_mutants: int | None = None,
    llm_concurrency: int = 6,
    worker_concurrency: int = 3,
    resume: bool = True,
    m4_effort: str = "high",
    llm_timeout_s: int = 180,
) -> dict[str, Any]:
    data = json.loads(mutants_path.read_text(encoding="utf-8"))
    mutants: list[dict[str, Any]] = list(data["mutants"])
    if limit_mutants is not None:
        mutants = mutants[:limit_mutants]

    raw_dir = results_dir / "raw"
    prompt_cwd = results_dir / "tmp" / "mcode_cwd"
    raw_dir.mkdir(parents=True, exist_ok=True)
    prompt_cwd.mkdir(parents=True, exist_ok=True)

    runner = McodeExecRunner(m4_effort=m4_effort)
    worker_sem = threading.Semaphore(max(1, worker_concurrency))

    work: list[tuple[ArmSpec, dict[str, Any]]] = []
    cached: list[dict[str, Any]] = []
    for mutant in mutants:
        for arm in arms:
            out_file = raw_dir / f"{arm.name}__{mutant['mutant_id']}.json"
            if resume and out_file.is_file():
                try:
                    rec = json.loads(out_file.read_text(encoding="utf-8"))
                    if rec.get("status") == "completed" and rec.get("trial_id"):
                        cached.append(rec)
                        continue
                except (json.JSONDecodeError, OSError):
                    pass
            work.append((arm, mutant))

    total_expected = len(cached) + len(work)
    print(
        f"[bench] total={total_expected} cached={len(cached)} pending={len(work)} "
        f"llm_conc={llm_concurrency} worker_conc={worker_concurrency}",
        flush=True,
    )

    records: list[dict[str, Any]] = list(cached)
    errors: list[str] = []
    done = len(cached)
    auth_abort = threading.Event()
    t0 = time.perf_counter()

    def task_fn(arm: ArmSpec, mutant: dict[str, Any]) -> dict[str, Any]:
        if auth_abort.is_set():
            raise RuntimeError("aborted due to earlier authentication failure")
        return _run_one_trial(
            arm,
            mutant,
            targets_dir,
            raw_dir,
            prompt_cwd,
            runner,
            worker_sem,
            llm_timeout_s=llm_timeout_s,
        )

    if work:
        with ThreadPoolExecutor(max_workers=max(1, llm_concurrency)) as pool:
            futs = {pool.submit(task_fn, arm, m): (arm.name, m["mutant_id"]) for arm, m in work}
            for fut in as_completed(futs):
                arm_name, mid = futs[fut]
                try:
                    rec = fut.result()
                    records.append(rec)
                    done += 1
                    if done % 10 == 0 or done == total_expected or total_expected <= 8:
                        elapsed = time.perf_counter() - t0
                        print(
                            f"[bench] {done}/{total_expected} "
                            f"({arm_name} | {mid} -> killed={rec['killed']} "
                            f"verdict={rec['final_verdict']} tok={rec['total_tokens']} "
                            f"esc={rec['escalated_to_m4']}) elapsed={elapsed:.1f}s",
                            flush=True,
                        )
                except Exception as exc:  # noqa: BLE001
                    msg = f"{arm_name}__{mid}: {exc}"
                    errors.append(msg)
                    print(f"[bench][ERROR] {msg}", flush=True)
                    if "authentication required" in str(exc).lower():
                        auth_abort.set()

    records.sort(key=lambda r: str(r.get("trial_id", "")))
    equiv_audit = _run_equiv_audit(records, mutants, targets_dir)
    summary = compute_summary(records)
    # Attach compact featured winning samples for the HTML report (no raw bloat)
    featured = _pick_featured_cases(records, mutants)

    bundle = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "expected_trials": total_expected,
        "completed_trials": len(records),
        "error_count": len(errors),
        "errors": errors[:25],
        "equiv_audit": equiv_audit,
        "summary": summary,
        "featured_cases": featured,
        "trials": [
            {k: v for k, v in r.items() if k != "turns"}
            | {
                "turn_models": [t.get("model") for t in r.get("turns", [])],
                "turn_actual_models": [t.get("actual_model") for t in r.get("turns", [])],
                "turn_efforts": [t.get("effort") for t in r.get("turns", [])],
                "turn_verdicts": [t.get("verdict") for t in r.get("turns", [])],
                "turn_oracle_statuses": [
                    (t.get("oracle") or {}).get("status") for t in r.get("turns", [])
                ],
                "first_turn_rationale": (
                    (r.get("turns") or [{}])[0].get("rationale", "")[:240]
                ),
            }
            for r in records
        ],
    }
    _atomic_write_json(results_dir / "results.json", bundle)
    return bundle


def _run_equiv_audit(
    records: list[dict[str, Any]],
    mutants: list[dict[str, Any]],
    targets_dir: Path,
) -> dict[str, Any]:
    """Post-run Gate-3 audit on every mutant where >=1 arm claimed `EQUIVALENT`."""

    by_mid = {str(m["mutant_id"]): m for m in mutants}
    claimed_mids = sorted(
        {
            str(r.get("mutant_id", ""))
            for r in records
            if str(r.get("final_verdict")) == "EQUIVALENT"
        }
    )
    killed_mids = {str(r.get("mutant_id", "")) for r in records if bool(r.get("killed"))}

    items: list[dict[str, Any]] = []
    cross_model_refuted = 0
    hyp_refuted = 0
    hyp_checked = 0
    for mid in claimed_mids:
        m = by_mid.get(mid)
        if not m:
            continue
        claiming_arms = sorted(
            str(r.get("arm", ""))
            for r in records
            if str(r.get("mutant_id", "")) == mid and str(r.get("final_verdict")) == "EQUIVALENT"
        )
        cross_killed = mid in killed_mids
        if cross_killed:
            cross_model_refuted += 1
            items.append(
                {
                    "mutant_id": mid,
                    "repo": m["repo"],
                    "rel_path": m["rel_path"],
                    "lineno": m["lineno"],
                    "operator": m["operator"],
                    "claiming_arms": claiming_arms,
                    "refuted_by": "cross_model_witness",
                    "counterexample": "",
                }
            )
            continue
        repo_dir = targets_dir / str(m["repo"])
        orig_src = (repo_dir / str(m["rel_path"])).read_text(encoding="utf-8", errors="replace")
        hyp_checked += 1
        ref = refute_equivalent_with_hypothesis(
            repo_name=str(m["repo"]),
            repo_dir=repo_dir,
            rel_path=str(m["rel_path"]),
            orig_source=orig_src,
            start_char=int(m["start_char"]),
            end_char=int(m["end_char"]),
            expected_orig=str(m["original_text"]),
            mutated_text=str(m["mutated_text"]),
            src_subdir=str(m.get("src_subdir", "src")),
            max_examples=80,
            timeout_s=20.0,
        )
        if ref.refuted:
            hyp_refuted += 1
        items.append(
            {
                "mutant_id": mid,
                "repo": m["repo"],
                "rel_path": m["rel_path"],
                "lineno": m["lineno"],
                "operator": m["operator"],
                "claiming_arms": claiming_arms,
                "refuted_by": "hypothesis" if ref.refuted else ref.status,
                "counterexample": ref.counterexample[:240],
                "orig_outcome": ref.orig_outcome[:160],
                "mut_outcome": ref.mut_outcome[:160],
            }
        )

    return {
        "claimed_unique_mutants": len(claimed_mids),
        "cross_model_refuted": cross_model_refuted,
        "hypothesis_checked": hyp_checked,
        "hypothesis_refuted": hyp_refuted,
        "items": items[:50],
    }


def _pick_featured_cases(
    records: list[dict[str, Any]],
    mutants: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    by_mid = {str(m["mutant_id"]): m for m in mutants}
    picks: list[dict[str, Any]] = []
    seen_repos: set[str] = set()
    # Priority 1: mutants where cascade escalated to M4 and killed it (great story!)
    for rec in records:
        if (
            rec.get("arm") == "cascade_flash_to_m4"
            and rec.get("escalated_to_m4")
            and rec.get("killed")
            and rec.get("winning_test_code")
            and rec.get("repo") not in seen_repos
        ):
            m = by_mid.get(str(rec["mutant_id"]), {})
            picks.append(
                {
                    "tag": "cascade_rescue",
                    "arm": rec["arm"],
                    "mutant_id": rec["mutant_id"],
                    "repo": rec["repo"],
                    "repo_full": rec["repo_full"],
                    "rel_path": rec["rel_path"],
                    "lineno": rec["lineno"],
                    "operator": rec["operator"],
                    "enclosing_symbol": rec["enclosing_symbol"],
                    "diff": m.get("diff", ""),
                    "winning_test_code": rec["winning_test_code"],
                    "turns_used": rec["turns_used"],
                    "total_tokens": rec["total_tokens"],
                }
            )
            seen_repos.add(str(rec["repo"]))
    # Priority 2: fill remaining repos with any clean killed example
    for rec in records:
        if len(picks) >= 6:
            break
        if (
            rec.get("killed")
            and rec.get("winning_test_code")
            and rec.get("repo") not in seen_repos
        ):
            m = by_mid.get(str(rec["mutant_id"]), {})
            picks.append(
                {
                    "tag": "clean_kill",
                    "arm": rec["arm"],
                    "mutant_id": rec["mutant_id"],
                    "repo": rec["repo"],
                    "repo_full": rec["repo_full"],
                    "rel_path": rec["rel_path"],
                    "lineno": rec["lineno"],
                    "operator": rec["operator"],
                    "enclosing_symbol": rec["enclosing_symbol"],
                    "diff": m.get("diff", ""),
                    "winning_test_code": rec["winning_test_code"],
                    "turns_used": rec["turns_used"],
                    "total_tokens": rec["total_tokens"],
                }
            )
            seen_repos.add(str(rec["repo"]))
    return picks
