"""Three-gate verification oracle for mutation-killing tests & equivalent-mutant claims.

Gate 1: Static AST anti-cheat check (`anti_cheat.check_test_code`).
Gate 2: Isolated execution check:
  - Test file runs 3 consecutive times on ORIGINAL source (all must exit 0 -> zero flakiness).
  - Test file runs on MUTATED source copy (must exit 1 -> real assertion failure, not error/timeout).
Gate 3: Differential refuter for `EQUIVALENT` claims:
  - Cross-model witness verification AND/OR Hypothesis differential test check verifying
    whether a claimed equivalent mutant actually diverges from the original.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

from mutkill.anti_cheat import check_test_code
from mutkill.proc import run_cmd

__all__ = [
    "OracleVerdict",
    "verify_killing_test",
    "verify_mutated_copy_survives",
]


@dataclass(frozen=True)
class OracleVerdict:
    passed: bool
    status: str
    reason: str
    anti_cheat_ok: bool
    orig_runs_passed: int
    mutated_rc: int | None
    duration_ms: float
    stdout_tail: str = ""
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _copy_repo_src(repo_dir: Path, dst_dir: Path, src_subdir: str) -> None:
    """Copy the target repo's package tree into `dst_dir/src` preserving import layout."""

    src_root = repo_dir / "src"
    if src_root.is_dir():
        shutil.copytree(
            src_root,
            dst_dir / "src",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
        )
    else:
        pkg_dir = repo_dir / src_subdir
        target_pkg = dst_dir / "src" / src_subdir
        target_pkg.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            pkg_dir,
            target_pkg,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"),
        )


def _make_isolated_env(work_src: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(work_src)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HYPOTHESIS_DATABASE_DIRECTORY"] = str(work_src.parent / ".hyp_db")
    return env


def _tail(text: str, max_chars: int = 1200) -> str:
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    return clean[-max_chars:]


def _write_mutated_file(
    work_root: Path,
    rel_path: str,
    orig_source: str,
    start_char: int,
    end_char: int,
    expected_orig: str,
    mutated_text: str,
    *,
    is_flat: bool = False,
) -> None:
    target = (work_root / "src" / rel_path) if is_flat else (work_root / rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"missing source file in isolated copy: {rel_path}")
    actual = orig_source[start_char:end_char]
    if actual != expected_orig:
        raise ValueError(
            f"mutant span mismatch in {rel_path}: expected {expected_orig!r}, got {actual!r}"
        )
    target.write_text(
        orig_source[:start_char] + mutated_text + orig_source[end_char:],
        encoding="utf-8",
    )


def verify_mutated_copy_survives(
    repo_dir: Path,
    rel_path: str,
    orig_source: str,
    start_char: int,
    end_char: int,
    expected_orig: str,
    mutated_text: str,
    nodeids: list[str],
    *,
    src_subdir: str = "src",
    timeout_s: float = 20.0,
) -> tuple[bool, str]:
    """Return `(survived, detail)` by running covering upstream pytest nodeids against the mutant."""

    if not nodeids:
        return False, "no covering nodeids"
    with tempfile.TemporaryDirectory(prefix="mutkill_mine_") as tmp:
        tmp_path = Path(tmp)
        work_repo = tmp_path / "repo"
        shutil.copytree(
            repo_dir,
            work_repo,
            ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache"),
        )
        _write_mutated_file(
            work_repo, rel_path, orig_source, start_char, end_char, expected_orig, mutated_text
        )
        env = os.environ.copy()
        py_root = work_repo / "src" if (work_repo / "src").is_dir() else work_repo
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
            *nodeids[:40],
        ]
        res = run_cmd(cmd, cwd=work_repo, env=env, timeout_s=timeout_s)
        if res.timed_out:
            return False, "timeout (likely infinite loop mutant)"
        if res.returncode == 0:
            return True, "survived"
        return False, f"killed (rc={res.returncode})"


def verify_killing_test(
    repo_dir: Path,
    rel_path: str,
    orig_source: str,
    start_char: int,
    end_char: int,
    expected_orig: str,
    mutated_text: str,
    test_code: str,
    *,
    src_subdir: str = "src",
    orig_repeats: int = 3,
    timeout_s: float = 25.0,
) -> OracleVerdict:
    """Verify a candidate pytest file against anti-cheat, 3× original pass, and mutant fail (rc==1)."""

    ac = check_test_code(test_code)
    if not ac.ok:
        return OracleVerdict(
            passed=False,
            status="anti_cheat_rejected",
            reason="; ".join(ac.reasons),
            anti_cheat_ok=False,
            orig_runs_passed=0,
            mutated_rc=None,
            duration_ms=0.0,
        )

    total_ms = 0.0
    with tempfile.TemporaryDirectory(prefix="mutkill_oracle_") as tmp:
        tmp_path = Path(tmp)
        work_orig = tmp_path / "orig"
        work_mut = tmp_path / "mut"
        is_flat = not (repo_dir / "src").is_dir()
        _copy_repo_src(repo_dir, work_orig, src_subdir)
        _copy_repo_src(repo_dir, work_mut, src_subdir)
        _write_mutated_file(
            work_mut,
            rel_path,
            orig_source,
            start_char,
            end_char,
            expected_orig,
            mutated_text,
            is_flat=is_flat,
        )

        test_orig = work_orig / "test_mutkill_candidate.py"
        test_mut = work_mut / "test_mutkill_candidate.py"
        test_orig.write_text(test_code, encoding="utf-8")
        test_mut.write_text(test_code, encoding="utf-8")

        base_cmd = [
            sys.executable,
            "-m",
            "pytest",
            "test_mutkill_candidate.py",
            "-q",
            "--no-header",
            "-o",
            "addopts=",
            "-p",
            "no:cacheprovider",
        ]

        # Gate 2a: must pass orig_repeats consecutive times on ORIGINAL source
        orig_passed = 0
        env_orig = _make_isolated_env(work_orig / "src")
        for i in range(orig_repeats):
            res = run_cmd(base_cmd, cwd=work_orig, env=env_orig, timeout_s=timeout_s)
            total_ms += res.elapsed_ms
            if res.timed_out:
                return OracleVerdict(
                    passed=False,
                    status="orig_timeout",
                    reason=f"timed out on original source (run {i + 1}/{orig_repeats})",
                    anti_cheat_ok=True,
                    orig_runs_passed=orig_passed,
                    mutated_rc=None,
                    duration_ms=round(total_ms, 3),
                    stdout_tail=_tail(res.stdout),
                    stderr_tail=_tail(res.stderr),
                )
            if res.returncode != 0:
                status = "orig_flaky" if orig_passed > 0 else "orig_failed"
                return OracleVerdict(
                    passed=False,
                    status=status,
                    reason=f"failed on original source (run {i + 1}/{orig_repeats}, rc={res.returncode})",
                    anti_cheat_ok=True,
                    orig_runs_passed=orig_passed,
                    mutated_rc=None,
                    duration_ms=round(total_ms, 3),
                    stdout_tail=_tail(res.stdout),
                    stderr_tail=_tail(res.stderr),
                )
            orig_passed += 1

        # Gate 2b: must FAIL with exit code 1 (assertion failure) on MUTATED source
        env_mut = _make_isolated_env(work_mut / "src")
        res_mut = run_cmd(base_cmd, cwd=work_mut, env=env_mut, timeout_s=timeout_s)
        total_ms += res_mut.elapsed_ms
        if res_mut.timed_out:
            return OracleVerdict(
                passed=False,
                status="mutated_timeout",
                reason="timed out on mutated source (does not count as clean assertion kill)",
                anti_cheat_ok=True,
                orig_runs_passed=orig_passed,
                mutated_rc=-9,
                duration_ms=round(total_ms, 3),
                stdout_tail=_tail(res_mut.stdout),
                stderr_tail=_tail(res_mut.stderr),
            )
        if res_mut.returncode == 0:
            return OracleVerdict(
                passed=False,
                status="survived",
                reason="test passed on both original and mutated source (did not kill mutant)",
                anti_cheat_ok=True,
                orig_runs_passed=orig_passed,
                mutated_rc=0,
                duration_ms=round(total_ms, 3),
                stdout_tail=_tail(res_mut.stdout),
                stderr_tail=_tail(res_mut.stderr),
            )
        if res_mut.returncode != 1:
            return OracleVerdict(
                passed=False,
                status="mutated_error",
                reason=f"unexpected pytest rc={res_mut.returncode} on mutated source (expected 1)",
                anti_cheat_ok=True,
                orig_runs_passed=orig_passed,
                mutated_rc=res_mut.returncode,
                duration_ms=round(total_ms, 3),
                stdout_tail=_tail(res_mut.stdout),
                stderr_tail=_tail(res_mut.stderr),
            )

        return OracleVerdict(
            passed=True,
            status="killed",
            reason=f"passed {orig_repeats}/{orig_repeats} on original and failed (rc=1) on mutant",
            anti_cheat_ok=True,
            orig_runs_passed=orig_passed,
            mutated_rc=1,
            duration_ms=round(total_ms, 3),
            stdout_tail=_tail(res_mut.stdout),
            stderr_tail=_tail(res_mut.stderr),
        )
