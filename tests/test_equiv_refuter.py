"""Unit tests for the Gate-3 Hypothesis differential equivalent-mutant refuter and flat-layout oracle."""

from __future__ import annotations

from pathlib import Path

from hypothesis import strategies as st

from mutkill.equiv_refuter import refute_callable_with_hypothesis
from mutkill.mutator import generate_file_mutants
from mutkill.oracle import verify_killing_test


def test_hypothesis_refutes_non_equivalent_mutant() -> None:
    def orig(x: int) -> bool:
        return x >= 5

    def mut(x: int) -> bool:
        return x > 5

    res = refute_callable_with_hypothesis(orig, mut, st.integers(-10, 20), max_examples=120)
    assert res.refuted is True
    assert res.status == "refuted"
    assert res.counterexample == "5"
    assert res.orig_outcome != res.mut_outcome


def test_hypothesis_does_not_refute_equivalent_mutant() -> None:
    def orig(x: int) -> int:
        return x * 2

    def mut(x: int) -> int:
        return x + x

    res = refute_callable_with_hypothesis(orig, mut, st.integers(-100, 100), max_examples=80)
    assert res.refuted is False
    assert res.status == "not_refuted"


def test_oracle_supports_flat_layout_repo(tmp_path: Path) -> None:
    repo = tmp_path / "flat_repo"
    pkg = repo / "flatpkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text(
        "def is_positive(n: int) -> bool:\n    return n > 0\n",
        encoding="utf-8",
    )
    rel = "flatpkg/__init__.py"
    orig_src = (repo / rel).read_text(encoding="utf-8")
    muts = generate_file_mutants("flat", rel, orig_src)
    ror = [m for m in muts if m.operator == "ROR" and m.original_text == ">"][0]

    strong = "import flatpkg\ndef test_zero():\n    assert flatpkg.is_positive(0) is False\n"
    verdict = verify_killing_test(
        repo,
        rel,
        orig_src,
        ror.start_char,
        ror.end_char,
        ror.original_text,
        ror.mutated_text,
        strong,
        src_subdir="flatpkg",
    )
    assert verdict.passed, verdict.reason
    assert verdict.orig_runs_passed == 3
    assert verdict.mutated_rc == 1
