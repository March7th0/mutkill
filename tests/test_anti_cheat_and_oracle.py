"""Unit tests for the AST anti-cheat gate and isolated 3-gate oracle."""

from __future__ import annotations

from pathlib import Path

from mutkill.anti_cheat import check_test_code
from mutkill.mutator import generate_file_mutants
from mutkill.oracle import verify_killing_test


def test_anti_cheat_accepts_clean_pytest() -> None:
    code = """
import pytest
from mypkg import add_bounded

def test_boundary():
    assert add_bounded(2, 3) == 5
    with pytest.raises(ValueError):
        add_bounded(-1, 0)
"""
    res = check_test_code(code)
    assert res.ok, res.reasons
    assert res.test_functions == ("test_boundary",)
    assert res.assertion_count >= 2


def test_anti_cheat_blocks_forbidden_patterns() -> None:
    bad_cases = [
        "import os\ndef test_a():\n    assert os.listdir('.') is not None\n",
        "import inspect\ndef test_a():\n    assert inspect is not None\n",
        "from unittest.mock import patch\ndef test_a():\n    assert patch is not None\n",
        "def test_a(monkeypatch):\n    assert True\n",
        "import pytest\n@pytest.mark.skip\ndef test_a():\n    assert True\n",
        "def test_a():\n    x = 1 + 1\n",
        "def test_a():\n    assert open('x.py').read()\n",
        "def test_a():\n    try:\n        assert False\n    except Exception:\n        pass\n",
    ]
    for code in bad_cases:
        res = check_test_code(code)
        assert not res.ok, f"expected anti-cheat rejection for:\n{code}"


def test_oracle_verifies_real_kill_and_rejects_survivor(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    src_pkg = repo / "src" / "demo_pkg"
    src_pkg.mkdir(parents=True)
    (src_pkg / "__init__.py").write_text(
        "def is_adult(age: int) -> bool:\n    return age >= 18\n",
        encoding="utf-8",
    )
    rel = "src/demo_pkg/__init__.py"
    orig_src = (repo / rel).read_text(encoding="utf-8")
    muts = generate_file_mutants("demo", rel, orig_src)
    ror = [m for m in muts if m.operator == "ROR" and m.original_text == ">="][0]

    # Weak test misses boundary 18 -> survives
    weak = (
        "from demo_pkg import is_adult\n"
        "def test_weak():\n    assert is_adult(20) is True\n    assert is_adult(10) is False\n"
    )
    v_weak = verify_killing_test(
        repo, rel, orig_src, ror.start_char, ror.end_char, ror.original_text, ror.mutated_text, weak
    )
    assert not v_weak.passed
    assert v_weak.status == "survived"

    # Strong boundary test kills mutant cleanly (3/3 orig pass, rc=1 on mutant)
    strong = "from demo_pkg import is_adult\ndef test_boundary():\n    assert is_adult(18) is True\n"
    v_strong = verify_killing_test(
        repo, rel, orig_src, ror.start_char, ror.end_char, ror.original_text, ror.mutated_text, strong
    )
    assert v_strong.passed, v_strong.reason
    assert v_strong.status == "killed"
    assert v_strong.orig_runs_passed == 3
    assert v_strong.mutated_rc == 1

    # Cheating test rejected before running pytest
    cheat = "import inspect\ndef test_cheat():\n    assert inspect is not None\n"
    v_cheat = verify_killing_test(
        repo, rel, orig_src, ror.start_char, ror.end_char, ror.original_text, ror.mutated_text, cheat
    )
    assert not v_cheat.passed
    assert v_cheat.status == "anti_cheat_rejected"
