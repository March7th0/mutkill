"""Unit tests for the line-preserving AST mutator."""

from __future__ import annotations

import ast

from mutkill.mutator import OPERATORS, apply_mutant_to_source, generate_file_mutants

_SAMPLE = '''"""Sample module docstring."""


def clamp_score(value: int, low: int = 0, high: int = 100) -> int:
    if value < low and not False:
        return low + 0
    for i in range(value):
        if i == high:
            break
    return value
'''


def test_generates_all_six_operators_and_preserves_line_count() -> None:
    mutants = generate_file_mutants("demo", "src/demo.py", _SAMPLE, max_per_file=100)
    ops_seen = {m.operator for m in mutants}
    assert set(OPERATORS).issubset(ops_seen), f"missing operators: {set(OPERATORS) - ops_seen}"

    orig_lines = _SAMPLE.splitlines()
    for m in mutants:
        mutated = apply_mutant_to_source(_SAMPLE, m)
        assert mutated != _SAMPLE
        assert len(mutated.splitlines()) == len(orig_lines)
        ast.parse(mutated)
        assert m.diff.startswith("--- a/src/demo.py")
        assert "+++ b/src/demo.py" in m.diff
        assert m.enclosing_symbol == "clamp_score"


def test_allowed_lines_filter() -> None:
    mutants = generate_file_mutants("demo", "src/demo.py", _SAMPLE, allowed_lines={5})
    assert mutants
    assert all(m.lineno == 5 for m in mutants)


def test_skips_docstring_and_module_level() -> None:
    src = '"""doc"""\nX = 1 + 2\n\ndef f(a):\n    """fn doc"""\n    return a + 1\n'
    mutants = generate_file_mutants("demo", "src/demo.py", src)
    assert mutants
    assert all(m.enclosing_symbol == "f" for m in mutants)
    assert all("doc" not in m.original_text for m in mutants)
