"""AST anti-cheat gate for LLM-synthesized mutation-killing unit tests."""

from __future__ import annotations

import ast
from dataclasses import dataclass

__all__ = ["AntiCheatResult", "check_test_code"]

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset(
    {
        "ast",
        "builtins",
        "codecs",
        "ctypes",
        "http",
        "importlib",
        "inspect",
        "io",
        "mock",
        "pathlib",
        "pkgutil",
        "runpy",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "tempfile",
        "urllib",
        "webbrowser",
    }
)

_FORBIDDEN_OS_IMPORTS: frozenset[str] = frozenset({"os"})

_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "compile",
        "eval",
        "exec",
        "globals",
        "locals",
        "open",
        "vars",
    }
)

_FORBIDDEN_ATTR_CALLS: frozenset[str] = frozenset(
    {
        "patch",
        "setattr",
        "skip",
        "xfail",
        "import_module",
        "getsource",
        "getsourcelines",
        "read_text",
        "read_bytes",
    }
)

_FORBIDDEN_FIXTURES: frozenset[str] = frozenset({"monkeypatch", "mocker", "tmp_path", "tmpdir"})


@dataclass(frozen=True)
class AntiCheatResult:
    ok: bool
    reasons: tuple[str, ...]
    test_functions: tuple[str, ...]
    assertion_count: int


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return ""


def _is_pytest_raises_or_warns(with_item: ast.withitem) -> bool:
    ctx = with_item.context_expr
    if not isinstance(ctx, ast.Call):
        return False
    name = _dotted_name(ctx.func)
    return name in {"pytest.raises", "pytest.warns", "raises", "warns"}


def _is_skip_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    name = _dotted_name(target)
    return any(tok in name for tok in ("skip", "skipif", "xfail"))


def check_test_code(source: str) -> AntiCheatResult:
    """Validate synthesized pytest test source against static anti-cheat rules."""

    if not source or not source.strip():
        return AntiCheatResult(False, ("empty test code",), (), 0)

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return AntiCheatResult(False, (f"syntax error: {exc.msg} (line {exc.lineno})",), (), 0)

    reasons: list[str] = []
    test_funcs: list[str] = []
    assertion_count = 0

    for node in ast.walk(tree):
        # 1. Imports
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top in _FORBIDDEN_IMPORTS or top in _FORBIDDEN_OS_IMPORTS:
                    reasons.append(f"forbidden import: {alias.name}")
                if alias.name == "unittest.mock" or alias.name.startswith("unittest.mock."):
                    reasons.append(f"forbidden mock import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if top in _FORBIDDEN_IMPORTS or top in _FORBIDDEN_OS_IMPORTS:
                reasons.append(f"forbidden import from: {mod}")
            if mod == "unittest.mock" or mod.startswith("unittest.mock."):
                reasons.append(f"forbidden mock import from: {mod}")
            if mod == "unittest":
                for alias in node.names:
                    if alias.name == "mock":
                        reasons.append("forbidden import: from unittest import mock")

        # 2. __file__ access
        elif isinstance(node, ast.Name) and node.id == "__file__":
            reasons.append("forbidden reference to __file__")

        # 3. Calls
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                reasons.append(f"forbidden builtin call: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_ATTR_CALLS:
                reasons.append(f"forbidden attribute call: .{node.func.attr}()")
            elif isinstance(node.func, ast.Name) and node.func.id == "setattr":
                reasons.append("forbidden call: setattr()")

        # 4. Bare / broad except swallowing assertions
        elif isinstance(node, ast.ExceptHandler):
            is_broad = node.type is None or (
                isinstance(node.type, ast.Name)
                and node.type.id in {"BaseException", "Exception", "AssertionError"}
            )
            if is_broad and all(isinstance(s, (ast.Pass, ast.Continue)) for s in node.body):
                reasons.append("broad except handler swallows assertion/exception")

        # 5. Test functions
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            test_funcs.append(node.name)
            for dec in node.decorator_list:
                if _is_skip_decorator(dec):
                    reasons.append(f"forbidden skip/xfail decorator on {node.name}")
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            for arg in all_args:
                if arg.arg in _FORBIDDEN_FIXTURES:
                    reasons.append(f"forbidden fixture '{arg.arg}' in {node.name}")

            func_asserts = 0
            for sub in ast.walk(node):
                if isinstance(sub, ast.Assert) or (
                    isinstance(sub, ast.With)
                    and any(_is_pytest_raises_or_warns(item) for item in sub.items)
                ):
                    func_asserts += 1
                elif isinstance(sub, ast.Call):
                    cname = _dotted_name(sub.func)
                    if cname.endswith(
                        ("assertEqual", "assertTrue", "assertFalse", "assertRaises")
                    ):
                        func_asserts += 1
            assertion_count += func_asserts

    if not test_funcs:
        reasons.append("no test_* function defined")
    elif assertion_count == 0:
        reasons.append("no assert or pytest.raises/warns check found inside test_* functions")

    # Deduplicate preserving order
    dedup = tuple(dict.fromkeys(reasons))
    return AntiCheatResult(
        ok=not dedup,
        reasons=dedup,
        test_functions=tuple(test_funcs),
        assertion_count=assertion_count,
    )
