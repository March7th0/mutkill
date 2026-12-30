"""Line-preserving AST mutation generator with 6 classic operators.

Operators:
  - ROR: Relational Operator Replacement (`<` <-> `<=`, `>` <-> `>=`, `==` <-> `!=`, `in` <-> `not in`)
  - AOR: Arithmetic Operator Replacement (`+` <-> `-`, `*` <-> `//`, `%` <-> `+`, etc.)
  - LCR: Logical Connector Replacement (`and` <-> `or`)
  - UOI: Unary Operator Insertion/Removal (`not x` <-> `x`, `-x` <-> `+x`)
  - BCR: Branch/Boolean Constant Replacement (`True` <-> `False`, `break` <-> `continue`)
  - CRP: Constant / Boundary Value Replacement (`0` -> `1`, `1` -> `0`, `n` -> `n+1`, `""` -> `"_"`)

Mutations replace only the exact AST token span inside the original source file,
preserving exact line numbers, comments, and formatting so coverage maps and unified
diffs stay minimal and human-readable.
"""

from __future__ import annotations

import ast
import difflib
import hashlib
import io
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = [
    "OPERATORS",
    "Mutant",
    "apply_mutant_to_source",
    "generate_file_mutants",
    "make_unified_diff",
]

OPERATORS: tuple[str, ...] = ("ROR", "AOR", "LCR", "UOI", "BCR", "CRP")

_ROR_MAP: dict[str, str] = {
    "<": "<=",
    "<=": "<",
    ">": ">=",
    ">=": ">",
    "==": "!=",
    "!=": "==",
}

_AOR_MAP: dict[str, str] = {
    "+": "-",
    "-": "+",
    "*": "//",
    "//": "*",
    "%": "+",
    "<<": ">>",
    ">>": "<<",
}

_LCR_MAP: dict[str, str] = {
    "and": "or",
    "or": "and",
}


@dataclass(frozen=True)
class Mutant:
    mutant_id: str
    repo: str
    rel_path: str
    operator: str
    lineno: int
    end_lineno: int
    start_char: int
    end_char: int
    original_text: str
    mutated_text: str
    enclosing_symbol: str
    diff: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _line_offsets(source: str) -> list[int]:
    """Return the starting char index of each 1-indexed line (index 0 unused)."""

    offsets = [0, 0]
    for i, ch in enumerate(source):
        if ch == "\n":
            offsets.append(i + 1)
    return offsets


def _pos_to_offset(offsets: list[int], lineno: int, col_byte: int, lines: list[str]) -> int:
    # AST col_offset is UTF-8 byte offset within the line.
    line_str = lines[lineno - 1]
    prefix_bytes = line_str.encode("utf-8")[:col_byte]
    return offsets[lineno] + len(prefix_bytes.decode("utf-8", errors="ignore"))


def make_unified_diff(rel_path: str, original: str, mutated: str) -> str:
    return "".join(
        difflib.unified_diff(
            original.splitlines(keepends=True),
            mutated.splitlines(keepends=True),
            fromfile=f"a/{rel_path}",
            tofile=f"b/{rel_path}",
            n=2,
        )
    )


def apply_mutant_to_source(source: str, mutant: Mutant) -> str:
    actual = source[mutant.start_char : mutant.end_char]
    if actual != mutant.original_text:
        raise ValueError(
            f"source mismatch for {mutant.mutant_id}: expected {mutant.original_text!r}, got {actual!r}"
        )
    return source[: mutant.start_char] + mutant.mutated_text + source[mutant.end_char :]


def _make_id(
    repo: str, rel_path: str, operator: str, lineno: int, start: int, end: int, mut: str
) -> str:
    stem = Path(rel_path).stem
    raw = f"{repo}:{rel_path}:{operator}:{lineno}:{start}:{end}:{mut}".encode()
    digest = hashlib.sha256(raw).hexdigest()[:8]
    return f"{repo}__{stem}__{operator}__L{lineno}__{digest}"


def _docstring_node_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                ids.add(id(body[0].value))
    return ids


def _enclosing_map(tree: ast.AST) -> dict[int, str]:
    mapping: dict[int, str] = {}

    def visit(node: ast.AST, stack: list[str]) -> None:
        cur_stack = stack
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            cur_stack = [*stack, node.name]
        mapping[id(node)] = ".".join(cur_stack) if cur_stack else "<module>"
        for child in ast.iter_child_nodes(node):
            visit(child, cur_stack)

    visit(tree, [])
    return mapping


def _find_op_token_span(
    source: str,
    lines: list[str],
    offsets: list[int],
    start_line: int,
    start_col: int,
    end_line: int,
    end_col: int,
    target_tok: str,
    occurrence: int = 0,
) -> tuple[int, int] | None:
    """Find exact char span of operator token `target_tok` inside a node span (top-level depth)."""

    span_start = _pos_to_offset(offsets, start_line, start_col, lines)
    span_end = _pos_to_offset(offsets, end_line, end_col, lines)
    snippet = source[span_start:span_end]
    depth = 0
    seen = 0
    try:
        tokens = tokenize.generate_tokens(io.StringIO(snippet).readline)
        for tok in tokens:
            if tok.type == tokenize.OP and tok.string in "([{":
                depth += 1
            elif tok.type == tokenize.OP and tok.string in ")]}":
                depth = max(0, depth - 1)
            elif depth == 0 and tok.string == target_tok:
                if seen == occurrence:
                    sl, sc = tok.start
                    el, ec = tok.end
                    s_lines = snippet.splitlines(keepends=True)
                    base_off = sum(len(s_lines[i]) for i in range(sl - 1))
                    end_off = sum(len(s_lines[i]) for i in range(el - 1))
                    return span_start + base_off + sc, span_start + end_off + ec
                seen += 1
    except tokenize.TokenError:
        return None
    return None


def _is_annotation_subtree(tree: ast.AST) -> set[int]:
    """Return node ids belonging to type annotations / defaults we should skip mutating."""

    type_alias_cls = getattr(ast, "TypeAlias", None)
    skip: set[int] = set()

    def mark(n: ast.AST | None) -> None:
        if n is None:
            return
        for sub in ast.walk(n):
            skip.add(id(sub))

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            mark(node.returns)
            for arg in (
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ):
                mark(arg.annotation)
            mark(node.args.vararg.annotation if node.args.vararg else None)
            mark(node.args.kwarg.annotation if node.args.kwarg else None)
            for d in (*node.args.defaults, *node.args.kw_defaults):
                mark(d)
        elif isinstance(node, ast.AnnAssign):
            mark(node.annotation)
        elif type_alias_cls is not None and isinstance(node, type_alias_cls):
            mark(node.value)
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            # Skip mutating exception message string literals.
            for a in node.exc.args:
                if isinstance(a, ast.Constant) and isinstance(a.value, str):
                    skip.add(id(a))
    return skip


def _is_safe_mutation(orig_dump: str, source: str, start: int, end: int, repl: str) -> bool:
    mutated = source[:start] + repl + source[end:]
    if mutated == source:
        return False
    try:
        new_tree = ast.parse(mutated)
    except SyntaxError:
        return False
    return ast.dump(new_tree) != orig_dump


def generate_file_mutants(
    repo: str,
    rel_path: str,
    source: str,
    *,
    allowed_lines: set[int] | None = None,
    max_per_file: int = 200,
) -> list[Mutant]:
    """Generate verified, line-preserving AST mutants for a single Python source file."""

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    orig_dump = ast.dump(tree)
    lines = source.splitlines(keepends=True)
    offsets = _line_offsets(source)
    docstrings = _docstring_node_ids(tree)
    annotations = _is_annotation_subtree(tree)
    enclosing = _enclosing_map(tree)

    mutants: list[Mutant] = []
    seen_spans: set[tuple[int, int, str]] = set()

    def try_add(node: ast.AST, op: str, start: int, end: int, repl: str) -> None:
        if len(mutants) >= max_per_file:
            return
        if start < 0 or end > len(source) or start >= end:
            return
        key = (start, end, repl)
        if key in seen_spans:
            return
        if not _is_safe_mutation(orig_dump, source, start, end, repl):
            return
        orig_txt = source[start:end]
        mutated_src = source[:start] + repl + source[end:]
        lineno = getattr(node, "lineno", 1)
        end_lineno = getattr(node, "end_lineno", lineno)
        mid = _make_id(repo, rel_path, op, lineno, start, end, repl)
        seen_spans.add(key)
        mutants.append(
            Mutant(
                mutant_id=mid,
                repo=repo,
                rel_path=rel_path,
                operator=op,
                lineno=lineno,
                end_lineno=end_lineno,
                start_char=start,
                end_char=end,
                original_text=orig_txt,
                mutated_text=repl,
                enclosing_symbol=enclosing.get(id(node), "<module>"),
                diff=make_unified_diff(rel_path, source, mutated_src),
            )
        )

    for node in ast.walk(tree):
        if len(mutants) >= max_per_file:
            break
        if id(node) in annotations or id(node) in docstrings:
            continue
        lineno = getattr(node, "lineno", None)
        if lineno is None or not hasattr(node, "end_lineno"):
            continue
        if allowed_lines is not None and lineno not in allowed_lines:
            continue
        # Skip module-level statements (unlikely to be interesting business logic)
        sym = enclosing.get(id(node), "<module>")
        if sym == "<module>":
            continue

        # 1. ROR
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op_node = node.ops[0]
            op_tok = {
                ast.Lt: "<",
                ast.LtE: "<=",
                ast.Gt: ">",
                ast.GtE: ">=",
                ast.Eq: "==",
                ast.NotEq: "!=",
            }.get(type(op_node))
            if op_tok and op_tok in _ROR_MAP:
                span = _find_op_token_span(
                    source,
                    lines,
                    offsets,
                    node.left.end_lineno or lineno,
                    node.left.end_col_offset or 0,
                    node.comparators[0].lineno,
                    node.comparators[0].col_offset,
                    op_tok,
                )
                if span:
                    try_add(node, "ROR", span[0], span[1], _ROR_MAP[op_tok])
            elif isinstance(op_node, ast.Is):
                span = _find_op_token_span(
                    source,
                    lines,
                    offsets,
                    node.left.end_lineno or lineno,
                    node.left.end_col_offset or 0,
                    node.comparators[0].lineno,
                    node.comparators[0].col_offset,
                    "is",
                )
                if span:
                    try_add(node, "ROR", span[0], span[1], "is not")
            elif isinstance(op_node, ast.In):
                span = _find_op_token_span(
                    source,
                    lines,
                    offsets,
                    node.left.end_lineno or lineno,
                    node.left.end_col_offset or 0,
                    node.comparators[0].lineno,
                    node.comparators[0].col_offset,
                    "in",
                )
                if span:
                    try_add(node, "ROR", span[0], span[1], "not in")

        # 2. AOR
        elif isinstance(node, ast.BinOp):
            op_tok = {
                ast.Add: "+",
                ast.Sub: "-",
                ast.Mult: "*",
                ast.FloorDiv: "//",
                ast.Mod: "%",
                ast.LShift: "<<",
                ast.RShift: ">>",
            }.get(type(node.op))
            if op_tok and op_tok in _AOR_MAP:
                span = _find_op_token_span(
                    source,
                    lines,
                    offsets,
                    node.left.end_lineno or lineno,
                    node.left.end_col_offset or 0,
                    node.right.lineno,
                    node.right.col_offset,
                    op_tok,
                )
                if span:
                    try_add(node, "AOR", span[0], span[1], _AOR_MAP[op_tok])

        # 3. LCR
        elif isinstance(node, ast.BoolOp) and len(node.values) >= 2:
            op_tok = "and" if isinstance(node.op, ast.And) else "or"
            span = _find_op_token_span(
                source,
                lines,
                offsets,
                node.values[0].end_lineno or lineno,
                node.values[0].end_col_offset or 0,
                node.values[1].lineno,
                node.values[1].col_offset,
                op_tok,
            )
            if span:
                try_add(node, "LCR", span[0], span[1], _LCR_MAP[op_tok])

        # 4. UOI
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            start = _pos_to_offset(offsets, node.lineno, node.col_offset, lines)
            end = _pos_to_offset(offsets, node.operand.lineno, node.operand.col_offset, lines)
            if source[start:end].strip() == "not":
                try_add(node, "UOI", start, end, "")
        elif isinstance(node, ast.If) and not isinstance(node.test, ast.UnaryOp):
            start = _pos_to_offset(offsets, node.test.lineno, node.test.col_offset, lines)
            end = _pos_to_offset(
                offsets,
                node.test.end_lineno or node.test.lineno,
                node.test.end_col_offset or 0,
                lines,
            )
            expr = source[start:end]
            if "\n" not in expr and len(expr) <= 80:
                try_add(node.test, "UOI", start, end, f"not ({expr})")

        # 5. BCR
        elif isinstance(node, ast.Break):
            start = _pos_to_offset(offsets, node.lineno, node.col_offset, lines)
            end = _pos_to_offset(offsets, node.end_lineno or lineno, node.end_col_offset or 0, lines)
            try_add(node, "BCR", start, end, "continue")
        elif isinstance(node, ast.Continue):
            start = _pos_to_offset(offsets, node.lineno, node.col_offset, lines)
            end = _pos_to_offset(offsets, node.end_lineno or lineno, node.end_col_offset or 0, lines)
            try_add(node, "BCR", start, end, "break")
        elif isinstance(node, ast.Constant) and isinstance(node.value, bool):
            start = _pos_to_offset(offsets, node.lineno, node.col_offset, lines)
            end = _pos_to_offset(offsets, node.end_lineno or lineno, node.end_col_offset or 0, lines)
            repl = "False" if node.value else "True"
            try_add(node, "BCR", start, end, repl)

        # 6. CRP (numeric boundaries only — avoids noisy string/message churn)
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
            and -10 <= node.value <= 1024
        ):
            start = _pos_to_offset(offsets, node.lineno, node.col_offset, lines)
            end = _pos_to_offset(offsets, node.end_lineno or lineno, node.end_col_offset or 0, lines)
            orig_txt = source[start:end]
            # Avoid hex/octal/binary style surprises unless pure decimal
            if orig_txt.isdigit():
                repl = str(node.value + 1)
                try_add(node, "CRP", start, end, repl)

    return mutants
