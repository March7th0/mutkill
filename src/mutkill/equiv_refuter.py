"""Gate-3 Hypothesis differential equivalent-mutant refuter.

Given an original repository tree and a mutated copy, runs a targeted Hypothesis
property check in an isolated subprocess to mechanically search for a concrete
counterexample input where the original and mutated public APIs diverge.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

from mutkill.proc import run_cmd

__all__ = [
    "RefutationResult",
    "has_repo_harness",
    "refute_callable_with_hypothesis",
    "refute_equivalent_with_hypothesis",
]


@dataclass(frozen=True)
class RefutationResult:
    refuted: bool
    status: str  # "refuted" | "not_refuted" | "no_harness" | "timeout" | "error"
    counterexample: str = ""
    orig_outcome: str = ""
    mut_outcome: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


_REPO_HARNESSES: dict[str, str] = {
    "tomli": textwrap.dedent(
        """
        import tomli
        from hypothesis import given, settings, strategies as st

        @st.composite
        def toml_inputs(draw):
            k = draw(st.from_regex(r"[a-zA-Z_][a-zA-Z0-9_]{0,6}", fullmatch=True))
            val = draw(st.one_of(
                st.integers(min_value=-1000, max_value=1000).map(str),
                st.booleans().map(lambda b: "true" if b else "false"),
                st.text(alphabet=st.characters(blacklist_categories=("Cs",), blacklist_characters='"\\\\\\r\\n'), max_size=12).map(lambda s: f'"{s}"'),
                st.lists(st.integers(-50, 50), max_size=4).map(lambda xs: "[" + ", ".join(map(str, xs)) + "]"),
                st.text(max_size=24),
            ))
            if draw(st.booleans()):
                return f"{k} = {val}"
            return val

        def check_one(x):
            try:
                return ("ok", repr(tomli.loads(x)))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "semver": textwrap.dedent(
        """
        import semver
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            return st.one_of(
                st.tuples(
                    st.integers(0, 20),
                    st.integers(0, 20),
                    st.integers(0, 20),
                    st.one_of(st.none(), st.from_regex(r"[a-z0-9][a-z0-9.-]{0,8}", fullmatch=True)),
                    st.one_of(st.none(), st.from_regex(r"[a-z0-9][a-z0-9.-]{0,8}", fullmatch=True)),
                ).map(lambda t: f"{t[0]}.{t[1]}.{t[2]}" + (f"-{t[3]}" if t[3] else "") + (f"+{t[4]}" if t[4] else "")),
                st.text(max_size=20),
            )

        def check_one(x):
            try:
                v = semver.Version.parse(x)
                return ("ok", (str(v), repr(v.bump_major()), repr(v.bump_minor()), repr(v.bump_patch()), repr(v.to_tuple())))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "jmespath": textwrap.dedent(
        """
        import jmespath
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            exprs = st.one_of(
                st.sampled_from([
                    "a", "a.b", "a[0]", "a[-1]", "a[:2]", "a[1:]", "a[*].b",
                    "length(a)", "sort(a)", "keys(@)", "values(@)", "a || b",
                    "a == `1`", "a != `1`", "a < `2`", "a <= `2`", "a > `2`", "a >= `2`",
                    "a[?b > `0`]", "a | [0]", "not_null(a, b)", "reverse(a)", "type(a)",
                ]),
                st.text(max_size=16),
            )
            docs = st.recursive(
                st.one_of(st.none(), st.booleans(), st.integers(-5, 10), st.text(max_size=6)),
                lambda children: st.one_of(
                    st.lists(children, max_size=4),
                    st.dictionaries(st.sampled_from(["a", "b", "c"]), children, max_size=3),
                ),
                max_leaves=6,
            )
            return st.tuples(exprs, docs)

        def check_one(x):
            expr, doc = x
            try:
                return ("ok", repr(jmespath.search(expr, doc)))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "itsdangerous": textwrap.dedent(
        """
        from itsdangerous import URLSafeTimedSerializer, base64_encode, base64_decode
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            return st.one_of(
                st.tuples(st.just("tok"), st.text(min_size=1, max_size=12), st.one_of(st.integers(-100, 100), st.text(max_size=12), st.dictionaries(st.text(max_size=4), st.integers(-5, 5), max_size=3))),
                st.tuples(st.just("b64"), st.binary(max_size=24)),
            )

        def check_one(x):
            try:
                if x[0] == "b64":
                    enc = base64_encode(x[1])
                    return ("ok", (enc, base64_decode(enc)))
                s = URLSafeTimedSerializer(x[1])
                tok = s.dumps(x[2])
                return ("ok", (repr(s.loads(tok)), repr(s.loads_unsafe(tok))))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "cachetools": textwrap.dedent(
        """
        from cachetools import LRUCache, LFUCache, RRCache, FIFOCache, TTLCache
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            return st.tuples(
                st.integers(1, 5),
                st.lists(st.tuples(st.sampled_from(["set", "get", "pop", "del"]), st.integers(0, 6), st.integers(-5, 5)), max_size=15),
            )

        def check_one(x):
            maxsize, ops = x
            results = []
            for cls in (LRUCache, LFUCache, FIFOCache):
                c = cls(maxsize=maxsize)
                trace = []
                for op, k, v in ops:
                    try:
                        if op == "set":
                            c[k] = v
                            trace.append(("s", len(c)))
                        elif op == "get":
                            trace.append(("g", c.get(k)))
                        elif op == "pop":
                            trace.append(("p", c.pop(k, None)))
                        else:
                            del c[k]
                            trace.append(("d", len(c)))
                    except Exception as e:
                        trace.append(("e", type(e).__name__))
                results.append(tuple(trace))
            return ("ok", tuple(results))
        """
    ),
    "tabulate": textwrap.dedent(
        """
        from tabulate import tabulate
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            cell = st.one_of(st.none(), st.integers(-100, 100), st.floats(allow_nan=False, allow_infinity=False, width=32), st.text(max_size=8))
            rows = st.lists(st.lists(cell, max_size=4), max_size=4)
            fmt = st.sampled_from(["simple", "grid", "github", "pipe", "rst", "plain"])
            return st.tuples(rows, fmt)

        def check_one(x):
            rows, fmt = x
            try:
                return ("ok", tabulate(rows, tablefmt=fmt))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "mistune": textwrap.dedent(
        """
        import mistune
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            return st.one_of(
                st.text(max_size=40),
                st.lists(st.sampled_from(["# ", "## ", "- ", "1. ", "> ", "**", "*", "`", "\\n", "a", "b", "[x](https://e.org)", "---"]), max_size=10).map("".join),
            )

        def check_one(x):
            try:
                return ("ok", mistune.html(x))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "croniter": textwrap.dedent(
        """
        from datetime import datetime
        from croniter import croniter
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            expr = st.one_of(
                st.sampled_from(["* * * * *", "*/5 * * * *", "0 0 * * *", "15 10 * * 1-5", "0 12 1 * *"]),
                st.text(max_size=20),
            )
            return expr

        def check_one(x):
            try:
                c = croniter(x, datetime(2026, 1, 1, 0, 0))
                return ("ok", (str(c.get_next(datetime)), str(c.get_prev(datetime))))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "slugify": textwrap.dedent(
        """
        from slugify import slugify
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            return st.tuples(
                st.text(max_size=30),
                st.sampled_from(["-", "_", ""]),
                st.booleans(),
            )

        def check_one(x):
            text, sep, lower = x
            try:
                return ("ok", slugify(text, separator=sep, lowercase=lower))
            except Exception as e:
                return ("err", type(e).__name__)
        """
    ),
    "boltons": textwrap.dedent(
        """
        from boltons import iterutils, strutils, dictutils, mathutils, formatutils
        from hypothesis import given, settings, strategies as st

        def toml_inputs():
            return st.tuples(
                st.lists(st.integers(-20, 20), max_size=12),
                st.integers(1, 5),
                st.text(max_size=24),
                st.integers(-100, 100),
            )

        def check_one(x):
            xs, k, s, n = x
            out = []
            for fn in (
                lambda: iterutils.chunked(xs, k),
                lambda: iterutils.unique(xs),
                lambda: iterutils.flatten(xs),
                lambda: strutils.slugify(s),
                lambda: strutils.camel2under(s),
                lambda: strutils.under2camel(s),
                lambda: mathutils.clamp(n, lower=-10, upper=10),
            ):
                try:
                    out.append(("ok", repr(fn())))
                except Exception as e:
                    out.append(("err", type(e).__name__))
            return tuple(out)
        """
    ),
}

_CHILD_SCRIPT = textwrap.dedent(
    """
    import base64, json, os, pickle, sys
    sys.path.insert(0, os.environ["MUTKILL_TARGET_SRC"])
    {harness}
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("cmd") == "gen":
            from hypothesis import given, settings, HealthCheck
            samples = []
            gen = toml_inputs() if callable(toml_inputs) else toml_inputs
            @given(gen)
            @settings(max_examples=int(req["n"]), deadline=None, database=None, suppress_health_check=list(HealthCheck))
            def _collect(x):
                samples.append(base64.b64encode(pickle.dumps(x)).decode("ascii"))
            _collect()
            sys.stdout.write(json.dumps({{"samples": samples}}) + "\\n")
            sys.stdout.flush()
        elif req.get("cmd") == "eval":
            x = pickle.loads(base64.b64decode(req["x"]))
            try:
                out = check_one(x)
                sys.stdout.write(json.dumps({{"out": repr(out)}}) + "\\n")
            except Exception as exc:
                sys.stdout.write(json.dumps({{"out": repr(("crash", type(exc).__name__, str(exc)))}}) + "\\n")
            sys.stdout.flush()
        elif req.get("cmd") == "quit":
            break
    """
)


def has_repo_harness(repo_name: str) -> bool:
    return repo_name in _REPO_HARNESSES


def _copy_pkg(repo_dir: Path, dst_dir: Path, src_subdir: str) -> bool:
    src_root = repo_dir / "src"
    if src_root.is_dir():
        shutil.copytree(
            src_root, dst_dir / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
        )
        return False
    pkg_dir = repo_dir / src_subdir
    target = dst_dir / "src" / src_subdir
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        pkg_dir, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git")
    )
    return True


def refute_equivalent_with_hypothesis(
    repo_name: str,
    repo_dir: Path,
    rel_path: str,
    orig_source: str,
    start_char: int,
    end_char: int,
    expected_orig: str,
    mutated_text: str,
    *,
    src_subdir: str = "src",
    max_examples: int = 80,
    timeout_s: float = 20.0,
) -> RefutationResult:
    """Search for a Hypothesis counterexample distinguishing original vs mutated repo code."""

    harness = _REPO_HARNESSES.get(repo_name)
    if not harness:
        return RefutationResult(False, "no_harness")

    actual = orig_source[start_char:end_char]
    if actual != expected_orig:
        return RefutationResult(False, "error", counterexample=f"span mismatch: {actual!r}")

    import time

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="mutkill_hyp_") as tmp:
        tmp_path = Path(tmp)
        work_orig = tmp_path / "orig"
        work_mut = tmp_path / "mut"
        is_flat = _copy_pkg(repo_dir, work_orig, src_subdir)
        _copy_pkg(repo_dir, work_mut, src_subdir)
        mut_target = (work_mut / "src" / rel_path) if is_flat else (work_mut / rel_path)
        mut_target.write_text(
            orig_source[:start_char] + mutated_text + orig_source[end_char:],
            encoding="utf-8",
        )
        child_py = tmp_path / "_child.py"
        child_py.write_text(_CHILD_SCRIPT.format(harness=harness), encoding="utf-8")

        runner_py = tmp_path / "_driver.py"
        runner_py.write_text(
            textwrap.dedent(
                f"""
                import base64, json, os, pickle, subprocess, sys
                def spawn(src_dir):
                    env = os.environ.copy()
                    env["MUTKILL_TARGET_SRC"] = str(src_dir)
                    env["PYTHONNOUSERSITE"] = "1"
                    env["PYTHONDONTWRITEBYTECODE"] = "1"
                    return subprocess.Popen(
                        [sys.executable, {str(child_py)!r}],
                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, encoding="utf-8", errors="replace", env=env,
                    )
                p_orig = spawn({str(work_orig / 'src')!r})
                p_mut = spawn({str(work_mut / 'src')!r})
                try:
                    p_orig.stdin.write(json.dumps({{"cmd": "gen", "n": {int(max_examples)}}}) + "\\n")
                    p_orig.stdin.flush()
                    gen_line = p_orig.stdout.readline()
                    samples = json.loads(gen_line)["samples"] if gen_line else []
                    result = {{"refuted": False, "status": "not_refuted", "tested": len(samples)}}
                    for s in samples:
                        req = json.dumps({{"cmd": "eval", "x": s}}) + "\\n"
                        p_orig.stdin.write(req); p_orig.stdin.flush()
                        p_mut.stdin.write(req); p_mut.stdin.flush()
                        lo = p_orig.stdout.readline()
                        lm = p_mut.stdout.readline()
                        if not lo or not lm:
                            continue
                        oo = json.loads(lo)["out"]
                        om = json.loads(lm)["out"]
                        if oo != om:
                            ce = repr(pickle.loads(base64.b64decode(s)))
                            result = {{
                                "refuted": True, "status": "refuted",
                                "counterexample": ce[:300],
                                "orig_outcome": oo[:300],
                                "mut_outcome": om[:300],
                                "tested": len(samples),
                            }}
                            break
                    print(json.dumps(result))
                finally:
                    for p in (p_orig, p_mut):
                        try:
                            p.stdin.write(json.dumps({{"cmd": "quit"}}) + "\\n")
                            p.stdin.flush()
                            p.wait(timeout=2)
                        except Exception:
                            p.kill()
                """
            ),
            encoding="utf-8",
        )
        res = run_cmd([sys.executable, str(runner_py)], cwd=tmp_path, timeout_s=timeout_s)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if res.timed_out:
            return RefutationResult(False, "timeout", duration_ms=dur_ms)
        if res.returncode != 0:
            return RefutationResult(
                False, "error", counterexample=(res.stderr or res.stdout)[:300], duration_ms=dur_ms
            )
        try:
            payload = json.loads(res.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            return RefutationResult(False, "error", counterexample=res.stdout[:200], duration_ms=dur_ms)
        return RefutationResult(
            refuted=bool(payload.get("refuted")),
            status=str(payload.get("status", "not_refuted")),
            counterexample=str(payload.get("counterexample", "")),
            orig_outcome=str(payload.get("orig_outcome", "")),
            mut_outcome=str(payload.get("mut_outcome", "")),
            duration_ms=dur_ms,
        )


def refute_callable_with_hypothesis(
    orig_fn: object,
    mut_fn: object,
    strategy: object,
    *,
    max_examples: int = 100,
) -> RefutationResult:
    """In-process Hypothesis differential check between two callables (for unit tests & CLI)."""

    import time

    from hypothesis import HealthCheck, given, settings

    t0 = time.perf_counter()
    found: dict[str, str] = {}

    def call(fn: object, arg: object) -> str:
        try:
            return repr(("ok", fn(arg)))  # type: ignore[operator]
        except Exception as exc:  # noqa: BLE001
            return repr(("err", type(exc).__name__))

    @given(strategy)  # type: ignore[arg-type]
    @settings(
        max_examples=max_examples,
        deadline=None,
        database=None,
        suppress_health_check=list(HealthCheck),
    )
    def _prop(arg: object) -> None:
        o = call(orig_fn, arg)
        m = call(mut_fn, arg)
        if o != m:
            found["ce"] = repr(arg)
            found["orig"] = o
            found["mut"] = m
            raise AssertionError(f"diverged on {arg!r}: {o} != {m}")

    try:
        _prop()
    except AssertionError:
        return RefutationResult(
            refuted=True,
            status="refuted",
            counterexample=found.get("ce", "")[:300],
            orig_outcome=found.get("orig", "")[:300],
            mut_outcome=found.get("mut", "")[:300],
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    return RefutationResult(
        refuted=False,
        status="not_refuted",
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
