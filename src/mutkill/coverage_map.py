"""Line-to-pytest-nodeid coverage mapping using `coverage` dynamic contexts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from mutkill.proc import run_cmd

__all__ = ["collect_line_coverage_map"]

_PLUGIN_CODE = r"""
import json, os, sys
from pathlib import Path
import coverage
import pytest

SRC_DIR = Path(os.environ["MUTKILL_COV_SRC"]).resolve()
OUT_PATH = Path(os.environ["MUTKILL_COV_OUT"]).resolve()
REPO_ROOT = Path(os.environ["MUTKILL_COV_ROOT"]).resolve()

_cov = coverage.Coverage(data_file=None, source=[str(SRC_DIR)], branch=False)
_cov.start()

def pytest_runtest_protocol(item, nextitem):
    _cov.switch_context(item.nodeid)

def pytest_sessionfinish(session, exitstatus):
    _cov.stop()
    data = _cov.get_data()
    line_map = {}
    for fname in data.measured_files():
        p = Path(fname).resolve()
        try:
            rel = p.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            continue
        ctxs = data.contexts_by_lineno(fname)
        for lineno, nodeids in ctxs.items():
            clean = sorted(n for n in nodeids if n)
            if clean:
                line_map.setdefault(rel, {})[str(lineno)] = clean
    OUT_PATH.write_text(json.dumps(line_map), encoding="utf-8")
"""


def collect_line_coverage_map(
    repo_dir: Path,
    src_subdir: str,
    test_subdir: str,
    work_dir: Path,
    *,
    pytest_args: tuple[str, ...] = (),
    timeout_s: float = 90.0,
) -> dict[str, dict[int, list[str]]]:
    """Run upstream pytest once under `coverage` contexts to map `rel_path -> line -> nodeids`."""

    work_dir.mkdir(parents=True, exist_ok=True)
    plugin_path = work_dir / "_mutkill_cov_plugin.py"
    out_path = work_dir / "_mutkill_cov_map.json"
    plugin_path.write_text(_PLUGIN_CODE, encoding="utf-8")

    env = os.environ.copy()
    py_root = repo_dir / "src" if (repo_dir / "src").is_dir() else repo_dir
    env["PYTHONPATH"] = (
        str(py_root)
        + os.pathsep
        + str(work_dir)
        + os.pathsep
        + env.get("PYTHONPATH", "")
    )
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MUTKILL_COV_SRC"] = str(repo_dir / src_subdir)
    env["MUTKILL_COV_OUT"] = str(out_path)
    env["MUTKILL_COV_ROOT"] = str(repo_dir)

    cmd = [
        sys.executable,
        "-m",
        "pytest",
        test_subdir,
        "-q",
        "--no-header",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        "-p",
        "_mutkill_cov_plugin",
        *pytest_args,
    ]
    res = run_cmd(cmd, cwd=repo_dir, env=env, timeout_s=timeout_s)
    if res.timed_out:
        raise RuntimeError(f"coverage run timed out for {repo_dir.name}")
    if res.returncode != 0:
        raise RuntimeError(
            f"coverage run failed for {repo_dir.name} (rc={res.returncode}): {res.stderr[:300]}"
        )
    if not out_path.is_file():
        raise RuntimeError(f"coverage map not emitted for {repo_dir.name}")

    raw = json.loads(out_path.read_text(encoding="utf-8"))
    result: dict[str, dict[int, list[str]]] = {}
    for rel, lines_dict in raw.items():
        result[rel] = {int(k): list(v) for k, v in lines_dict.items()}
    return result
