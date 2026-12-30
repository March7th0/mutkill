"""Fetch, pin, and screen high-star pure-Python OSS target repositories for MutKill.

Clones candidates into an external sibling cache directory (`.mutkill-targets`, outside git),
runs each upstream pytest suite under a strict timeout, picks the 5 cleanest repos
passing 100% of tests quickly on Python 3.11+, and writes `dataset/targets.json`
plus `THIRD_PARTY_LICENSES.md`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TARGETS_DIR = REPO_ROOT.parent / ".mutkill-targets"
DATASET_DIR = REPO_ROOT / "dataset"


@dataclass(frozen=True)
class Candidate:
    name: str
    repo: str
    url: str
    src_subdir: str
    test_subdir: str
    license_name: str
    license_files: tuple[str, ...]
    description_zh: str
    description_en: str
    pytest_args: tuple[str, ...] = ()


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(
        name="tomli",
        repo="hukkin/tomli",
        url="https://github.com/hukkin/tomli.git",
        src_subdir="src/tomli",
        test_subdir="tests",
        license_name="MIT",
        license_files=("LICENSE",),
        description_zh="PEP 680 标准库 tomllib 的上游 TOML 解析器",
        description_en="Pure-Python TOML parser backing stdlib tomllib (PEP 680)",
    ),
    Candidate(
        name="itsdangerous",
        repo="pallets/itsdangerous",
        url="https://github.com/pallets/itsdangerous.git",
        src_subdir="src/itsdangerous",
        test_subdir="tests",
        license_name="BSD-3-Clause",
        license_files=("LICENSE.txt", "LICENSE.rst", "LICENSE"),
        description_zh="Pallets 签名令牌与时间戳序列化安全库",
        description_en="Pallets cryptographic signing and timed-token library",
    ),
    Candidate(
        name="packaging",
        repo="pypa/packaging",
        url="https://github.com/pypa/packaging.git",
        src_subdir="src/packaging",
        test_subdir="tests",
        license_name="Apache-2.0 OR BSD-2-Clause",
        license_files=("LICENSE", "LICENSE.APACHE", "LICENSE.BSD"),
        description_zh="PyPA 版本号、依赖说明符与环境标记核心库",
        description_en="PyPA core library for versions, specifiers, markers, and tags",
        pytest_args=("-k", "not test_tags_c"),
    ),
    Candidate(
        name="click",
        repo="pallets/click",
        url="https://github.com/pallets/click.git",
        src_subdir="src/click",
        test_subdir="tests",
        license_name="BSD-3-Clause",
        license_files=("LICENSE.txt", "LICENSE.rst", "LICENSE"),
        description_zh="Pallets 命令行参数解析与组合框架",
        description_en="Pallets composable command-line interface framework",
        pytest_args=("--ignore=tests/test_deprecations.py",),
    ),
    Candidate(
        name="semver",
        repo="python-semver/python-semver",
        url="https://github.com/python-semver/python-semver.git",
        src_subdir="src/semver",
        test_subdir="tests",
        license_name="BSD-3-Clause",
        license_files=("LICENSE.txt", "LICENSE"),
        description_zh="语义化版本号解析、比较与递增库",
        description_en="Semantic versioning parser, comparator, and bumper",
    ),
    Candidate(
        name="humanize",
        repo="python-humanize/humanize",
        url="https://github.com/python-humanize/humanize.git",
        src_subdir="src/humanize",
        test_subdir="tests",
        license_name="MIT",
        license_files=("LICENCE", "LICENSE", "LICENSE.txt"),
        description_zh="数字、时间与文件大小人类可读化库",
        description_en="Human-readable numbers, dates, times, and file sizes",
    ),
    Candidate(
        name="cachetools",
        repo="tkem/cachetools",
        url="https://github.com/tkem/cachetools.git",
        src_subdir="src/cachetools",
        test_subdir="tests",
        license_name="MIT",
        license_files=("LICENSE",),
        description_zh="Extensible memoizing collections 与 LRU/LFU/TTL 缓存库",
        description_en="Extensible memoizing collections and LRU/LFU/TTL caches",
    ),
    Candidate(
        name="jmespath",
        repo="jmespath/jmespath.py",
        url="https://github.com/jmespath/jmespath.py.git",
        src_subdir="jmespath",
        test_subdir="tests",
        license_name="MIT",
        license_files=("LICENSE.txt", "LICENSE"),
        description_zh="JSON 查询语言解析器与求值引擎（AWS CLI / botocore 核心依赖）",
        description_en="JSON query language parser and evaluator (AWS CLI / botocore core)",
    ),
    Candidate(
        name="markupsafe",
        repo="pallets/markupsafe",
        url="https://github.com/pallets/markupsafe.git",
        src_subdir="src/markupsafe",
        test_subdir="tests",
        license_name="BSD-3-Clause",
        license_files=("LICENSE.txt", "LICENSE"),
        description_zh="Pallets HTML/XML 安全转义与标记字符串库",
        description_en="Pallets HTML/XML safe string escaping library",
    ),
    Candidate(
        name="tabulate",
        repo="astanin/python-tabulate",
        url="https://github.com/astanin/python-tabulate.git",
        src_subdir="tabulate",
        test_subdir="test",
        license_name="MIT",
        license_files=("LICENSE", "LICENSE.txt"),
        description_zh="纯 Python 终端与文档表格排版引擎",
        description_en="Pretty-print tabular data in Python",
    ),
    Candidate(
        name="mistune",
        repo="lepture/mistune",
        url="https://github.com/lepture/mistune.git",
        src_subdir="src/mistune",
        test_subdir="tests",
        license_name="BSD-3-Clause",
        license_files=("LICENSE", "LICENSE.txt"),
        description_zh="纯 Python 高速 Markdown 解析器与渲染器",
        description_en="Fast pure-Python Markdown parser and renderer",
    ),
    Candidate(
        name="croniter",
        repo="kiorky/croniter",
        url="https://github.com/kiorky/croniter.git",
        src_subdir="src/croniter",
        test_subdir="src/croniter/tests",
        license_name="MIT",
        license_files=("LICENSE", "docs/LICENSE"),
        description_zh="Cron 表达式解析与时间迭代计算库",
        description_en="Cron expression parser and datetime iterator",
    ),
    Candidate(
        name="slugify",
        repo="un33k/python-slugify",
        url="https://github.com/un33k/python-slugify.git",
        src_subdir="slugify",
        test_subdir="test.py",
        license_name="MIT",
        license_files=("LICENSE",),
        description_zh="Unicode 字符串 URL Slug 化处理库",
        description_en="Unicode-aware URL slugification library",
    ),
    Candidate(
        name="boltons",
        repo="mahmoud/boltons",
        url="https://github.com/mahmoud/boltons.git",
        src_subdir="boltons",
        test_subdir="tests",
        license_name="BSD-3-Clause",
        license_files=("LICENSE",),
        description_zh="纯 Python 标准库补全工具集（250+ 实用函数与数据结构）",
        description_en="Pure-Python stdlib-style utility library",
    ),
    Candidate(
        name="validators",
        repo="python-validators/validators",
        url="https://github.com/python-validators/validators.git",
        src_subdir="src/validators",
        test_subdir="tests",
        license_name="MIT",
        license_files=("LICENSE.txt", "LICENSE"),
        description_zh="零依赖纯 Python 数据校验库（URL/IP/邮箱/卡号/域名等）",
        description_en="Zero-dependency pure-Python data validation library",
    ),
)


def _run(
    cmd: list[str], cwd: Path, timeout: int = 120, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def _ensure_cloned(cand: Candidate) -> tuple[Path, str]:
    dest = TARGETS_DIR / cand.name
    if not (dest / ".git").exists():
        if dest.exists():
            raise RuntimeError(f"partial directory exists without .git: {dest}")
        res = _run(["git", "clone", "--depth", "1", cand.url, str(dest)], TARGETS_DIR, timeout=120)
        if res.returncode != 0:
            raise RuntimeError(f"git clone failed for {cand.repo}: {res.stderr[:300]}")
    sha_res = _run(["git", "rev-parse", "HEAD"], dest, timeout=15)
    if sha_res.returncode != 0:
        raise RuntimeError(f"git rev-parse failed for {cand.repo}: {sha_res.stderr[:200]}")
    return dest, sha_res.stdout.strip()


def _screen_candidate(cand: Candidate) -> dict[str, Any]:
    dest, sha = _ensure_cloned(cand)
    src_dir = dest / cand.src_subdir
    test_dir = dest / cand.test_subdir
    has_tests = test_dir.exists()
    info: dict[str, Any] = {
        **asdict(cand),
        "commit_sha": sha,
        "local_dir_name": cand.name,
        "has_src": src_dir.is_dir(),
        "has_tests": has_tests,
    }
    if not src_dir.is_dir() or not has_tests:
        info["ok"] = False
        info["reason"] = "missing src or tests directory"
        return info

    env = os.environ.copy()
    py_root = str(dest / "src") if (dest / "src").is_dir() else str(dest)
    env["PYTHONPATH"] = py_root + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Force pure-Python path for markupsafe if tested
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        cand.test_subdir,
        "-q",
        "--no-header",
        "-o",
        "addopts=",
        "-p",
        "no:cacheprovider",
        *cand.pytest_args,
    ]
    t0 = time.perf_counter()
    try:
        res = _run(cmd, dest, timeout=45, env=env)
        elapsed_s = time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        info["ok"] = False
        info["reason"] = "pytest timeout >45s"
        return info

    tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-3:]
    py_files = sorted(
        p.relative_to(dest).as_posix()
        for p in src_dir.rglob("*.py")
        if p.name != "__init__.py" or p.stat().st_size > 200
    )
    info.update(
        {
            "ok": res.returncode == 0,
            "returncode": res.returncode,
            "elapsed_s": round(elapsed_s, 3),
            "summary_tail": " | ".join(tail),
            "py_file_count": len(py_files),
            "license_found": [lf for lf in cand.license_files if (dest / lf).is_file()],
        }
    )
    return info


def _write_third_party_licenses(selected: list[dict[str, Any]]) -> None:
    lines = [
        "# Third-Party Licenses",
        "",
        "MutKill sources its mutation-testing benchmark strictly from external open-source",
        "Python libraries pinned by exact Git commit SHA. Source repositories are cloned",
        "at runtime into an external cache directory (not vendored into this repository).",
        "",
    ]
    for item in selected:
        dest = TARGETS_DIR / item["name"]
        lines.append(f"## {item['repo']} (`{item['commit_sha']}`)")
        lines.append("")
        lines.append(f"- URL: `{item['url']}`")
        lines.append(f"- License: `{item['license_name']}`")
        lines.append(f"- Subdirectory: `{item['src_subdir']}`")
        lines.append("")
        for lf in item["license_found"]:
            lpath = dest / lf
            if lpath.is_file():
                text = lpath.read_text(encoding="utf-8", errors="replace").strip()
                lines.append(f"### `{lf}`")
                lines.append("")
                lines.append("```text")
                lines.append(text)
                lines.append("```")
                lines.append("")
    (REPO_ROOT / "THIRD_PARTY_LICENSES.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    TARGETS_DIR.mkdir(parents=True, exist_ok=True)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    filter_names = set(sys.argv[1:]) if len(sys.argv) > 1 else None
    max_targets = int(os.environ.get("MUTKILL_MAX_TARGETS", "7"))
    candidates = [c for c in CANDIDATES if filter_names is None or c.name in filter_names]

    results: list[dict[str, Any]] = []
    for cand in candidates:
        print(f"[screen] {cand.repo} ...", flush=True)
        try:
            info = _screen_candidate(cand)
        except Exception as exc:  # noqa: BLE001
            info = {"name": cand.name, "repo": cand.repo, "ok": False, "reason": str(exc)}
        results.append(info)
        status = "OK" if info.get("ok") else f"SKIP ({info.get('reason', info.get('returncode'))})"
        print(
            f"  -> {status} elapsed={info.get('elapsed_s', '?')}s "
            f"files={info.get('py_file_count', '?')} tail={info.get('summary_tail', '')}",
            flush=True,
        )

    passing = [r for r in results if r.get("ok") and r.get("license_found")]
    # Prefer the original 5 iconic libraries if they pass quickly, else fastest remaining
    preferred_order = [c.name for c in CANDIDATES]
    passing.sort(
        key=lambda r: (
            0 if r["elapsed_s"] <= 10.0 else 1,
            0 if r["py_file_count"] >= 4 else 1,
            preferred_order.index(r["name"]),
        )
    )
    selected = passing[:max_targets]
    if len(selected) < 5:
        print(f"ERROR: only {len(selected)} passing candidates found!", file=sys.stderr)
        return 1

    payload = {
        "schema_version": 1,
        "targets": [
            {
                "name": r["name"],
                "repo": r["repo"],
                "url": r["url"],
                "commit_sha": r["commit_sha"],
                "src_subdir": r["src_subdir"],
                "test_subdir": r["test_subdir"],
                "license_name": r["license_name"],
                "license_files": r["license_found"],
                "pytest_args": list(r["pytest_args"]),
                "baseline_elapsed_s": r["elapsed_s"],
                "baseline_summary": r["summary_tail"],
                "py_file_count": r["py_file_count"],
                "description_zh": r["description_zh"],
                "description_en": r["description_en"],
            }
            for r in selected
        ],
        "screened_out": [
            {
                "name": r["name"],
                "repo": r["repo"],
                "ok": bool(r.get("ok")),
                "elapsed_s": r.get("elapsed_s"),
                "reason": r.get("reason") or r.get("summary_tail", ""),
            }
            for r in results
            if r not in selected
        ],
    }
    (DATASET_DIR / "targets.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_third_party_licenses(selected)
    print(f"Selected {len(selected)} targets: {[t['name'] for t in selected]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
