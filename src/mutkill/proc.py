"""Subprocess execution with immediate process-tree termination on timeout."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = ["CmdResult", "kill_process_tree", "run_cmd"]


@dataclass
class CmdResult:
    returncode: int
    stdout: str
    stderr: str
    elapsed_ms: float
    timed_out: bool = False


def kill_process_tree(pid: int) -> None:
    """Force-terminate a subprocess and all its descendants cross-platform."""

    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        with contextlib.suppress(OSError):
            os.killpg(os.getpgid(pid), signal.SIGKILL)


def run_cmd(
    argv: Sequence[str],
    *,
    cwd: Path | None = None,
    env: Mapping[str, str] | None = None,
    stdin_text: str | None = None,
    timeout_s: float = 30.0,
) -> CmdResult:
    """Run a command with safe UTF-8 decoding and orphan-free timeout handling."""

    kwargs: dict[str, object] = {
        "cwd": str(cwd) if cwd else None,
        "env": dict(env) if env is not None else None,
        "stdin": subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True

    started = time.perf_counter()
    proc = subprocess.Popen(list(argv), **kwargs)  # type: ignore[arg-type]
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_s)
        return CmdResult(
            returncode=proc.returncode,
            stdout=stdout or "",
            stderr=stderr or "",
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        kill_process_tree(proc.pid)
        try:
            stdout, stderr = proc.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = "", ""
        return CmdResult(
            returncode=-9,
            stdout=stdout or "",
            stderr=stderr or "",
            elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
            timed_out=True,
        )
