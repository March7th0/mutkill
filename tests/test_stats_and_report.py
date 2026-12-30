"""Unit tests for stats, runner response parsing, and XSS-safe bilingual report rendering."""

from __future__ import annotations

import math

import pytest

from mutkill.report import render_html_report
from mutkill.runner import McodeExecRunner, parse_llm_response
from mutkill.stats import compute_summary, fisher_exact_two_sided, wilson_ci


def test_wilson_and_fisher() -> None:
    lo, hi = wilson_ci(10, 10)
    assert 0.7 < lo < 0.75
    assert math.isclose(hi, 1.0, abs_tol=1e-12)
    assert wilson_ci(0, 0) == (0.0, 0.0)
    p = fisher_exact_two_sided(10, 0, 0, 10)
    assert p < 1e-4
    assert fisher_exact_two_sided(5, 5, 5, 5) == 1.0


def test_runner_model_guard_and_response_parser() -> None:
    r = McodeExecRunner()
    with pytest.raises(ValueError):
        r.validate_model("custom_provider:gpt-x")
    with pytest.raises(ValueError):
        r.validate_model("openai/gpt-5")
    argv = r.build_argv("mcode", "minimax/MiniMax-M4", None, pytest.importorskip("pathlib").Path("."), 120)
    assert "--mode" in argv and "lightweight" in argv
    assert "--effort" in argv and "high" in argv
    argv_low = r.build_argv(
        "mcode",
        "minimax/MiniMax-M4",
        None,
        pytest.importorskip("pathlib").Path("."),
        120,
        effort="low",
    )
    assert argv_low[argv_low.index("--effort") + 1] == "low"

    # Strict silent-fallback guard must reject modelReplacement or mismatched actual_model
    with pytest.raises(RuntimeError, match="silent model fallback"):
        r.assert_no_model_fallback(
            {"modelReplacement": {"tier": "runtime_fallback"}},
            "minimax/MiniMax-M4",
            "minimax/MiniMax-M3.1-Flash",
        )
    with pytest.raises(RuntimeError, match="silent model fallback"):
        r.assert_no_model_fallback({}, "minimax/MiniMax-M4", "minimax/MiniMax-M3.1-Flash")
    r.assert_no_model_fallback({}, "minimax/MiniMax-M4", "minimax/MiniMax-M4")

    parsed = parse_llm_response(
        "VERDICT: KILLABLE\nBoundary at 18.\n```python\ndef test_x():\n    assert 1 == 1\n```\n"
    )
    assert parsed.verdict == "KILLABLE"
    assert "def test_x" in parsed.test_code

    eq = parse_llm_response("VERDICT: EQUIVALENT\nDead branch proven unreachable.")
    assert eq.verdict == "EQUIVALENT"
    assert eq.test_code == ""


def test_summary_and_report_xss_safety() -> None:
    trials = [
        {
            "trial_id": "minimax-m3.1-flash__m1",
            "status": "completed",
            "arm": "minimax-m3.1-flash",
            "mutant_id": "m1",
            "repo": "tomli",
            "operator": "ROR",
            "killed": False,
            "final_verdict": "EQUIVALENT",
            "anti_cheat_rejections": 1,
            "escalated_to_m4": False,
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_tokens": 0,
            "total_tokens": 150,
            "duration_ms": 500.0,
        },
        {
            "trial_id": "cascade_flash_to_m4__m1",
            "status": "completed",
            "arm": "cascade_flash_to_m4",
            "mutant_id": "m1",
            "repo": "tomli",
            "operator": "ROR",
            "killed": True,
            "final_verdict": "KILLABLE",
            "anti_cheat_rejections": 0,
            "escalated_to_m4": True,
            "input_tokens": 300,
            "output_tokens": 120,
            "cache_read_tokens": 50,
            "total_tokens": 470,
            "duration_ms": 1500.0,
        },
    ]
    summary = compute_summary(trials)
    assert summary["proven_killable_mutants"] == 1
    assert summary["by_arm"]["minimax-m3.1-flash"]["false_equivalent"] == 1
    assert summary["by_arm"]["cascade_flash_to_m4"]["escalated_to_m4"] == 1

    bundle = {
        "summary": summary,
        "featured_cases": [
            {
                "tag": "cascade_rescue",
                "arm": "cascade_flash_to_m4",
                "mutant_id": "m1",
                "repo": "tomli",
                "repo_full": "hukkin/tomli",
                "rel_path": "src/tomli/_parser.py",
                "lineno": 12,
                "operator": "ROR",
                "enclosing_symbol": "</script><script>alert(1)</script>",
                "diff": "- a < b\n+ a <= b\n",
                "winning_test_code": "def test_k():\n    assert '</script>' != ''\n",
                "turns_used": 2,
                "total_tokens": 470,
            }
        ],
    }
    html_doc = render_html_report(bundle)
    assert "English / 中文" in html_doc
    assert "data-zh=" in html_doc
    assert "</script><script>alert(1)" not in html_doc
    assert "<\\/script>" in html_doc
