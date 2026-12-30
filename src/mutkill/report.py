"""Chinese-first bilingual offline HTML report generator for MutKill.

Zero external CDN dependencies, strict XSS escaping via `html.escape` + safe JSON
embedding (`</` escaped to `<\\/`), interactive `中文 / English` toggle, 30-second
plain-language guide, inline SVG Cost-vs-Kill Pareto scatter, inline SVG per-repo
bar chart, operator breakdown table, Fisher exact significance table, and featured
mutant diff + PR-ready killing unit-test viewer.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["render_html_report", "write_html_report"]

_ARM_COLORS: dict[str, str] = {
    "minimax-m3.1-flash": "#2563eb",
    "minimax-m4-low": "#7c3aed",
    "minimax-m4-high": "#dc2626",
    "cascade_flash_to_m4": "#059669",
}

_ARM_LABELS: dict[str, tuple[str, str]] = {
    "minimax-m3.1-flash": ("MiniMax-M3.1-Flash (单模型)", "MiniMax-M3.1-Flash (single)"),
    "minimax-m4-low": ("MiniMax-M4 (low 推理)", "MiniMax-M4 (low effort)"),
    "minimax-m4-high": ("MiniMax-M4 (high 推理)", "MiniMax-M4 (high effort)"),
    "cascade_flash_to_m4": ("级联 Flash→M4 (工程推荐)", "Cascade Flash→M4"),
}


def _safe_json_for_script(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_pct(val: float) -> str:
    return f"{val * 100.0:.1f}%"


def _fmt_ci(ci: list[float] | tuple[float, float]) -> str:
    if len(ci) != 2:
        return "—"
    return f"[{ci[0] * 100:.1f}%, {ci[1] * 100:.1f}%]"


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return f"{p:.3e}"
    return f"{p:.4f}"


def _build_pareto_svg(by_arm: Mapping[str, Mapping[str, Any]]) -> str:
    w, h = 680, 320
    pad_l, pad_r, pad_t, pad_b = 72, 36, 30, 56
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    points: list[tuple[str, float, float, int, int, int]] = []
    for arm, st in by_arm.items():
        avg_tok = float(st.get("avg_tokens", 0.0))
        kr = float(st.get("kill_rate", 0.0))
        points.append(
            (arm, avg_tok, kr, int(st.get("killed", 0)), int(st.get("n", 0)), int(st.get("false_equivalent", 0)))
        )
    max_tok = max((p[1] for p in points), default=1000.0)
    max_tok = max(max_tok * 1.15, 1000.0)

    def sx(tok: float) -> float:
        return pad_l + (tok / max_tok) * plot_w

    def sy(kr: float) -> float:
        return pad_t + (1.0 - kr) * plot_h

    grid: list[str] = []
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = sy(frac)
        grid.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" class="grid"/>')
        grid.append(f'<text x="{pad_l - 10}" y="{y + 4:.1f}" text-anchor="end" class="axis-lbl">{int(frac * 100)}%</text>')
    for i in range(5):
        tok_v = max_tok * (i / 4.0)
        x = sx(tok_v)
        grid.append(f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" class="grid"/>')
        lbl = f"{tok_v / 1000:.1f}k" if tok_v >= 1000 else f"{tok_v:.0f}"
        grid.append(f'<text x="{x:.1f}" y="{h - pad_b + 20}" text-anchor="middle" class="axis-lbl">{lbl}</text>')

    dots: list[str] = []
    for arm, avg_tok, kr, killed, n, feq in points:
        x, y = sx(avg_tok), sy(kr)
        color = _ARM_COLORS.get(arm, "#475569")
        r = 10 if arm == "cascade_flash_to_m4" else 8
        zh_lbl = _ARM_LABELS.get(arm, (arm, arm))[0]
        anchor = "end" if x > w - 180 else "start"
        dx = -14 if anchor == "end" else 14
        dy = -10 if y > pad_t + 35 else 18
        dots.append(
            f'<g class="pareto-pt">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}" fill-opacity="0.9" stroke="#fff" stroke-width="2">'
            f'<title>{_esc(zh_lbl)}: {killed}/{n} ({_fmt_pct(kr)}), avg {avg_tok:.0f} tok, false-eq={feq}</title></circle>'
            f'<text x="{x + dx:.1f}" y="{y + dy:.1f}" text-anchor="{anchor}" class="pt-lbl">{_esc(arm)} ({_fmt_pct(kr)})</text>'
            f"</g>"
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Cost vs Kill Pareto">'
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" class="chart-bg"/>'
        f"{''.join(grid)}"
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" class="axis"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" class="axis"/>'
        f'<text x="{pad_l + plot_w / 2:.1f}" y="{h - 14}" text-anchor="middle" class="axis-title" '
        f'data-zh="单变异体平均 Token 消耗（含缓存，越左越省）" data-en="Avg tokens / mutant (incl. cache, left is cheaper)">单变异体平均 Token 消耗（含缓存，越左越省）</text>'
        f'<text transform="rotate(-90)" x="{-(pad_t + plot_h / 2):.1f}" y="22" text-anchor="middle" class="axis-title" '
        f'data-zh="机械验证击杀率（越高越强）" data-en="Mechanically verified kill rate">机械验证击杀率（越高越强）</text>'
        f"{''.join(dots)}"
        f"</svg>"
    )


def _build_repo_bar_svg(by_repo: Mapping[str, Mapping[str, Mapping[str, Any]]], arms: list[str]) -> str:
    repos = sorted(by_repo.keys())
    if not repos or not arms:
        return ""
    w, h = 760, 320
    pad_l, pad_r, pad_t, pad_b = 58, 24, 34, 68
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b
    group_w = plot_w / max(len(repos), 1)
    bar_w = min(28.0, (group_w * 0.72) / max(len(arms), 1))

    parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Kill rate by repository">',
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" class="chart-bg"/>',
    ]
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        y = pad_t + (1.0 - frac) * plot_h
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" class="axis-lbl">{int(frac * 100)}%</text>')

    for ri, repo in enumerate(repos):
        gx = pad_l + ri * group_w + (group_w - bar_w * len(arms)) / 2.0
        for ai, arm in enumerate(arms):
            st = by_repo[repo].get(arm, {})
            kr = float(st.get("kill_rate", 0.0))
            killed = int(st.get("killed", 0))
            n = int(st.get("n", 0))
            bh = kr * plot_h
            x = gx + ai * bar_w
            y = pad_t + plot_h - bh
            color = _ARM_COLORS.get(arm, "#475569")
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 2:.1f}" height="{max(bh, 1.0):.1f}" '
                f'rx="3" fill="{color}"><title>{_esc(repo)} / {_esc(arm)}: {killed}/{n} ({_fmt_pct(kr)})</title></rect>'
            )
        cx = pad_l + (ri + 0.5) * group_w
        parts.append(f'<text x="{cx:.1f}" y="{h - pad_b + 20}" text-anchor="middle" class="axis-lbl">{_esc(repo)}</text>')

    # Legend
    lx = pad_l
    for arm in arms:
        color = _ARM_COLORS.get(arm, "#475569")
        parts.append(f'<rect x="{lx}" y="12" width="12" height="12" rx="3" fill="{color}"/>')
        parts.append(f'<text x="{lx + 17}" y="22" class="legend-lbl">{_esc(arm)}</text>')
        lx += 150

    parts.append(f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" class="axis"/>')
    parts.append("</svg>")
    return "".join(parts)


def render_html_report(bundle: Mapping[str, Any]) -> str:
    summary = bundle.get("summary", {})
    by_arm: Mapping[str, Mapping[str, Any]] = summary.get("by_arm", {})
    by_repo: Mapping[str, Mapping[str, Mapping[str, Any]]] = summary.get("by_repo", {})
    by_op: Mapping[str, Mapping[str, Mapping[str, Any]]] = summary.get("by_operator", {})
    pairwise: list[Mapping[str, Any]] = list(summary.get("pairwise", []))
    equiv_audit: Mapping[str, Any] = bundle.get("equiv_audit", {})
    equiv_items: list[Mapping[str, Any]] = list(equiv_audit.get("items", []))
    featured: list[Mapping[str, Any]] = list(bundle.get("featured_cases", []))
    arms = list(by_arm.keys())

    total_trials = int(summary.get("total_trials", 0))
    unique_mutants = int(summary.get("unique_mutants", 0))
    proven_killable = int(summary.get("proven_killable_mutants", 0))
    total_tokens = int(summary.get("total_tokens", 0))

    cascade = by_arm.get("cascade_flash_to_m4", {})
    m4 = by_arm.get("minimax-m4-high", {})
    flash = by_arm.get("minimax-m3.1-flash", {})

    arm_rows_html: list[str] = []
    for arm in arms:
        st = by_arm[arm]
        zh_lbl, en_lbl = _ARM_LABELS.get(arm, (arm, arm))
        dot = _ARM_COLORS.get(arm, "#475569")
        tpk = st.get("tokens_per_kill")
        tpk_str = f"{tpk:,.0f}" if isinstance(tpk, (int, float)) else "—"
        arm_rows_html.append(
            f"<tr>"
            f'<td><span class="dot" style="background:{dot}"></span>'
            f'<span data-zh="{_esc(zh_lbl)}" data-en="{_esc(en_lbl)}">{_esc(zh_lbl)}</span></td>'
            f"<td>{int(st.get('killed', 0))}/{int(st.get('n', 0))}</td>"
            f"<td><strong>{_fmt_pct(float(st.get('kill_rate', 0.0)))}</strong> "
            f'<span class="muted">{_fmt_ci(st.get("kill_ci95", []))}</span></td>'
            f"<td>{int(st.get('claimed_equivalent', 0))}</td>"
            f"<td><strong>{int(st.get('false_equivalent', 0))}</strong></td>"
            f"<td>{int(st.get('anti_cheat_rejections', 0))}</td>"
            f"<td>{int(st.get('escalated_to_m4', 0))}</td>"
            f"<td>{float(st.get('avg_tokens', 0.0)):,.0f}</td>"
            f"<td>{tpk_str}</td>"
            f"</tr>"
        )

    op_rows_html: list[str] = []
    for op in sorted(by_op.keys()):
        cells = [f"<td><code>{_esc(op)}</code></td>"]
        for arm in arms:
            st = by_op[op].get(arm)
            if st:
                cells.append(f"<td>{int(st['killed'])}/{int(st['n'])} ({_fmt_pct(float(st['kill_rate']))})</td>")
            else:
                cells.append("<td>—</td>")
        op_rows_html.append(f"<tr>{''.join(cells)}</tr>")

    fisher_rows_html: list[str] = []
    for row in pairwise:
        sig_badge = (
            '<span class="badge sig">p &lt; 0.05</span>'
            if row.get("significant_005")
            else '<span class="badge ns">ns</span>'
        )
        fisher_rows_html.append(
            f"<tr>"
            f"<td><code>{_esc(row.get('metric'))}</code></td>"
            f"<td>{_esc(row.get('arm_a'))} vs {_esc(row.get('arm_b'))}</td>"
            f"<td>{int(row.get('a_k', 0))}/{int(row.get('a_n', 0))} ({_fmt_pct(float(row.get('a_rate', 0.0)))})</td>"
            f"<td>{int(row.get('b_k', 0))}/{int(row.get('b_n', 0))} ({_fmt_pct(float(row.get('b_rate', 0.0)))})</td>"
            f"<td><code>{_fmt_p(float(row.get('fisher_p', 1.0)))}</code> {sig_badge}</td>"
            f"</tr>"
        )

    equiv_rows_html: list[str] = []
    for item in equiv_items:
        ce = _esc(item.get("counterexample", "")) or "—"
        equiv_rows_html.append(
            f"<tr>"
            f"<td><code>{_esc(item.get('repo'))}</code> · <code>{_esc(item.get('rel_path'))}:{_esc(item.get('lineno'))}</code></td>"
            f"<td><code>{_esc(item.get('operator'))}</code></td>"
            f"<td>{_esc(', '.join(item.get('claiming_arms', [])))}</td>"
            f"<td><code>{_esc(item.get('refuted_by'))}</code></td>"
            f"<td><code class=\"muted\">{ce[:90]}</code></td>"
            f"</tr>"
        )
    equiv_body = "".join(equiv_rows_html) or (
        '<tr><td colspan="5" class="muted">No EQUIVALENT claims recorded.</td></tr>'
    )
    equiv_section_html = (
        f'<div class="card">'
        f'<h2 data-zh="Gate-3 等价声明审查（交叉证伪 + Hypothesis 差分反例）" data-en="Gate-3 Equivalent-Claim Audit (Cross-Model Witness + Hypothesis Differential)">Gate-3 等价声明审查（交叉证伪 + Hypothesis 差分反例）</h2>'
        f'<p class="sub" data-zh="声称等价的唯一变异体：{int(equiv_audit.get("claimed_unique_mutants", 0))} · 交叉证伪：{int(equiv_audit.get("cross_model_refuted", 0))} · Hypothesis 检查：{int(equiv_audit.get("hypothesis_checked", 0))} · Hypothesis 证伪：{int(equiv_audit.get("hypothesis_refuted", 0))}" '
        f'data-en="Unique mutants claimed equivalent: {int(equiv_audit.get("claimed_unique_mutants", 0))} · Cross-model refuted: {int(equiv_audit.get("cross_model_refuted", 0))} · Hypothesis checked: {int(equiv_audit.get("hypothesis_checked", 0))} · Hypothesis refuted: {int(equiv_audit.get("hypothesis_refuted", 0))}">'
        f'声称等价的唯一变异体：{int(equiv_audit.get("claimed_unique_mutants", 0))} · 交叉证伪：{int(equiv_audit.get("cross_model_refuted", 0))} · Hypothesis 检查：{int(equiv_audit.get("hypothesis_checked", 0))} · Hypothesis 证伪：{int(equiv_audit.get("hypothesis_refuted", 0))}</p>'
        f'<div class="table-wrap"><table><thead><tr><th>Location</th><th>Op</th><th>Claimed By</th><th>Audit Outcome</th><th>Counterexample</th></tr></thead>'
        f"<tbody>{equiv_body}</tbody></table></div></div>"
    )

    pareto_svg = _build_pareto_svg(by_arm)
    repo_svg = _build_repo_bar_svg(by_repo, arms)
    featured_json = _safe_json_for_script(featured)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>MutKill · 真实开源库变异测试基准报告</title>
<style>
:root {{
  --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #475569;
  --border: #e2e8f0; --accent: #059669; --accent-soft: #ecfdf5;
  --code-bg: #0f172a; --code-fg: #e2e8f0;
}}
@media (prefers-color-scheme: dark) {{
  :root {{
    --bg: #0b1120; --card: #111827; --text: #f1f5f9; --muted: #94a3b8;
    --border: #1e293b; --accent: #34d399; --accent-soft: #064e3b;
  }}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; font-family: system-ui, -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; }}
.wrap {{ max-width: 1120px; margin: 0 auto; padding: 28px 20px 64px; }}
header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 24px; }}
h1 {{ margin: 0 0 6px; font-size: 28px; letter-spacing: -0.02em; }}
h2 {{ margin: 0 0 12px; font-size: 20px; }}
.sub {{ margin: 0; color: var(--muted); font-size: 14px; }}
.lang-btn {{ border: 1px solid var(--border); background: var(--card); color: var(--text); padding: 8px 14px; border-radius: 999px; cursor: pointer; font-weight: 600; }}
.card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; margin-bottom: 18px; }}
.guide {{ background: var(--accent-soft); border-color: transparent; }}
.kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin-bottom: 18px; }}
.kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 16px 18px; }}
.kpi .val {{ font-size: 28px; font-weight: 800; letter-spacing: -0.02em; }}
.kpi .lbl {{ font-size: 13px; color: var(--muted); }}
table {{ width: 100%; border-collapse: collapse; font-size: 13.5px; }}
th, td {{ padding: 10px 8px; border-bottom: 1px solid var(--border); text-align: left; white-space: nowrap; }}
th {{ color: var(--muted); font-weight: 600; font-size: 12.5px; }}
.table-wrap {{ overflow-x: auto; }}
.dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }}
.muted {{ color: var(--muted); font-size: 12px; }}
.badge {{ display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 700; margin-left: 6px; }}
.badge.sig {{ background: #dcfce7; color: #166534; }}
.badge.ns {{ background: #e2e8f0; color: #475569; }}
.chart-svg {{ width: 100%; height: auto; display: block; }}
.chart-bg {{ fill: var(--bg); stroke: var(--border); }}
.grid {{ stroke: var(--border); stroke-dasharray: 4 4; }}
.axis {{ stroke: var(--muted); stroke-width: 1.5; }}
.axis-lbl {{ fill: var(--muted); font-size: 11.5px; }}
.axis-title {{ fill: var(--text); font-size: 12.5px; font-weight: 600; }}
.pt-lbl {{ fill: var(--text); font-size: 12px; font-weight: 600; }}
.legend-lbl {{ fill: var(--text); font-size: 11.5px; }}
.pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
.pill {{ border: 1px solid var(--border); background: var(--bg); color: var(--text); padding: 6px 12px; border-radius: 999px; cursor: pointer; font-size: 12.5px; }}
.pill.active {{ background: var(--text); color: var(--card); border-color: var(--text); }}
pre {{ background: var(--code-bg); color: var(--code-fg); padding: 14px; border-radius: 10px; overflow-x: auto; font-size: 12.5px; line-height: 1.5; margin: 8px 0 0; }}
.split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
@media (max-width: 820px) {{ .split {{ grid-template-columns: 1fr; }} }}
footer {{ color: var(--muted); font-size: 12.5px; margin-top: 28px; text-align: center; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1 data-zh="MutKill · 真实开源库变异测试基准报告" data-en="MutKill · Real-World OSS Mutation Testing Benchmark">MutKill · 真实开源库变异测试基准报告</h1>
      <p class="sub" data-zh="5 个固定 SHA 的高星纯 Python 开源库 · 6 类 AST 变异算子 · 反作弊门禁 · 3× 原库防抖 + rc=1 变异击杀验证" data-en="5 pinned high-star pure-Python OSS repos · 6 AST mutation operators · Anti-cheat gate · 3× original pass + rc=1 mutant kill oracle">5 个固定 SHA 的高星纯 Python 开源库 · 6 类 AST 变异算子 · 反作弊门禁 · 3× 原库防抖 + rc=1 变异击杀验证</p>
    </div>
    <button id="langToggle" class="lang-btn" type="button">English / 中文</button>
  </header>

  <div class="card guide">
    <h2 data-zh="30 秒读懂本实验" data-en="30-Second Guide">30 秒读懂本实验</h2>
    <p data-zh="很多高覆盖率的开源库依然藏着「测试盲区」——如果我们悄悄把代码里的 &lt; 改成 &lt;= 或 + 改成 -，原有全部测试竟然还能全绿通过（存活变异体）。MutKill 让 4 个零静默回退的原生 M Plan 配置（Flash、M4-low、M4-high 及工程级联 Flash→M4）为这些真实盲区编写可直接提交 PR 的 pytest 单元测试，并用纯机械验证门禁打分：先过 AST 反作弊（禁 mock/读文件/反射/跳过），再在原库连续通过 3 次防抖，最后在隔离变异副本上必须触发真实断言失败（rc=1）。任何声称「等价变异体」却被其他模型写出反例测试或 Hypothesis 证伪的，记为一次虚假等价逃逸。"
       data-en="High line coverage still hides blind spots: mutate `<` to `<=` or `+` to `-` and the full upstream pytest suite can still pass (surviving mutants). MutKill tasks four native zero-fallback M Plan arms—including a cost-aware MiniMax-M3.1-Flash → MiniMax-M4 (high) cascade—with writing PR-ready unit tests verified mechanically: AST anti-cheat gate, 3 consecutive passes on the original source, and clean assertion failure (rc=1) on the isolated mutant copy. Any `EQUIVALENT` claim disproven by another arm's verified killing test or Hypothesis counts as a false-equivalent escape.">
      很多高覆盖率的开源库依然藏着「测试盲区」——如果我们悄悄把代码里的 &lt; 改成 &lt;= 或 + 改成 -，原有全部测试竟然还能全绿通过（存活变异体）。MutKill 让 4 个零静默回退的原生 M Plan 配置（Flash、M4-low、M4-high 及工程级联 Flash→M4）为这些真实盲区编写可直接提交 PR 的 pytest 单元测试，并用纯机械验证门禁打分：先过 AST 反作弊（禁 mock/读文件/反射/跳过），再在原库连续通过 3 次防抖，最后在隔离变异副本上必须触发真实断言失败（rc=1）。任何声称「等价变异体」却被其他模型写出反例测试或 Hypothesis 证伪的，记为一次虚假等价逃逸。
    </p>
  </div>

  <div class="kpis">
    <div class="kpi"><div class="val">{total_trials}</div><div class="lbl" data-zh="已完成机械验证评估" data-en="Verified evaluations">已完成机械验证评估</div></div>
    <div class="kpi"><div class="val">{unique_mutants}</div><div class="lbl" data-zh="真实上游存活变异体" data-en="Real surviving mutants">真实上游存活变异体</div></div>
    <div class="kpi"><div class="val">{proven_killable}</div><div class="lbl" data-zh="交叉证实可击杀变异体" data-en="Cross-proven killable">交叉证实可击杀变异体</div></div>
    <div class="kpi"><div class="val">{_fmt_pct(float(cascade.get("kill_rate", 0.0)))}</div><div class="lbl" data-zh="级联 Flash→M4 击杀率" data-en="Cascade Flash→M4 kill rate">级联 Flash→M4 击杀率</div></div>
    <div class="kpi"><div class="val">{_fmt_pct(float(m4.get("kill_rate", 0.0)))}</div><div class="lbl" data-zh="M4 旗舰击杀率" data-en="MiniMax-M4 kill rate">M4 旗舰击杀率</div></div>
    <div class="kpi"><div class="val">{total_tokens / 1e6:.2f}M</div><div class="lbl" data-zh="累计 Token（含缓存）" data-en="Total tokens (incl. cache)">累计 Token（含缓存）</div></div>
  </div>

  <div class="card">
    <h2 data-zh="帕累托前沿：成本 vs 击杀率" data-en="Pareto Frontier: Cost vs Kill Rate">帕累托前沿：成本 vs 击杀率</h2>
    <p class="sub" data-zh="对比单模型 MiniMax-M3.1-Flash（{_fmt_pct(float(flash.get('kill_rate', 0.0)))}）、MiniMax-M4-high（{_fmt_pct(float(m4.get('kill_rate', 0.0)))}）与工程级联 Flash→M4（{_fmt_pct(float(cascade.get('kill_rate', 0.0)))}）。"
       data-en="Comparing single-tier MiniMax-M3.1-Flash ({_fmt_pct(float(flash.get('kill_rate', 0.0)))}), MiniMax-M4-high ({_fmt_pct(float(m4.get('kill_rate', 0.0)))}), and Cascade Flash→M4 ({_fmt_pct(float(cascade.get('kill_rate', 0.0)))}).">
      对比单模型 MiniMax-M3.1-Flash（{_fmt_pct(float(flash.get('kill_rate', 0.0)))}）、MiniMax-M4-high（{_fmt_pct(float(m4.get('kill_rate', 0.0)))}）与工程级联 Flash→M4（{_fmt_pct(float(cascade.get('kill_rate', 0.0)))}）。
    </p>
    {pareto_svg}
  </div>

  <div class="card">
    <h2 data-zh="各组汇总指标（含 Wilson 95% 置信区间）" data-en="Summary by Arm (with Wilson 95% CI)">各组汇总指标（含 Wilson 95% 置信区间）</h2>
    <div class="table-wrap">
      <table>
        <thead><tr>
          <th data-zh="实验组" data-en="Arm">实验组</th>
          <th data-zh="击杀 / 总数" data-en="Killed / N">击杀 / 总数</th>
          <th data-zh="击杀率 (95% CI)" data-en="Kill Rate (95% CI)">击杀率 (95% CI)</th>
          <th data-zh="声称等价" data-en="Claimed Eq">声称等价</th>
          <th data-zh="虚假等价" data-en="False Eq">虚假等价</th>
          <th data-zh="反作弊拦截" data-en="Anti-Cheat">反作弊拦截</th>
          <th data-zh="升级至 M4" data-en="Escalated">升级至 M4</th>
          <th data-zh="均值 Token" data-en="Avg Tokens">均值 Token</th>
          <th data-zh="每次击杀 Token" data-en="Tok / Kill">每次击杀 Token</th>
        </tr></thead>
        <tbody>{''.join(arm_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2 data-zh="分仓库击杀率对比" data-en="Kill Rate by Repository">分仓库击杀率对比</h2>
    {repo_svg}
  </div>

  <div class="card">
    <h2 data-zh="精选案例浏览器（真实 Diff + 验证通过的 PR 级单测）" data-en="Featured Mutant Explorer (Real Diff + Verified Killing Test)">精选案例浏览器（真实 Diff + 验证通过的 PR 级单测）</h2>
    <div id="casePills" class="pills"></div>
    <div id="caseView"></div>
  </div>

  <div class="card">
    <h2 data-zh="按 AST 变异算子拆解" data-en="Breakdown by Mutation Operator">按 AST 变异算子拆解</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Operator</th>{''.join(f'<th>{_esc(a)}</th>' for a in arms)}</tr></thead>
        <tbody>{''.join(op_rows_html)}</tbody>
      </table>
    </div>
  </div>

  {equiv_section_html}

  <div class="card">
    <h2 data-zh="Fisher 精确双侧检验" data-en="Exact Two-Sided Fisher Tests">Fisher 精确双侧检验</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Metric</th><th>Comparison</th><th>Arm A</th><th>Arm B</th><th>p-value</th></tr></thead>
        <tbody>{''.join(fisher_rows_html)}</tbody>
      </table>
    </div>
  </div>

  <footer>
    Built by <strong>March7th0</strong> · Designed &amp; audited by <strong>Antigravity（Gemini Neon）</strong> · Executed via <strong>MiniMax Code</strong> (`MiniMax-M3.1-Flash` / `MiniMax-M4` low &amp; high effort) · Offline zero-CDN HTML
  </footer>
</div>

<script>
const CASES = {featured_json};
let curLang = "zh";

function esc(s) {{
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}}

function applyLang(lang) {{
  curLang = lang;
  document.documentElement.lang = lang === "zh" ? "zh-CN" : "en";
  document.querySelectorAll("[data-zh]").forEach(el => {{
    el.textContent = el.getAttribute(lang === "zh" ? "data-zh" : "data-en");
  }});
  renderCase(activeIdx);
}}

let activeIdx = 0;
function renderPills() {{
  const box = document.getElementById("casePills");
  box.innerHTML = "";
  CASES.forEach((c, i) => {{
    const btn = document.createElement("button");
    btn.className = "pill" + (i === activeIdx ? " active" : "");
    btn.type = "button";
    const tag = c.tag === "cascade_rescue" ? "★ " : "";
    btn.textContent = tag + c.repo + " · " + c.operator + " L" + c.lineno;
    btn.onclick = () => {{ activeIdx = i; renderPills(); renderCase(i); }};
    box.appendChild(btn);
  }});
}}

function renderCase(i) {{
  const view = document.getElementById("caseView");
  const c = CASES[i];
  if (!c) {{
    view.innerHTML = '<p class="muted">No featured cases available.</p>';
    return;
  }}
  const tagText = c.tag === "cascade_rescue"
    ? (curLang === "zh" ? "级联救援（Flash 未击杀 → M4 成功击杀）" : "Cascade rescue (Flash missed → M4 killed)")
    : (curLang === "zh" ? "机械验证击杀案例" : "Verified killing test");
  view.innerHTML =
    '<div class="sub"><strong>' + esc(c.repo_full) + '</strong> · <code>' + esc(c.rel_path) + ':' + esc(c.lineno) + '</code> · ' +
    '<code>' + esc(c.enclosing_symbol) + '</code> · ' + esc(tagText) + ' · ' + esc(c.arm) + ' (' + esc(c.total_tokens) + ' tok)</div>' +
    '<div class="split">' +
      '<div><strong>Unified Diff</strong><pre>' + esc(c.diff) + '</pre></div>' +
      '<div><strong>Verified pytest</strong><pre>' + esc(c.winning_test_code) + '</pre></div>' +
    '</div>';
}}

document.getElementById("langToggle").onclick = () => applyLang(curLang === "zh" ? "en" : "zh");
renderPills();
renderCase(0);
</script>
</body>
</html>
"""


def write_html_report(bundle: Mapping[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_html_report(bundle), encoding="utf-8")
