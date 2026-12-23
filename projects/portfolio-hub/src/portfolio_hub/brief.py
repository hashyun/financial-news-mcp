"""다섯 프로젝트의 --json 출력 → 휴대폰에서 읽는 한 장짜리 브리프 (마크다운 + 단일 HTML).

프로젝트 코드를 import 하지 않는다. CONVENTIONS.md 의 JSON 형식만 읽고, 빠진 선택 항목은 넘어간다.
파일이 없거나 깨져 있어도 멈추지 않고 그 프로젝트 자리에 사유를 적는다.
"""
from __future__ import annotations

import html
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from .projects import ProjectSpec

DISCLAIMER = "투자 권유가 아니라 계산 결과다."
MAX_GLANCE = 7
MAX_SIGNAL_LINES = 14
MAX_TEXT = 300
KNOWN_SCHEMA = 1
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


@dataclass
class ProjectResult:
    spec: ProjectSpec
    path: str
    ok: bool = False
    problem: str | None = None            # 못 읽은 사유 (ok=False)
    notes: list[str] = field(default_factory=list)   # 읽긴 했지만 이상한 점
    as_of: str | None = None
    data_source: str | None = None
    headline: list[str] = field(default_factory=list)
    signals: list[tuple[str, str]] = field(default_factory=list)
    signals_more: int = 0
    weights: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    report_path: str | None = None


def _clip(text: Any, limit: int = MAX_TEXT) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _fmt(value: Any) -> str:
    if value is None:
        return "없음"
    if isinstance(value, bool):
        return "예" if value else "아니오"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "계산 불가"
        if value == 0:
            return "0"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        if abs(value) >= 1:
            return f"{value:.2f}"
        return f"{value:.4g}"
    return _clip(value, 120)


def flatten_signals(obj: Any, prefix: str = "") -> list[tuple[str, str]]:
    """중첩된 signals 를 (이름, 값) 줄로 편다. 스칼라 목록은 한 줄로 잇는다."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix} · {key}" if prefix else str(key)
            if isinstance(value, (dict, list)) and value:
                if isinstance(value, list) and all(not isinstance(v, (dict, list)) for v in value):
                    out.append((_clip(name, 80), ", ".join(_fmt(v) for v in value[:8]) + (" …" if len(value) > 8 else "")))
                else:
                    out.extend(flatten_signals(value, name))
            else:
                out.append((_clip(name, 80), _fmt(value if not isinstance(value, (dict, list)) else None)))
    elif isinstance(obj, list):
        for i, value in enumerate(obj, start=1):
            out.extend(flatten_signals(value if isinstance(value, dict) else {str(i): value}, prefix))
    return out


def _str_list(value: Any, what: str, notes: list[str]) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [_clip(value)]
    if isinstance(value, list):
        return [_clip(v) for v in value if v is not None and not isinstance(v, (dict, list))]
    notes.append(f"{what} 형식이 목록이 아니라 건너뜀")
    return []


def load_project(spec: ProjectSpec, path: str | Path) -> ProjectResult:
    """프로젝트 JSON 하나를 읽는다. 어떤 경우에도 예외를 내지 않는다."""
    res = ProjectResult(spec=spec, path=str(path))
    p = Path(path)
    if not p.is_file():
        res.problem = "결과 파일이 없다 (아직 실행하지 않았거나 --json 을 지원하지 않는다)"
        return res
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        res.problem = f"결과 파일을 읽지 못했다 ({type(exc).__name__})"
        return res
    if not isinstance(raw, dict):
        res.problem = "결과 파일 최상위가 객체가 아니다"
        return res
    res.ok = True
    if raw.get("schema") != KNOWN_SCHEMA:
        res.notes.append(f"schema 가 {raw.get('schema')!r} 다 (아는 값 {KNOWN_SCHEMA}). 읽히는 항목만 썼다")
    if raw.get("project") not in (None, spec.name):
        res.notes.append(f"project 값이 {_clip(raw.get('project'), 40)!r} 로 적혀 있다")
    as_of = raw.get("as_of")
    if isinstance(as_of, str) and _DATE.match(as_of[:10]):
        res.as_of = as_of[:10]
    else:
        res.notes.append("as_of 가 없거나 YYYY-MM-DD 가 아니다")
    src = raw.get("data_source")
    res.data_source = _clip(src, 40) if isinstance(src, str) and src else None
    res.headline = _str_list(raw.get("headline"), "headline", res.notes)[:3]
    signals = raw.get("signals")
    if isinstance(signals, dict):
        flat = flatten_signals(signals)
        res.signals, res.signals_more = flat[:MAX_SIGNAL_LINES], max(0, len(flat) - MAX_SIGNAL_LINES)
    elif signals is not None:
        res.notes.append("signals 형식이 객체가 아니라 건너뜀")
    weights = raw.get("weights")
    if isinstance(weights, dict):
        bad = 0
        for key, value in weights.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                res.weights[_clip(key, 40)] = float(value)
            else:
                bad += 1
        if bad:
            res.notes.append(f"weights 에 숫자가 아닌 값 {bad}개는 뺐다")
    elif weights is not None:
        res.notes.append("weights 형식이 객체가 아니라 건너뜀")
    res.warnings = _str_list(raw.get("warnings"), "warnings", res.notes)
    rp = raw.get("report_path")
    res.report_path = _clip(rp, 200) if isinstance(rp, str) and rp else None
    return res


@dataclass
class Brief:
    as_of: str
    as_of_known: bool
    glance: list[str]
    results: list[ProjectResult]
    freshness_flags: list[str]
    weight_assets: list[str]
    weight_projects: list[ProjectResult]
    warnings: list[tuple[str, str]]   # (프로젝트 이름표, 문장)
    generated: str


def build_brief(results: list[ProjectResult], *, today: date | None = None,
                run_failures: dict[str, str] | None = None) -> Brief:
    """읽은 결과를 브리프 구조로 묶는다. run_failures: 이번 실행에서 실패한 프로젝트 → 사유."""
    today = today or date.today()
    # 이번 실행이 실패했으면 남아 있는 예전 JSON 을 새 결과처럼 보여 주지 않는다.
    failures = run_failures or {}
    results = [
        ProjectResult(spec=r.spec, path=r.path, problem=failures[r.spec.name]) if r.spec.name in failures else r
        for r in results
    ]
    ok = [r for r in results if r.ok]
    dates = [r.as_of for r in ok if r.as_of]
    if dates:
        top = max(Counter(dates).values())
        as_of = max(d for d, n in Counter(dates).items() if n == top)
    else:
        as_of = today.isoformat()

    # 한눈에: 프로젝트마다 첫 줄을 먼저, 남는 자리에 둘째 줄을 돌아가며 채운다.
    glance: list[str] = []
    for depth in range(3):
        for r in ok:
            if depth < len(r.headline) and len(glance) < MAX_GLANCE:
                glance.append(f"[{r.spec.title}] {r.headline[depth]}")
    flags: list[str] = []
    for r in results:
        if not r.ok:
            flags.append(f"{r.spec.title}: {r.problem}")
            continue
        if r.as_of and r.as_of != as_of:
            flags.append(f"{r.spec.title}: 기준일이 {r.as_of} 로 다르다 (브리프 기준일 {as_of})")
        if r.data_source is None:
            flags.append(f"{r.spec.title}: 데이터 출처 표기가 없다")
        elif r.data_source.lower() == "synthetic":
            flags.append(f"{r.spec.title}: 합성 데이터로 계산했다. 실제 시장 숫자가 아니다")
        flags.extend(f"{r.spec.title}: {n}" for n in r.notes)

    with_weights = [r for r in ok if r.weights]
    assets: list[str] = []
    for r in with_weights:
        assets.extend(a for a in r.weights if a not in assets)
    warnings = [(r.spec.title, w) for r in ok for w in r.warnings]
    return Brief(as_of=as_of, as_of_known=bool(dates), glance=glance, results=results, freshness_flags=flags,
                 weight_assets=assets, weight_projects=with_weights, warnings=warnings,
                 generated=today.isoformat())


def _pct(value: float | None) -> str:
    return "–" if value is None else f"{value * 100:.1f}%"


def _source_label(r: ProjectResult) -> str:
    if not r.ok:
        return "–"
    if r.data_source is None:
        return "표기 없음"
    return "합성(synthetic)" if r.data_source.lower() == "synthetic" else r.data_source


def _md(text: str) -> str:
    """마크다운 표·강조가 깨지지 않게 최소한만 막는다."""
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(b: Brief) -> str:
    lines = [f"# 월간 브리프 {b.as_of}", "", DISCLAIMER, ""]
    if not b.as_of_known:
        lines += ["읽은 프로젝트 결과가 없어 기준일 대신 작성일을 제목에 썼다.", ""]
    lines += ["## 이번 달 한눈에", ""]
    lines += [f"- {_md(g)}" for g in b.glance] or ["- 읽을 수 있는 프로젝트 결과가 없다."]
    lines.append("")
    if b.freshness_flags:
        lines.append(f"확인할 것 {len(b.freshness_flags)}건은 아래 '자료 기준'에 있다.")
        lines.append("")

    for r in b.results:
        lines += [f"## {r.spec.title} ({r.spec.name})", ""]
        if not r.ok:
            lines += [f"결과 없음: {_md(r.problem or '')}", ""]
            continue
        lines += [f"- {_md(h)}" for h in r.headline] or ["- 요약 줄이 없다."]
        if r.signals:
            lines += ["", "신호", ""]
            lines += [f"- {_md(k)}: {_md(v)}" for k, v in r.signals]
            if r.signals_more:
                lines.append(f"- 그 밖에 {r.signals_more}개는 리포트에 있다.")
        if r.report_path:
            lines += ["", f"리포트: `{r.report_path}`"]
        lines.append("")

    lines += ["## 제안 비중 비교", ""]
    if not b.weight_projects:
        lines += ["비중을 제안한 프로젝트가 없다.", ""]
    else:
        heads = [r.spec.title for r in b.weight_projects]
        lines.append("| 자산 | " + " | ".join(heads) + " |")
        lines.append("|---|" + "---:|" * len(heads))
        for a in b.weight_assets:
            cells = [_pct(r.weights.get(a)) for r in b.weight_projects]
            lines.append(f"| {_md(a)} | " + " | ".join(cells) + " |")
        lines.append("| 합 | " + " | ".join(_pct(sum(r.weights.values())) for r in b.weight_projects) + " |")
        lines += ["", "프로젝트마다 자산 묶음과 목적이 다르다. 같은 줄에 있어도 서로 바꿔 쓸 수 있는 숫자가 아니다.", ""]

    lines += ["## 경고 모음", ""]
    lines += [f"- [{t}] {_md(w)}" for t, w in b.warnings] or ["- 프로젝트가 낸 경고가 없다."]
    lines.append("")

    lines += ["## 자료 기준", "", "| 프로젝트 | 기준일 | 데이터 |", "|---|---|---|"]
    for r in b.results:
        lines.append(f"| {r.spec.title} | {r.as_of or '–'} | {_md(_source_label(r))} |")
    lines.append("")
    lines += [f"- {_md(f)}" for f in b.freshness_flags] or ["- 다섯 프로젝트의 기준일이 같고 합성 데이터가 없다."]
    lines += ["", f"작성일 {b.generated}. {DISCLAIMER}", ""]
    return "\n".join(lines)


_CSS = """
:root{color-scheme:light dark;--bg:#fbfaf7;--fg:#1c1b19;--mut:#6b675f;--line:#dedad1;--card:#fff;--acc:#1f5f5b;--warn:#8a4b00;--warnbg:#fff4df}
@media (prefers-color-scheme:dark){:root{--bg:#141413;--fg:#ecebe6;--mut:#a09c92;--line:#34322e;--card:#1d1c1a;--acc:#7fcdc4;--warn:#f1c27d;--warnbg:#3a2c12}}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Apple SD Gothic Neo","Noto Sans KR","Malgun Gothic",sans-serif;word-break:keep-all;overflow-wrap:anywhere}
main{max-width:640px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:1.45rem;line-height:1.3;margin:0 0 4px}
h2{font-size:1.08rem;margin:0 0 8px;color:var(--acc)}
h3{font-size:.85rem;margin:14px 0 4px;color:var(--mut);font-weight:600}
p{margin:6px 0}
.note{color:var(--mut);font-size:.88rem}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 14px 12px;margin:14px 0}
ul{margin:4px 0;padding-left:1.15em}
li{margin:4px 0}
.glance li{font-size:1.02rem}
.tag{color:var(--mut);font-size:.82rem}
.missing{color:var(--warn)}
.flags{background:var(--warnbg);color:var(--warn);border-radius:8px;padding:8px 10px 8px 1.6em}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left;white-space:normal;position:sticky;left:0;background:var(--card)}
th{color:var(--mut);font-weight:600}
dl{margin:4px 0;display:grid;grid-template-columns:minmax(0,1fr) minmax(0,auto);gap:0 12px}
dt,dd{padding:5px 0;border-bottom:1px solid var(--line);margin:0}
dt{color:var(--mut);font-size:.88rem}
dd{text-align:right;max-width:11em;font-variant-numeric:tabular-nums}
code{font-size:.82rem;color:var(--mut)}
footer{color:var(--mut);font-size:.85rem;margin-top:18px}
""".strip()


def render_html(b: Brief) -> str:
    e = html.escape
    out = [
        "<!DOCTYPE html>", '<html lang="ko">', "<head>", '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>월간 브리프 {e(b.as_of)}</title>", f"<style>{_CSS}</style>", "</head>", "<body>", "<main>",
        f"<h1>월간 브리프 {e(b.as_of)}</h1>", f'<p class="note">{e(DISCLAIMER)}</p>',
    ]
    if not b.as_of_known:
        out.append('<p class="note">읽은 프로젝트 결과가 없어 기준일 대신 작성일을 제목에 썼다.</p>')
    out += ["<section>", "<h2>이번 달 한눈에</h2>", '<ul class="glance">']
    out += [f"<li>{e(g)}</li>" for g in b.glance] or ["<li>읽을 수 있는 프로젝트 결과가 없다.</li>"]
    out.append("</ul>")
    if b.freshness_flags:
        out.append(f'<p class="note">확인할 것 {len(b.freshness_flags)}건은 아래 자료 기준에 있다.</p>')
    out.append("</section>")

    for r in b.results:
        out += ["<section>", f'<h2>{e(r.spec.title)} <span class="tag">{e(r.spec.name)}</span></h2>']
        if not r.ok:
            out += [f'<p class="missing">결과 없음: {e(r.problem or "")}</p>', "</section>"]
            continue
        out.append("<ul>")
        out += [f"<li>{e(h)}</li>" for h in r.headline] or ["<li>요약 줄이 없다.</li>"]
        out.append("</ul>")
        if r.signals:
            out += ["<h3>신호</h3>", "<dl>"]
            out += [f"<dt>{e(k)}</dt><dd>{e(v)}</dd>" for k, v in r.signals]
            out.append("</dl>")
            if r.signals_more:
                out.append(f'<p class="note">그 밖에 {r.signals_more}개는 리포트에 있다.</p>')
        if r.report_path:
            out.append(f'<p class="note">리포트 <code>{e(r.report_path)}</code></p>')
        out.append("</section>")

    out += ["<section>", "<h2>제안 비중 비교</h2>"]
    if not b.weight_projects:
        out.append("<p>비중을 제안한 프로젝트가 없다.</p>")
    else:
        out += ['<div class="scroll">', "<table>", "<thead><tr><th>자산</th>"]
        out += [f"<th>{e(r.spec.title)}</th>" for r in b.weight_projects]
        out.append("</tr></thead><tbody>")
        for a in b.weight_assets:
            cells = "".join(f"<td>{e(_pct(r.weights.get(a)))}</td>" for r in b.weight_projects)
            out.append(f"<tr><td>{e(a)}</td>{cells}</tr>")
        sums = "".join(f"<td>{e(_pct(sum(r.weights.values())))}</td>" for r in b.weight_projects)
        out += [f"<tr><td>합</td>{sums}</tr>", "</tbody></table>", "</div>",
                '<p class="note">프로젝트마다 자산 묶음과 목적이 다르다. 같은 줄에 있어도 서로 바꿔 쓸 수 있는 숫자가 아니다.</p>']
    out.append("</section>")

    out += ["<section>", "<h2>경고 모음</h2>", "<ul>"]
    out += [f'<li><span class="tag">{e(t)}</span> {e(w)}</li>' for t, w in b.warnings] or ["<li>프로젝트가 낸 경고가 없다.</li>"]
    out += ["</ul>", "</section>"]

    out += ["<section>", "<h2>자료 기준</h2>", '<div class="scroll">', "<table>",
            "<thead><tr><th>프로젝트</th><th>기준일</th><th>데이터</th></tr></thead><tbody>"]
    for r in b.results:
        out.append(f"<tr><td>{e(r.spec.title)}</td><td>{e(r.as_of or '–')}</td><td>{e(_source_label(r))}</td></tr>")
    out += ["</tbody></table>", "</div>"]
    if b.freshness_flags:
        out.append('<ul class="flags">')
        out += [f"<li>{e(f)}</li>" for f in b.freshness_flags]
        out.append("</ul>")
    else:
        out.append('<p class="note">다섯 프로젝트의 기준일이 같고 합성 데이터가 없다.</p>')
    out.append("</section>")
    out += [f"<footer>작성일 {e(b.generated)}. {e(DISCLAIMER)}</footer>", "</main>", "</body>", "</html>"]
    return "\n".join(out) + "\n"


def default_json_path(projects_root: str | Path, spec: ProjectSpec) -> Path:
    return Path(projects_root) / spec.name / "out" / "latest.json"


def write_brief(specs: tuple[ProjectSpec, ...], paths: dict[str, Path], out_dir: str | Path, *,
                today: date | None = None, run_failures: dict[str, str] | None = None) -> tuple[Brief, Path, Path]:
    """브리프를 만들어 out_dir 에 .md 와 .html 로 쓴다. (브리프, md 경로, html 경로)."""
    results = [load_project(s, paths[s.name]) for s in specs]
    brief = build_brief(results, today=today, run_failures=run_failures)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md, page = out / f"brief_{brief.as_of}.md", out / f"brief_{brief.as_of}.html"
    md.write_text(render_markdown(brief), encoding="utf-8")
    page.write_text(render_html(brief), encoding="utf-8")
    return brief, md, page
