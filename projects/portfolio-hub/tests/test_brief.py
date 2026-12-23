from __future__ import annotations

import re
from datetime import date
from pathlib import Path

from conftest import project_json, write_json
from portfolio_hub import brief as B
from portfolio_hub.cli import main
from portfolio_hub.projects import PROJECTS

TODAY = date(2026, 12, 24)


def _paths(root: Path) -> dict[str, Path]:
    return {s.name: root / s.name / "out" / "latest.json" for s in PROJECTS}


def _write_all(root: Path, **per_project) -> dict[str, Path]:
    paths = _paths(root)
    for s in PROJECTS:
        write_json(paths[s.name], project_json(s.name, **per_project.get(s.name.replace("-", "_"), {})))
    return paths


def _brief(root: Path, paths=None):
    return B.write_brief(PROJECTS, paths or _paths(root), root / "hub_out", today=TODAY)


def test_full_brief(tmp_path: Path):
    paths = _write_all(
        tmp_path,
        macro_regime_taa={"weights": {"SPY": 0.25, "IEF": 0.35, "BIL": 0.40}, "headline": ["a", "b", "c", "d"]},
        vol_target={"weights": {"SPY": 0.5, "TLT": 0.3}},
    )
    brief, md_path, html_path = _brief(tmp_path, paths)
    assert md_path.name == "brief_2026-11-30.md" and html_path.name == "brief_2026-11-30.html"
    md = md_path.read_text(encoding="utf-8")
    assert B.DISCLAIMER in md and "투자 권유가 아니라 계산 결과다." in md

    glance = md.split("## 이번 달 한눈에")[1].split("##")[0]
    lines = [l for l in glance.splitlines() if l.startswith("- ")]
    assert len(lines) == 7 and len(brief.glance) == 7
    assert lines[0] == "- [거시 국면·전술배분] a" and lines[4].startswith("- [꼬리위험 배분]")

    for s in PROJECTS:
        assert f"## {s.title} ({s.name})" in md
    assert "- 확률 · 성장: 0.62" in md and "- 국면: goldilocks" in md
    assert "| 자산 | 거시 국면·전술배분 | 변동성 타게팅 |" in md
    assert "| SPY | 25.0% | 50.0% |" in md and "| TLT | – | 30.0% |" in md and "| 합 | 100.0% | 80.0% |" in md
    assert md.index("## 경고 모음") > md.index("## 제안 비중 비교") > md.index("## 꼬리위험 배분")
    assert md.count(" 경고\n") == 5 and "- [위험 분해] risk-attribution 경고" in md
    assert "기준일이 같고 합성 데이터가 없다" in md


def test_freshness_flags(tmp_path: Path):
    paths = _write_all(
        tmp_path,
        risk_attribution={"as_of": "2026-10-31"},
        vol_target={"data_source": "synthetic"},
        rates_barbell={"data_source": None},
    )
    brief, md_path, _ = _brief(tmp_path, paths)
    assert brief.as_of == "2026-11-30"
    md = md_path.read_text(encoding="utf-8")
    assert "위험 분해: 기준일이 2026-10-31 로 다르다" in md
    assert "변동성 타게팅: 합성 데이터로 계산했다. 실제 시장 숫자가 아니다" in md
    assert "금리·바벨: 데이터 출처 표기가 없다" in md
    assert "| 변동성 타게팅 | 2026-11-30 | 합성(synthetic) |" in md
    assert "확인할 것 3건" in md


def test_missing_and_malformed_inputs_degrade(tmp_path: Path):
    paths = _paths(tmp_path)
    write_json(paths["macro-regime-taa"], project_json("macro-regime-taa"))
    paths["risk-attribution"].parent.mkdir(parents=True)
    paths["risk-attribution"].write_text("{not json", encoding="utf-8")
    write_json(paths["vol-target"], ["a", "list"])
    write_json(paths["rates-barbell"], {                      # 선택 항목이 빠지고 형식이 어긋난 JSON
        "schema": 2, "project": "someone-else", "as_of": "../../etc", "headline": "한 줄짜리 문자열",
        "signals": ["목록"], "weights": {"A": "많이", "B": 0.5, "C": float("nan")}, "warnings": {"x": 1},
    })
    # tail-risk-allocation: 파일 없음
    brief, md_path, html_path = _brief(tmp_path, paths)
    md = md_path.read_text(encoding="utf-8")
    assert md_path.name == "brief_2026-11-30.md"
    assert "## 위험 분해 (risk-attribution)\n\n결과 없음: 결과 파일을 읽지 못했다 (JSONDecodeError)" in md
    assert "결과 없음: 결과 파일 최상위가 객체가 아니다" in md
    assert "결과 없음: 결과 파일이 없다" in md
    assert "- 한 줄짜리 문자열" in md and "| B | 50.0% |" in md and "| A |" not in md and "| C |" not in md
    for needle in ("schema 가 2 다", "as_of 가 없거나", "signals 형식이", "weights 에 숫자가 아닌 값 2개", "warnings 형식이",
                   "project 값이 'someone-else'"):
        assert needle in md, needle
    assert [r.ok for r in brief.results] == [True, False, False, True, False]
    assert "결과 없음" in html_path.read_text(encoding="utf-8")


def test_nothing_readable_still_writes(tmp_path: Path):
    brief, md_path, html_path = _brief(tmp_path)
    assert md_path.name == "brief_2026-12-24.md" and not brief.as_of_known
    md = md_path.read_text(encoding="utf-8")
    assert "읽을 수 있는 프로젝트 결과가 없다" in md and B.DISCLAIMER in md and md.count("결과 없음") == 5


def test_run_failure_hides_stale_json(tmp_path: Path):
    paths = _write_all(tmp_path)
    results = [B.load_project(s, paths[s.name]) for s in PROJECTS]
    brief = B.build_brief(results, today=TODAY, run_failures={"vol-target": "실행 실패, 종료 코드 2"})
    md = B.render_markdown(brief)
    assert "## 변동성 타게팅 (vol-target)\n\n결과 없음: 실행 실패, 종료 코드 2" in md
    assert "vol-target 첫 줄" not in md and "vol-target 경고" not in md


def test_signals_are_capped_and_long_text_clipped(tmp_path: Path):
    paths = _write_all(tmp_path, vol_target={"signals": {f"k{i}": i for i in range(40)}, "headline": ["가" * 1000]})
    brief, md_path, _ = _brief(tmp_path, paths)
    md = md_path.read_text(encoding="utf-8")
    assert "그 밖에 26개는 리포트에 있다" in md
    assert max(len(g) for g in brief.glance) < 330


def test_html_is_self_contained_and_escaped(tmp_path: Path):
    paths = _write_all(
        tmp_path,
        macro_regime_taa={"weights": {"SPY": 0.6, "<b>x</b>": 0.4}, "headline": ['<script>alert("x")</script>']},
        vol_target={"data_source": "synthetic", "warnings": ["a | b & <c>"]},
    )
    _, md_path, html_path = _brief(tmp_path, paths)
    page = html_path.read_text(encoding="utf-8")
    assert page.startswith("<!DOCTYPE html>") and '<html lang="ko">' in page
    assert 'name="viewport" content="width=device-width, initial-scale=1"' in page
    assert "prefers-color-scheme:dark" in page and "color-scheme:light dark" in page
    assert "overflow-x:auto" in page and "max-width:640px" in page
    # 바깥으로 나가는 요청이 없어야 한다: 주소, 외부 자원 태그, 스크립트가 없다.
    assert not re.search(r"https?:|//|@import|url\(", page)
    assert not re.search(r"<(script|link|img|iframe|a|object|embed|video|audio|source|form)\b", page, re.I)
    assert "&lt;script&gt;" in page and "&lt;b&gt;x&lt;/b&gt;" in page and "a | b &amp; &lt;c&gt;" in page
    assert B.DISCLAIMER in page and "이번 달 한눈에" in page and "제안 비중 비교" in page and "경고 모음" in page
    assert page.count("<section>") == page.count("</section>") == 9
    assert "a \\| b & <c>" in md_path.read_text(encoding="utf-8")


def test_cli_brief_default_and_custom_paths(tmp_path: Path, monkeypatch, capsys):
    hub = tmp_path / "portfolio-hub"
    hub.mkdir()
    _write_all(tmp_path)
    custom = write_json(tmp_path / "elsewhere.json", project_json("vol-target", headline=["다른 경로에서 읽음"]))
    monkeypatch.chdir(hub)
    assert main(["brief", "--json", f"vol-target={custom}"]) == 0
    out = capsys.readouterr().out
    assert "[변동성 타게팅] 다른 경로에서 읽음" in out and "투자 권유가 아니라 계산 결과다." in out
    assert (hub / "out" / "brief_2026-11-30.md").is_file() and (hub / "out" / "brief_2026-11-30.html").is_file()
    assert main(["brief", "--json", "nope=x.json"]) == 2
