from __future__ import annotations

import sys
from pathlib import Path

from portfolio_hub import runall
from portfolio_hub.cli import main
from portfolio_hub.projects import BY_NAME, PROJECTS

# 가짜 프로젝트 CLI. mode 에 따라 정상 종료, 실패, --json 미지원, 멈춤, JSON 안 씀을 흉내 낸다.
FAKE_MAIN = '''
import argparse, json, os, sys, time
MODE = {mode!r}
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("report")
r.add_argument("--demo", action="store_true")
r.add_argument("--portfolio", "--config", dest="portfolio")
r.add_argument("--out", "--out-dir", dest="out", default="out")
if MODE != "nojson":
    r.add_argument("--json")
a = p.parse_args()
if MODE == "fail":
    print("일부러 실패", file=sys.stderr); sys.exit(3)
if MODE == "hang":
    time.sleep(30)
if MODE == "silent":
    sys.exit(0)
with open(a.json, "w", encoding="utf-8") as f:
    json.dump({{"schema": 1, "project": {name!r}, "as_of": "2026-11-30",
               "data_source": "synthetic" if a.demo else "yahoo",
               "headline": [{name!r} + " 요약"],
               "signals": {{"cwd": os.path.basename(os.getcwd()), "pythonpath": os.environ.get("PYTHONPATH", ""),
                           "portfolio": a.portfolio, "out": a.out}},
               "weights": {{}}, "warnings": []}}, f, ensure_ascii=False)
'''


def make_projects(root: Path, modes: dict[str, str]) -> Path:
    for spec in PROJECTS:
        pkg = root / spec.name / "src" / spec.package
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "__main__.py").write_text(
            FAKE_MAIN.format(mode=modes.get(spec.name, "ok"), name=spec.name), encoding="utf-8")
    return root


def test_build_command(tmp_path: Path):
    spec = BY_NAME["macro-regime-taa"]
    d = tmp_path / spec.name
    d.mkdir()
    cmd = runall.build_command(spec, d, tmp_path / "j.json", demo=True)
    assert cmd == [sys.executable, "-m", "macro_regime_taa", "report", "--demo", "--json", str(tmp_path / "j.json")]
    assert "--config" not in runall.build_command(spec, d, tmp_path / "j.json", demo=False)
    (d / "portfolio.local.yaml").write_text("x: 1\n", encoding="utf-8")
    cmd = runall.build_command(spec, d, tmp_path / "j.json", demo=False, report_dir=tmp_path / "r")
    assert cmd[4:8] == ["--config", str(d / "portfolio.local.yaml"), "--out-dir", str(tmp_path / "r")]
    assert "--config" not in runall.build_command(spec, d, tmp_path / "j.json", demo=True)   # demo 는 예시 보유로


def test_run_all_one_failure_does_not_stop_others(tmp_path: Path, monkeypatch, capsys):
    root = make_projects(tmp_path / "projects", {
        "risk-attribution": "fail", "vol-target": "nojson", "rates-barbell": "hang", "tail-risk-allocation": "silent"})
    hub = root / "portfolio-hub"
    hub.mkdir()
    # 실패한 프로젝트에 예전 JSON 이 남아 있어도 새 결과처럼 쓰면 안 된다.
    stale = root / "risk-attribution" / "out" / "latest.json"
    stale.parent.mkdir()
    stale.write_text('{"schema": 1, "project": "risk-attribution", "as_of": "2026-11-30", "headline": ["예전 결과"]}',
                     encoding="utf-8")
    monkeypatch.chdir(hub)
    assert main(["run-all", "--demo", "--timeout", "3"]) == 1
    out = capsys.readouterr().out
    assert "[macro-regime-taa] 성공 (종료 코드 0" in out
    assert "[risk-attribution] 실패 (종료 코드 3" in out
    assert "[vol-target] 실패 (종료 코드 2" in out and "--json 을 아직 지원하지 않는" in out
    assert "[rates-barbell] 실패 (종료 코드 -" in out and "3초 안에 끝나지 않아" in out
    assert "[tail-risk-allocation] 실패 (종료 코드 0" in out and "JSON 을 새로 쓰지 않았다" in out
    md = (hub / "out" / "brief_2026-11-30.md").read_text(encoding="utf-8")
    assert "[거시 국면·전술배분] macro-regime-taa 요약" in md
    assert "예전 결과" not in md and md.count("결과 없음") == 4
    assert "결과 없음: 실행 실패, 종료 코드 3" in md
    assert "합성 데이터로 계산했다" in md                      # --demo 가 넘어갔다
    assert (hub / "out" / "brief_2026-11-30.html").is_file()


def test_run_all_success_isolated_env_and_local_portfolio(tmp_path: Path, monkeypatch, capsys):
    root = make_projects(tmp_path / "projects", {})
    hub = root / "portfolio-hub"
    hub.mkdir()
    (root / "vol-target" / "portfolio.local.yaml").write_text("holdings: []\n", encoding="utf-8")
    monkeypatch.chdir(hub)
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    assert main(["run-all", "--json-dir", "out/runs", "--report-dir", "out/reports"]) == 0
    assert sorted(p.name for p in (hub / "out" / "runs").iterdir()) == sorted(f"{s.name}.json" for s in PROJECTS)
    md = (hub / "out" / "brief_2026-11-30.md").read_text(encoding="utf-8")
    assert md.count("결과 없음") == 0 and "합성 데이터로 계산했다" not in md
    assert "- cwd: vol-target" in md and "- cwd: rates-barbell" in md            # 각자 자기 폴더에서 돈다
    assert f"- pythonpath: {root / 'vol-target' / 'src'}" in md                  # 형제 src 만 보인다
    assert f"- portfolio: {root / 'vol-target' / 'portfolio.local.yaml'}" in md  # 있으면 넘긴다
    assert f"- out: {hub / 'out' / 'reports' / 'vol-target'}" in md
    assert not any((root / s.name / "out").exists() for s in PROJECTS)


def test_missing_project_folder(tmp_path: Path):
    spec = PROJECTS[0]
    r = runall.run_project(spec, tmp_path, tmp_path / "j.json", demo=True, timeout=5)
    assert not r.ok and r.exit_code is None and "폴더가 없다" in r.reason
