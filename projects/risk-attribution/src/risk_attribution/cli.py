"""CLI: python -m risk_attribution report [--demo] [--portfolio path]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import run_analysis
from .config import load_portfolio, parse_portfolio
from .report import render_terminal, write_markdown

DEFAULT_PORTFOLIO = "portfolio.local.yaml"
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "portfolio.example.yaml"

# Used by --demo when the examples/ folder is not next to the package (e.g. wheel install).
FALLBACK_DEMO = {
    "benchmark": {"ticker": "069500.KS", "name": "KODEX 200"},
    "holdings": [
        {"ticker": "DEMO_A", "weight": 0.30}, {"ticker": "DEMO_B", "weight": 0.25},
        {"ticker": "DEMO_C", "weight": 0.20}, {"ticker": "DEMO_D", "weight": 0.15},
        {"ticker": "DEMO_E", "weight": 0.10},
    ],
    "stress": {
        "windows": [{"name": "표본 내 벤치마크 최악 20일", "kind": "worst_benchmark_window", "days": 20}],
        "factor_shocks": [{"name": "시장 -20%", "shocks": {"MKT": -0.20}}],
    },
}


def _demo_config():
    cfg = load_portfolio(EXAMPLE) if EXAMPLE.exists() else parse_portfolio(FALLBACK_DEMO)
    cfg.data.source = "synthetic"      # no network; seeded
    cfg.data.start, cfg.data.end = "2019-01-02", None   # covers the synthetic stress episode of early 2020
    if cfg.factors.source != "proxy" or not cfg.factors.proxies:
        cfg.factors.source = "synthetic"
    return cfg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="risk_attribution", description="포트폴리오 위험 귀속 리포트")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="터미널 요약과 out/ 아래 마크다운 리포트를 만든다")
    rep.add_argument("--demo", action="store_true", help="예시 포트폴리오 + 합성 데이터로 실행 (네트워크 불필요)")
    rep.add_argument("--portfolio", "--config", dest="portfolio", default=None,
                     help=f"포트폴리오 YAML 경로 (기본: ./{DEFAULT_PORTFOLIO})")
    rep.add_argument("--out", default="out", help="리포트 출력 폴더 (기본: out)")
    args = parser.parse_args(argv)

    if args.demo:
        cfg = _demo_config()
    else:
        path = Path(args.portfolio or DEFAULT_PORTFOLIO)
        if not path.exists():
            print(f"포트폴리오 파일이 없습니다: {path}\n"
                  f"examples/portfolio.example.yaml 을 {DEFAULT_PORTFOLIO} 로 복사해 고치거나 --demo 로 실행하세요.",
                  file=sys.stderr)
            return 2
        cfg = load_portfolio(path)
    try:
        analysis = run_analysis(cfg)
    except (ValueError, RuntimeError, ImportError) as err:
        print(f"실행 실패: {err}", file=sys.stderr)
        return 1
    print(render_terminal(analysis))
    path = write_markdown(analysis, args.out)
    print(f"\n마크다운 리포트: {path}")
    return 0
