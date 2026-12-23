"""CLI.

  python -m risk_attribution report [--demo] [--portfolio path] [--out dir] [--json path]
  python -m risk_attribution whatif [--demo] [--portfolio path] --trade "005930.KS:-0.05" [--trade ...] [--json path]
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from .analysis import run_analysis, run_whatif
from .config import PortfolioConfig, load_portfolio, parse_portfolio
from .demo import DEMO_PORTFOLIO, DEMO_TRADES
from .jsonout import report_json, whatif_json, write_json
from .report import render_terminal, render_whatif_terminal, write_markdown, write_whatif_markdown
from .whatif import parse_trade

DEFAULT_PORTFOLIO = "portfolio.local.yaml"


def _demo_config() -> PortfolioConfig:
    """Made-up holdings on seeded synthetic data; no network, no real names."""
    return parse_portfolio(copy.deepcopy(DEMO_PORTFOLIO))


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--demo", action="store_true", help="가상 종목 + 합성 데이터로 실행 (네트워크 불필요)")
    p.add_argument("--portfolio", "--config", dest="portfolio", default=None,
                   help=f"포트폴리오 YAML 경로 (기본: ./{DEFAULT_PORTFOLIO})")
    p.add_argument("--out", default="out", help="리포트 출력 폴더 (기본: out)")
    p.add_argument("--json", dest="json_path", default=None, metavar="PATH",
                   help="기계가 읽는 요약 JSON 을 이 경로에 쓴다 (금액은 넣지 않는다)")


def _load(args) -> PortfolioConfig | None:
    if args.demo:
        return _demo_config()
    path = Path(args.portfolio or DEFAULT_PORTFOLIO)
    if not path.exists():
        print(f"포트폴리오 파일이 없습니다: {path}\n"
              f"examples/portfolio.example.yaml 을 {DEFAULT_PORTFOLIO} 로 복사해 고치거나 --demo 로 실행하세요.",
              file=sys.stderr)
        return None
    return load_portfolio(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="risk_attribution", description="포트폴리오 위험 귀속 리포트")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="터미널 요약과 out/ 아래 마크다운 리포트를 만든다")
    _common(rep)
    wi = sub.add_parser("whatif", help="가정한 거래 전·후의 위험 지표를 비교한다 (주문을 내지 않는다)")
    _common(wi)
    wi.add_argument("--trade", action="append", default=[], metavar="TICKER:CHANGE",
                    help="예: '005930.KS:-0.05' (비중 -5%%p), 'AAPL@USD:+3%%', '005930.KS:=0.10' (목표 비중), "
                         "'005930.KS:-10주'. 여러 번 줄 수 있다. 차액은 현금으로 맞춘다")
    args = parser.parse_args(argv)

    try:
        cfg = _load(args)
        if cfg is None:
            return 2
        if args.command == "report":
            analysis = run_analysis(cfg)
            print(render_terminal(analysis))
            path = write_markdown(analysis, args.out)
            payload = report_json(analysis, path)
        else:
            specs = args.trade or (DEMO_TRADES if args.demo else [])
            if not specs:
                print("--trade 가 필요합니다. 예: --trade '005930.KS:-0.05' --trade 'CASH:+0.05'", file=sys.stderr)
                return 2
            result = run_whatif(cfg, [parse_trade(s) for s in specs])
            print(render_whatif_terminal(result))
            path = write_whatif_markdown(result, args.out)
            payload = whatif_json(result, path)
    except (ValueError, RuntimeError, ImportError, KeyError) as err:
        print(f"실행 실패: {err}", file=sys.stderr)
        return 1
    print(f"\n마크다운 리포트: {path}")
    if args.json_path:
        print(f"JSON: {write_json(payload, args.json_path)}")
    return 0
