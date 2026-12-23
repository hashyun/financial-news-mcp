"""명령행: python -m vol_target report [--demo] [--portfolio path] [--json path] / worlds"""
from __future__ import annotations

import argparse
import copy
import sys

from .portfolio import DEMO_PORTFOLIO, load_portfolio, parse_portfolio
from .report import build_report, render_terminal, write_json, write_report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vol_target", description="변동성 예측과 포지션 크기 계산")
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("report", help="현재 시점 리포트 생성")
    r.add_argument("--demo", action="store_true", help="합성 데이터로 실행 (네트워크 불필요)")
    r.add_argument("--portfolio", "--config", dest="portfolio", default=None, help="포트폴리오 yaml 경로")
    r.add_argument("--out", default="out", help="리포트를 쓸 폴더 (기본 out)")
    r.add_argument("--no-eval", action="store_true", help="표본외 검증 생략 (빠름. 백분위는 표본내 기준이 된다)")
    r.add_argument("--json", dest="json_path", default=None, help="기계가 읽는 요약 JSON 을 쓸 경로 (CONVENTIONS.md 형식)")
    w = sub.add_parser("worlds", help="합성 세계별 모형 순위표 (GJR / 확률변동성+점프 / 국면전환)")
    w.add_argument("--out", default="out", help="표를 쓸 폴더 (기본 out)")
    w.add_argument("--seeds", type=int, default=6, help="세계마다 만들 경로 수 (기본 6)")
    w.add_argument("--n", type=int, default=2500, help="경로 길이 (거래일, 기본 2500)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        if args.portfolio:
            pf = load_portfolio(args.portfolio)
        elif args.demo:
            pf = parse_portfolio(copy.deepcopy(DEMO_PORTFOLIO))
        else:
            print("--portfolio 경로를 주거나 --demo 를 쓰세요. 예: --portfolio portfolio.local.yaml", file=sys.stderr)
            return 2
        if args.demo:
            pf.settings["source"] = "synthetic"
        rep = build_report(pf, run_eval=not args.no_eval)
        print(render_terminal(rep))
        path = write_report(rep, args.out)
        print(f"\n리포트: {path}")
        if args.json_path:
            jp = write_json(rep, args.json_path, report_path=path)
            print(f"JSON: {jp}")
        return 0
    if args.command == "worlds":
        from .worlds import render_ranking, world_ranking, write_ranking

        table = world_ranking(seeds=tuple(range(1, args.seeds + 1)), n=args.n)
        print(render_ranking(table))
        print(f"\n순위표: {write_ranking(table, args.out)}")
        return 0
    return 2
